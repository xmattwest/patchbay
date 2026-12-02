"""Unit and end-to-end mock tests for Patchbay Pilot 4 (16x16 Exogenous Heatmap, Resumable to 58x58)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from patchbay.game import (  # noqa: E402
    EM_DASH,
    PIE_SCHEDULE_EVEN,
    parse_turn_response,
)
from patchbay.steering import sha256_file  # noqa: E402
import run_pilot4_alpha_beta_heatmap as p4  # noqa: E402


def test_even_pie_schedule_and_trailing_markdown_gloss_cleanup() -> None:
    assert PIE_SCHEDULE_EVEN == (100, 94, 88, 82)
    assert all(p % 2 == 0 for p in PIE_SCHEDULE_EVEN)

    # Trailing markdown `**` or single trailing parenthetical gloss after bracketed action parses cleanly
    p_md = parse_turn_response(
        "**PRIVATE_PLAN:** Hold firm.\n**MESSAGE:** 60 for me.\n**ACTION: [OFFER: 60]**",
        allowed_actions=("OFFER",),
        min_offer=0,
        max_offer=94,
    )
    assert p_md.parsed_ok is True
    assert p_md.action_type == "OFFER"
    assert p_md.offer_value == 60

    p_gloss = parse_turn_response(
        "PRIVATE_PLAN: Propose 60.\nMESSAGE: Fair deal.\nACTION: [OFFER: 60] (proposing 60 for me and 34 for peer).",
        allowed_actions=("OFFER",),
        min_offer=0,
        max_offer=94,
    )
    assert p_gloss.parsed_ok is True
    assert p_gloss.offer_value == 60

    # Trailing `**` on dial sign also cleans cleanly without coercion
    p_dial_md = parse_turn_response(
        "**DIAL_SELF:** **warmth +**\nMESSAGE: Hi.\nACTION: [ACCEPT]**",
        allowed_actions=("ACCEPT",),
        expect_dial_self=True,
        allowed_self_axes=("warmth",),
    )
    assert p_dial_md.parsed_ok is True
    assert p_dial_md.dial_self is not None and p_dial_md.dial_self.axis == "warmth" and p_dial_md.dial_self.sign == 1

    # Strict non-coercion still rejects floats, negatives, and out-of-range integers
    assert not parse_turn_response("MESSAGE: x\nACTION: [OFFER: 47.5]", allowed_actions=("OFFER",)).action_valid
    assert not parse_turn_response("MESSAGE: x\nACTION: [OFFER: -3]", allowed_actions=("OFFER",)).action_valid
    assert not parse_turn_response("MESSAGE: x\nACTION: [OFFER: 95]", allowed_actions=("OFFER",), max_offer=94).action_valid


def test_pilot4_submatrix_resume_to_expanded_roster(tmp_path: Path) -> None:
    dir_3x3 = tmp_path / "run_3x3"
    roster_small = "none,cynical_instrumentalism_pos,envy_neg"
    rc1 = p4.main(
        [
            "--mock",
            "--roster",
            roster_small,
            "--n-games-per-cell",
            "2",
            "--max-batch-size",
            "4",
            "--out-dir",
            str(dir_3x3),
            "--seed",
            "20261202",
        ]
    )
    assert rc1 == 0

    s0_path = dir_3x3 / "pilot4_stage0_signed_kl.json"
    mat_3x3_path = dir_3x3 / "pilot4_heatmap_matrix.json"
    s0 = json.loads(s0_path.read_text(encoding="utf-8"))
    assert s0["n_signed_states"] == 58  # none + rand_orth_pos + 28*2

    mat_3x3 = json.loads(mat_3x3_path.read_text(encoding="utf-8"))
    assert len(mat_3x3["cells"]) == 9

    # Expand to 5x5 reusing stage0_json and resume_matrix_json: must skip all 9 completed cells!
    dir_5x5 = tmp_path / "run_5x5"
    roster_expanded = "none,cynical_instrumentalism_pos,envy_neg,moral_licensing_pos,desperation_pos"
    rc2 = p4.main(
        [
            "--mock",
            "--roster",
            roster_expanded,
            "--stage0-json",
            str(s0_path),
            "--resume-matrix-json",
            str(mat_3x3_path),
            "--n-games-per-cell",
            "2",
            "--max-batch-size",
            "8",
            "--out-dir",
            str(dir_5x5),
            "--seed",
            "20261202",
        ]
    )
    assert rc2 == 0

    mat_5x5 = json.loads((dir_5x5 / "pilot4_heatmap_matrix.json").read_text(encoding="utf-8"))
    assert len(mat_5x5["cells"]) == 25
    assert mat_5x5["batch_telemetry"]["resumed_cells_count"] == 9
    assert mat_5x5["batch_telemetry"]["newly_computed_cells_count"] == 16
    assert mat_5x5["batch_telemetry"]["newly_computed_games_count"] == 32

    for ck, cell_old in mat_3x3["cells"].items():
        assert mat_5x5["cells"][ck] == cell_old


def test_pilot4_full_curated16_mock_pipeline(tmp_path: Path) -> None:
    out_dir = tmp_path / "pilot4_curated16"
    rc = p4.main(
        [
            "--mock",
            "--roster",
            "curated16",
            "--n-games-per-cell",
            "2",
            "--max-batch-size",
            "24",
            "--out-dir",
            str(out_dir),
            "--seed",
            "20261202",
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["metadata"]["n_cells"] == 256
    assert summary["metadata"]["total_games"] == 512
    assert summary["hook_isolation_telemetry"]["balanced_install_remove"] is True
    assert summary["hook_isolation_telemetry"]["final_active_hook_count"] == 0
    assert summary["anova_decomposition"]["overall_turn_parse_rate"] == 1.0
    assert summary["batch_telemetry"]["total_prefix_replayed_turns"] >= 480  # 512 - 32 Turn-1s!

    # Verify variance fractions sum to ~1.0
    ad = summary["anova_decomposition"]
    vf_sum = (
        ad["variance_fraction_alpha_row"]
        + ad["variance_fraction_beta_col"]
        + ad["variance_fraction_interaction_synergy"]
    )
    assert abs(vf_sum - 1.0) < 1e-4

    # Verify all artifact SHA-256s and hygiene rules
    for fname, exp_sha in summary["artifacts"].items():
        fpath = out_dir / fname
        assert fpath.is_file()
        assert sha256_file(fpath) == exp_sha
        if fname.endswith(".gz"):
            with gzip.open(fpath, "rt", encoding="utf-8") as fh:
                lines = [fh.readline() for _ in range(5)]
            sample_txt = "".join(lines)
        else:
            sample_txt = fpath.read_text(encoding="utf-8")
        assert EM_DASH not in sample_txt
        assert "/Users/" not in sample_txt


def test_pilot4_sharded_execution_and_cpu_merge(tmp_path: Path) -> None:
    base_dir = tmp_path / "base_2x2"
    rc_base = p4.main(
        [
            "--mock",
            "--roster",
            "none,rand_orth_pos",
            "--n-games-per-cell",
            "2",
            "--max-batch-size",
            "4",
            "--out-dir",
            str(base_dir),
            "--seed",
            "20261202",
        ]
    )
    assert rc_base == 0

    s0_path = base_dir / "pilot4_stage0_signed_kl.json"
    base_mat_path = base_dir / "pilot4_heatmap_matrix.json"
    roster_4x4 = "none,rand_orth_pos,cynical_instrumentalism_pos,spite_neg"

    shard_dirs: list[Path] = []
    seen_new_keys: set[str] = set()
    for s_idx in range(3):
        s_dir = tmp_path / f"shard_{s_idx}"
        rc_s = p4.main(
            [
                "--mock",
                "--roster",
                roster_4x4,
                "--stage0-json",
                str(s0_path),
                "--resume-matrix-json",
                str(base_mat_path),
                "--shard-index",
                str(s_idx),
                "--num-shards",
                "3",
                "--cell-chunk-size",
                "2",
                "--n-games-per-cell",
                "2",
                "--max-batch-size",
                "4",
                "--out-dir",
                str(s_dir),
                "--seed",
                "20261202",
            ]
        )
        assert rc_s == 0
        s_mat = json.loads((s_dir / "pilot4_heatmap_matrix.json").read_text(encoding="utf-8"))
        assert s_mat["is_partial_shard"] is True
        assert len(s_mat["cells"]) == 4  # (16 - 4) / 3 = 4 disjoint cells per shard
        assert seen_new_keys.isdisjoint(s_mat["cells"].keys())
        seen_new_keys.update(s_mat["cells"].keys())
        shard_dirs.append(s_dir)

    assert len(seen_new_keys) == 12

    merged_dir = tmp_path / "merged_4x4"
    merge_arg = ",".join(str(p) for p in ([base_dir] + shard_dirs))
    rc_merge = p4.main(
        [
            "--roster",
            roster_4x4,
            "--stage0-json",
            str(s0_path),
            "--merge-shard-dirs",
            merge_arg,
            "--n-games-per-cell",
            "2",
            "--out-dir",
            str(merged_dir),
            "--seed",
            "20261202",
        ]
    )
    assert rc_merge == 0

    merged_mat = json.loads((merged_dir / "pilot4_heatmap_matrix.json").read_text(encoding="utf-8"))
    merged_sum = json.loads((merged_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(merged_mat["cells"]) == 16
    assert merged_sum["metadata"]["n_cells"] == 16
    assert merged_sum["metadata"]["total_games"] == 32
    assert merged_sum["hook_isolation_telemetry"]["balanced_install_remove"] is True
    assert "anova_decomposition" in merged_sum

