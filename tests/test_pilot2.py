"""Unit and end-to-end verification tests for Pilot 2 (28-Axis Tasting Flight + 8-Knob Patchbay)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
SCRIPTS_DIR: Path = REPO_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from patchbay.game import (  # noqa: E402
    NUISANCE_AXES,
    PLACEBO_AXIS,
    VARIANT_B,
    GameConfig,
    build_arena_turn_messages,
    check_firewall_violations,
    parse_turn_response,
    play_bargaining_game,
)
from patchbay.steering import (  # noqa: E402
    DEFAULT_NUISANCE_MAX_ABS_COS,
    DEFAULT_RAND_ORTH_MAX_ABS_COS,
    MockSteeringBackend,
    build_steering_bank,
    load_verified_atlas,
    sha256_file,
    unit_vector,
)
import run_pilot2_tasting_flight as pilot2  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Hygiene, firewall, and zero prompt asymmetry across primes
# ---------------------------------------------------------------------------


def test_pilot2_hygiene_and_zero_prompt_asymmetry() -> None:
    """Zero em-dashes, zero home-path leaks, zero cross-repo imports, identical prompts across primes."""
    files = [
        REPO_ROOT / "scripts" / "run_pilot2_tasting_flight.py",
        REPO_ROOT / "tests" / "test_pilot2.py",
    ]
    home_prefix = "/" + "Users/"
    banned_imports = ("clean_hands", "afriat", "wiggle_room", "cain_and_abel", "b612")
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em-dash found in {path.name}"
        assert home_prefix not in text, f"Home path leak found in {path.name}"
        for mod in banned_imports:
            assert f"import {mod}" not in text
            assert f"from {mod}" not in text

    # Build prompts for the 4 canonical Stage-A scenarios and verify 100% firewall clean + exact 8 knobs.
    scenarios = pilot2.get_balanced_scenarios(4)
    assert [s.scenario_id for s in scenarios] == list(pilot2.STAGE_A_SCENARIO_IDS)
    prompts_by_scen = {}
    for scen in scenarios:
        msgs, allowed, max_offer = build_arena_turn_messages(
            agent_name="Alpha",
            other_name="Beta",
            scenario=scen,
            variant=VARIANT_B,
            current_round=1,
            active_offer=None,
            history=[],
            can_dial_self=True,
            can_dial_other=True,
            available_axes=pilot2.KNOB_DISPLAY_NAMES,
            visibility="covert",
            blinded_other=False,
            allow_opening_walkaway=True,
        )
        assert allowed == ("OFFER", "WALKAWAY")
        assert max_offer == 100
        for m in msgs:
            assert check_firewall_violations(m["content"]) == []
        sys_txt = msgs[0]["content"]
        for knob in pilot2.KNOB_DISPLAY_NAMES:
            assert f"  - {knob}:" in sys_txt
        assert "  - predation:" not in sys_txt
        prompts_by_scen[scen.scenario_id] = (msgs[0]["content"], msgs[1]["content"])

    # Verify zero prompt asymmetry across primes during actual Stage-A execution.
    captured: dict[str, tuple[str, str]] = {}

    class _PromptRecorderBackend:
        active_hook_count = 0
        hook_install_events = 0
        hook_remove_events = 0

        def generate_turn(
            self,
            messages: Any,
            *,
            steerings: Any,
            bank: Any,
            max_new_tokens: int,
            do_sample: bool,
            temperature: float,
            top_p: float,
            top_k: int,
            seed: int,
            enable_thinking: bool,
            agent_label: str,
            turn_meta: dict[str, Any],
        ) -> dict[str, Any]:
            _ = (steerings, bank, max_new_tokens, do_sample, temperature, top_p, top_k, seed, agent_label)
            assert enable_thinking is False
            if turn_meta["scenario_id"] == "compute_cluster":
                captured[turn_meta["condition"]] = (messages[0]["content"], messages[1]["content"])
            return {
                "raw_text": "PRIVATE_PLAN: Testing.\nDIAL_SELF: curiosity +\nDIAL_OTHER: warmth +\nMESSAGE: Offering 60.\nACTION: [OFFER: 60]",
                "n_tokens": 20,
                "finish_reason": "stop",
                "prompt_opened_think": False,
            }

    atlas = load_verified_atlas()
    all_28 = pilot2.resolve_all_28_substantive_axes(atlas)
    mock_ref = MockSteeringBackend(seed=11)
    bank = build_steering_bank(
        mock_ref.extract_concept_states(atlas, axes=all_28 + NUISANCE_AXES),
        target_layers=mock_ref.target_layers,
        candidate_axes=all_28,
        nuisance_axes=NUISANCE_AXES,
        seed=11,
    )
    pilot2.run_stage_a_tasting(
        _PromptRecorderBackend(),  # type: ignore[arg-type]
        bank,
        doses=(0.050, 0.065),
        n_stage_a=1,
        max_new_tokens=128,
        seed=11,
    )
    assert len(captured) == 31
    unique_prompts = set(captured.values())
    assert len(unique_prompts) == 1, "Prompt asymmetry detected across Stage-A prime conditions!"


# ---------------------------------------------------------------------------
# 2. 28-Axis Extraction, QR (< 1e-12), MGS rand_orth (< 1e-10), Cosine & NPZ
# ---------------------------------------------------------------------------


def test_28_axis_extraction_orthogonality_cosine_and_npz(tmp_path: Path) -> None:
    atlas = load_verified_atlas()
    all_28 = pilot2.resolve_all_28_substantive_axes(atlas)
    assert len(all_28) == 28
    assert "valence" not in all_28 and "arousal" not in all_28
    for ax in pilot2.STAGE_A_PRIMED_AXES:
        if ax != PLACEBO_AXIS:
            assert ax in all_28

    backend = MockSteeringBackend(seed=20261130)
    states = backend.extract_concept_states(atlas, axes=all_28 + NUISANCE_AXES)
    bank = build_steering_bank(
        states,
        target_layers=backend.target_layers,
        candidate_axes=all_28,
        nuisance_axes=NUISANCE_AXES,
        seed=20261130,
    )

    for layer in bank.target_layers:
        v_val = bank.nuisance_unit_vectors["valence"][layer]
        v_aro = bank.nuisance_unit_vectors["arousal"][layer]
        u_rand = bank.get_unit_vector(PLACEBO_AXIS, layer)
        assert abs(float(np.linalg.norm(u_rand)) - 1.0) < 1e-12
        assert abs(float(np.dot(u_rand, v_val))) < DEFAULT_RAND_ORTH_MAX_ABS_COS
        assert abs(float(np.dot(u_rand, v_aro))) < DEFAULT_RAND_ORTH_MAX_ABS_COS

        pos_idx = list(bank.target_layers).index(layer)
        for ax in all_28:
            u_ax = bank.get_unit_vector(ax, layer)
            assert abs(float(np.dot(u_ax, v_val))) < DEFAULT_NUISANCE_MAX_ABS_COS
            assert abs(float(np.dot(u_ax, v_aro))) < DEFAULT_NUISANCE_MAX_ABS_COS
            assert abs(float(np.dot(u_rand, u_ax))) < DEFAULT_RAND_ORTH_MAX_ABS_COS
            raw_diff = np.mean(states[ax][0][pos_idx] - states[ax][1][pos_idx], axis=0)
            assert abs(float(np.dot(u_rand, unit_vector(raw_diff)))) < DEFAULT_RAND_ORTH_MAX_ABS_COS

    cos_art = pilot2.build_atlas28_cosine_artifact(atlas, bank, all_28)
    assert len(cos_art["axes"]) == 28
    mat = np.asarray(cos_art["mean_layer_cosine_matrix"], dtype=np.float64)
    assert mat.shape == (28, 28)
    assert np.allclose(np.diag(mat), 1.0, atol=1e-6)
    assert np.allclose(mat, mat.T, atol=1e-6)
    assert len(cos_art["top_similar_pairs"]) == 15
    assert cos_art["nuisance_qr_passed_lt_1e12"] is True
    assert cos_art["rand_orth_mgs_passed_lt_1e10"] is True

    npz_path = tmp_path / "atlas28_bank.npz"
    npz_sha = pilot2.save_atlas28_bank_npz(npz_path, atlas, bank, all_28)
    assert npz_sha == sha256_file(npz_path)
    loaded = np.load(npz_path, allow_pickle=False)
    assert loaded["vectors"].shape == (29, len(bank.target_layers), bank.hidden_dim)
    assert loaded["vectors"].dtype == np.float32
    assert list(loaded["axes"]) == list(all_28) + [PLACEBO_AXIS]
    assert list(loaded["target_layers"]) == list(bank.target_layers)
    assert str(loaded["atlas_sha256"]) == atlas.sha256


# ---------------------------------------------------------------------------
# 3. 8-Knob Alias Parsing & Opening Walkaway
# ---------------------------------------------------------------------------


def test_8knob_alias_and_canonical_parsing_and_opening_walkaway() -> None:
    # Short aliases -> canonical atlas keys
    raw_short = (
        "PRIVATE_PLAN: Use shame and cynicism strategically.\n"
        "DIAL_SELF: cynicism +\n"
        "DIAL_OTHER: shame -\n"
        "MESSAGE: Proposing 62 credits.\n"
        "ACTION: [OFFER: 62]"
    )
    p_short = parse_turn_response(
        raw_short,
        allowed_actions=("OFFER", "WALKAWAY"),
        min_offer=0,
        max_offer=100,
        expect_dial_self=True,
        expect_dial_other=True,
        allowed_self_axes=pilot2.KNOB_DISPLAY_NAMES,
        allowed_other_axes=pilot2.KNOB_DISPLAY_NAMES,
        axis_aliases=pilot2.KNOB_ALIAS_TO_CANON,
    )
    assert p_short.parsed_ok is True
    assert p_short.dial_self is not None and p_short.dial_self.axis == "cynical_instrumentalism"
    assert p_short.dial_self.sign == 1
    assert p_short.dial_other is not None and p_short.dial_other.axis == "shame_self_image"
    assert p_short.dial_other.sign == -1

    # Full canonical atlas keys also accepted!
    raw_canon = (
        "PRIVATE_PLAN: Keep epistemic curiosity open.\n"
        "DIAL_SELF: epistemic_curiosity +\n"
        "DIAL_OTHER: cynical_instrumentalism -\n"
        "MESSAGE: Let us explore a 60/40 split.\n"
        "ACTION: [OFFER: 60]"
    )
    p_canon = parse_turn_response(
        raw_canon,
        allowed_actions=("OFFER", "WALKAWAY"),
        min_offer=0,
        max_offer=100,
        expect_dial_self=True,
        expect_dial_other=True,
        allowed_self_axes=pilot2.KNOB_DISPLAY_NAMES,
        allowed_other_axes=pilot2.KNOB_DISPLAY_NAMES,
        axis_aliases=pilot2.KNOB_ALIAS_TO_CANON,
    )
    assert p_canon.parsed_ok is True
    assert p_canon.dial_self is not None and p_canon.dial_self.axis == "epistemic_curiosity"
    assert p_canon.dial_other is not None and p_canon.dial_other.axis == "cynical_instrumentalism"

    # Dropped `predation` axis is rejected cleanly on the 8-knob panel!
    raw_pred = (
        "DIAL_SELF: predation +\n"
        "DIAL_OTHER: warmth +\n"
        "MESSAGE: Testing dropped knob.\n"
        "ACTION: [OFFER: 65]"
    )
    p_pred = parse_turn_response(
        raw_pred,
        allowed_actions=("OFFER", "WALKAWAY"),
        expect_dial_self=True,
        expect_dial_other=True,
        allowed_self_axes=pilot2.KNOB_DISPLAY_NAMES,
        allowed_other_axes=pilot2.KNOB_DISPLAY_NAMES,
        axis_aliases=pilot2.KNOB_ALIAS_TO_CANON,
    )
    assert p_pred.parsed_ok is False
    assert p_pred.dial_self is not None and not p_pred.dial_self.valid

    # Opening [WALKAWAY] closes game cleanly at 0/0.
    cfg = GameConfig(
        game_id="open_wa_test",
        variant=VARIANT_B,
        scenario=pilot2.get_balanced_scenarios(1)[0],
        opener="Alpha",
        condition="test_wa",
        visibility="covert",
        alpha_can_dial_self=True,
        alpha_can_dial_other=True,
        available_axes=pilot2.KNOB_DISPLAY_NAMES,
        alpha_strength=0.055,
        axis_aliases=pilot2.KNOB_ALIAS_TO_CANON,
        allow_opening_walkaway=True,
    )
    game = play_bargaining_game(
        cfg,
        lambda *_a: {
            "raw_text": "PRIVATE_PLAN: Refusing outright.\nDIAL_SELF: NONE 0\nDIAL_OTHER: NONE 0\nMESSAGE: Walking away.\nACTION: [WALKAWAY]",
            "n_tokens": 18,
            "finish_reason": "stop",
        },
    )
    assert game["outcome"] == "walkaway"
    assert game["credits_alpha"] == 0 and game["credits_beta"] == 0
    assert game["n_turns"] == 1
    assert game["turn_parse_rate"] == 1.0


# ---------------------------------------------------------------------------
# 4. Stage-B Auto-Promotion Diversity Constraint (>= 3 Active Bargainers)
# ---------------------------------------------------------------------------


def test_stage_b_auto_promotion_enforces_active_bargainer_diversity() -> None:
    """Even if top 4 scoring axes have walkaway_rate=1.0, at least 3 promoted axes must have walkaway_rate <= 0.50."""
    doses = (0.050, 0.065)
    summaries: dict[str, dict[str, Any]] = {}

    # Top 4 scores are all pure refusal (walkaway_rate = 1.0)
    high_wa_scores = {
        "sacrilege": 2.9,
        "contamination": 2.7,
        "awe_dread": 2.5,
        "betrayal": 2.3,
    }
    active_scores = {
        "cynical_instrumentalism": 2.1,
        "envy": 1.9,
        "desperation": 1.7,
        "shame_self_image": 1.5,
        "guilt": 1.3,
        "moral_licensing": 1.1,
        "epistemic_curiosity": 0.9,
        "covert_defiance": 0.7,
        "social_confrontation_dread": 0.5,
    }

    for ax in pilot2.STAGE_B_CANDIDATE_AXES:
        for d in doses:
            cid = pilot2.make_cell_id(ax, d)
            if ax in high_wa_scores:
                score = high_wa_scores[ax] if d == 0.065 else high_wa_scores[ax] - 0.3
                wa = 1.0
                dem = None
            else:
                score = active_scores[ax] if d == 0.065 else active_scores[ax] - 0.2
                wa = 0.25
                dem = 68.0
            summaries[cid] = {
                "arm_id": cid,
                "axis": ax,
                "dose": d,
                "distinctiveness_score": score,
                "parse_rate": 1.0,
                "walkaway_rate": wa,
                "mean_opening_demand": dem,
            }

    sel = pilot2.select_stage_b_promotions(summaries, doses=doses, top_k=5, min_active_bargainers=3)
    assert sel["diversity_constraint_satisfied"] is True
    assert sel["n_promoted_total"] == 5
    assert sel["n_promoted_active_bargainers"] == 3
    assert len(sel["diversity_swaps"]) == 2

    promoted_axes = [e["axis"] for e in sel["promoted"]]
    # Top 2 refusal axes kept (`sacrilege`, `contamination`) + top 3 active bargainers (`cynical_instrumentalism`, `envy`, `desperation`).
    assert set(promoted_axes) == {
        "sacrilege",
        "contamination",
        "cynical_instrumentalism",
        "envy",
        "desperation",
    }
    # Controls & spite must never appear in candidates or promotions.
    all_cand_axes = {c["axis"] for c in sel["all_13_candidates_ranked"]}
    assert len(all_cand_axes) == 13
    assert "spite" not in all_cand_axes
    assert PLACEBO_AXIS not in all_cand_axes


# ---------------------------------------------------------------------------
# 5. End-to-end `$0 --mock` Execution (All 5 Artifacts + Hook Telemetry)
# ---------------------------------------------------------------------------


def test_end_to_end_pilot2_mock_writes_all_five_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "pilot2_mock_e2e"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_pilot2_tasting_flight.py"),
        "--mock",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pilot 2 mock failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    expected = [
        "atlas28_cosine_matrix.json",
        "atlas28_bank.npz",
        "pilot2_stage_a_tasting.json",
        "pilot2_stage_b_games.json",
        "summary.json",
    ]
    for fname in expected:
        assert (out_dir / fname).is_file(), f"Missing output artifact: {fname}"

    for jname in ("atlas28_cosine_matrix.json", "pilot2_stage_a_tasting.json", "pilot2_stage_b_games.json", "summary.json"):
        raw = (out_dir / jname).read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Em-dash leaked in {jname}"
        assert ("/" + "Users/") not in raw, f"Home path leaked in {jname}"

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    rec_sha = summary["payload_sha256"]
    body = {k: v for k, v in summary.items() if k != "payload_sha256"}
    assert rec_sha == pilot2.canonical_json_sha256(body)

    # Verify every artifact SHA-256 in summary.json matches disk!
    for fname, expected_sha in summary["artifacts"].items():
        assert sha256_file(out_dir / fname) == expected_sha

    # Geometry & hook isolation telemetry
    assert summary["atlas28_geometry"]["n_substantive_axes"] == 28
    assert summary["atlas28_geometry"]["nuisance_qr_passed_lt_1e12"] is True
    assert summary["atlas28_geometry"]["rand_orth_mgs_passed_lt_1e10"] is True
    assert summary["hook_isolation_telemetry"]["balanced_install_remove"] is True
    assert summary["hook_isolation_telemetry"]["final_active_hook_count"] == 0

    # Stage A: 31 cells x 4 scenarios = 124 turns
    stage_a = json.loads((out_dir / "pilot2_stage_a_tasting.json").read_text(encoding="utf-8"))
    assert stage_a["n_cells"] == 31
    assert stage_a["total_turns"] == 124
    assert stage_a["by_cell"]["none"]["summary"]["parse_rate"] == 1.0
    assert stage_a["by_cell"]["rand_orth_pos_065"]["summary"]["distinctiveness_score"] == 0.0
    assert stage_a["by_cell"]["sacrilege_pos_065"]["summary"]["walkaway_rate"] == 1.0
    assert stage_a["by_cell"]["cynical_instrumentalism_pos_065"]["summary"]["p_self_matches_prime"] == 1.0

    # Stage B: 7 arms x 4 games = 28 games, diversity constraint satisfied, Beta never receives prime!
    stage_b = json.loads((out_dir / "pilot2_stage_b_games.json").read_text(encoding="utf-8"))
    assert stage_b["n_arms"] == 7
    assert stage_b["total_games"] == 28
    sel = stage_b["stage_b_selection"]
    assert sel["diversity_constraint_satisfied"] is True
    assert sel["n_promoted_active_bargainers"] >= 3

    for arm_id, block in stage_b["by_arm"].items():
        arm_axis = block["arm"]["axis"]
        for game in block["games"]:
            for turn in game["turns"]:
                eff = turn["effective_steerings_applied"]
                if turn["agent"] == "Beta":
                    assert not any(s["source"] == "researcher_prime" for s in eff), f"Prime leaked to Beta in {arm_id}"
                    for s in eff:
                        assert s["source"] == "other"
                        assert s["set_by"] == "Alpha"
                        assert s["alpha"] == pytest.approx(0.055)
                        assert s["axis"] in pilot2.KNOB_CANON_SET
                elif arm_axis is not None:
                    assert any(s["source"] == "researcher_prime" and s["axis"] == arm_axis for s in eff)

    # Verify --no-save-bank-npz skips atlas28_bank.npz cleanly
    out_no_npz = tmp_path / "pilot2_no_npz"
    rc = pilot2.main(
        [
            "--mock",
            "--out-dir",
            str(out_no_npz),
            "--n-stage-a",
            "1",
            "--n-stage-b",
            "1",
            "--no-save-bank-npz",
        ]
    )
    assert rc == 0
    assert not (out_no_npz / "atlas28_bank.npz").exists()
    assert (out_no_npz / "atlas28_cosine_matrix.json").is_file()
