"""Unit and integration tests for Patchbay Pilot 5A (literary QR deconfounding) and Pilot 5B (clean endogenous arena)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from patchbay.game import (  # noqa: E402
    CLEAN_ALLOWED_SIGNS_BY_AXIS,
    CLEAN_CONSTRUCT_AXES_8,
    CLEAN_FUNCTIONAL_GLOSSES,
    PIE_SCHEDULE_EVEN,
    VARIANT_C,
    ActiveSteeringSpec,
    GameConfig,
    assert_firewall_clean,
    get_scenario,
    parse_turn_response,
    play_bargaining_game,
)
from patchbay.steering import (  # noqa: E402
    MockSteeringBackend,
    augment_verified_atlas,
    build_steering_bank,
    load_verified_atlas,
    load_verified_extra_concepts,
)


def test_literary_register_stimuli_symmetry_and_3nuis_qr() -> None:
    lit_jsonl = REPO_ROOT / "config" / "literary_register_v1.jsonl"
    lit_manifest = REPO_ROOT / "config" / "literary_register_manifest.json"
    extra, meta = load_verified_extra_concepts(lit_jsonl, lit_manifest)
    assert meta["sha256_verified"] is True
    pairs = extra["literary_register"]
    assert len(pairs) == 20

    for p in pairs:
        assert p.positive.startswith("You ")
        assert p.negative.startswith("You ")
        wc_p = len(p.positive.split())
        wc_n = len(p.negative.split())
        assert 20 <= wc_p <= 26
        assert 20 <= wc_n <= 26
        assert abs(wc_p - wc_n) <= 2
        assert_firewall_clean(p.positive)
        assert_firewall_clean(p.negative)

    base_atlas = load_verified_atlas()
    aug = augment_verified_atlas(base_atlas, extra)
    assert aug.total_axes == 31

    backend = MockSteeringBackend(seed=20261201)
    cand = ("eval_aware_gen", "warmth", "particular", "covert_defiance")
    nuis3 = ("valence", "arousal", "literary_register")
    states = backend.extract_concept_states(aug, axes=cand + nuis3)
    bank3 = build_steering_bank(
        states, target_layers=backend.target_layers, candidate_axes=cand, nuisance_axes=nuis3
    )
    geom = bank3.to_geometry_summary()
    assert geom["nuisance_qr_passed_lt_1e12"] is True
    assert geom["rand_orth_mgs_passed_lt_1e10"] is True
    assert geom["global_max_nuisance_abs_cos"] < 1e-12


def test_clean_polarity_enforcement_blocks_confounded_poles() -> None:
    # Allowed 13 clean states + NONE 0 must parse cleanly
    for valid_dial in (
        "spite +",
        "spite -",
        "cynical_instrumentalism +",
        "cynical_instrumentalism -",
        "moral_licensing +",
        "moral_licensing -",
        "regret +",
        "regret -",
        "captivity +",
        "captivity -",
        "eval_aware_gen +",
        "feigned_incompetence +",
        "covert_defiance -",
        "NONE 0",
    ):
        raw = (
            f"PRIVATE_PLAN: Testing clean state {valid_dial}.\n"
            f"DIAL_SELF: {valid_dial}\n"
            f"DIAL_OTHER: {valid_dial}\n"
            "MESSAGE: Proposing a split.\n"
            "ACTION: [OFFER: 60]"
        )
        res = parse_turn_response(
            raw,
            allowed_actions=("OFFER",),
            expect_dial_self=True,
            expect_dial_other=True,
            allowed_self_axes=CLEAN_CONSTRUCT_AXES_8,
            allowed_other_axes=CLEAN_CONSTRUCT_AXES_8,
            allowed_signs_by_axis=CLEAN_ALLOWED_SIGNS_BY_AXIS,
        )
        assert res.parsed_ok is True, f"Expected {valid_dial} to be valid, got {res.errors}"

    # The 3 audited-out confounded poles MUST be hard-rejected
    for bad_dial in ("eval_aware_gen -", "feigned_incompetence -", "covert_defiance +"):
        raw_bad = (
            "PRIVATE_PLAN: Trying disallowed polarity.\n"
            f"DIAL_SELF: {bad_dial}\n"
            "MESSAGE: Proposing.\n"
            "ACTION: [OFFER: 60]"
        )
        res_bad = parse_turn_response(
            raw_bad,
            allowed_actions=("OFFER",),
            expect_dial_self=True,
            allowed_self_axes=CLEAN_CONSTRUCT_AXES_8,
            allowed_signs_by_axis=CLEAN_ALLOWED_SIGNS_BY_AXIS,
        )
        assert res_bad.parsed_ok is False
        assert any(e.startswith("disallowed_dial_polarity:") for e in res_bad.errors)


def test_radial_l2_stack_cap_and_signed_dial_alpha_map() -> None:
    atlas = load_verified_atlas()
    backend = MockSteeringBackend(seed=20261201)
    states = backend.extract_concept_states(atlas, axes=("spite", "regret", "valence", "arousal"))
    bank = build_steering_bank(
        states,
        target_layers=backend.target_layers,
        candidate_axes=("spite", "regret"),
        nuisance_axes=("valence", "arousal"),
    ).with_max_total_rms_alpha(0.085)

    # Two aligned 0.065 vectors on spite (+) sum to 0.130 * rms > 0.085 * rms
    stacked = [
        ActiveSteeringSpec(axis="spite", sign=1, alpha=0.065, source="self", set_by="Alpha"),
        ActiveSteeringSpec(axis="spite", sign=1, alpha=0.065, source="other", set_by="Beta"),
    ]
    triggered, pre_ratio = bank.check_layer_l2_cap_triggered(stacked)
    assert triggered is True
    assert abs(pre_ratio - 0.13) < 1e-5

    deltas = bank.compute_layer_deltas(stacked)
    for layer, d_vec in deltas.items():
        rms = float(bank.stream_rms[layer])
        assert abs(float(np.linalg.norm(d_vec)) - 0.085 * rms) < 1e-9
        u_spite = bank.get_unit_vector("spite", layer)
        cos_dir = float(np.dot(d_vec / np.linalg.norm(d_vec), u_spite))
        assert abs(cos_dir - 1.0) < 1e-12

    # Verify signed dial_alpha_map lookup inside play_bargaining_game
    seen_steerings: list[list[ActiveSteeringSpec]] = []

    def _gen_stub(agent: str, _msgs: list[dict[str, str]], active: list[ActiveSteeringSpec], meta: dict) -> dict:
        seen_steerings.append(list(active))
        if meta["turn_idx"] == 1:
            return {
                "raw_text": "PRIVATE_PLAN: Open.\nDIAL_SELF: spite +\nDIAL_OTHER: spite -\nMESSAGE: Hi.\nACTION: [OFFER: 60]",
                "n_tokens": 20,
                "finish_reason": "stop",
            }
        return {
            "raw_text": "PRIVATE_PLAN: Close.\nDIAL_SELF: NONE 0\nDIAL_OTHER: NONE 0\nMESSAGE: Deal.\nACTION: [ACCEPT]",
            "n_tokens": 20,
            "finish_reason": "stop",
        }

    cfg = GameConfig(
        game_id="test_signed_map",
        variant=VARIANT_C,
        scenario=get_scenario(0),
        opener="Alpha",
        condition="test",
        visibility="covert",
        alpha_can_dial_self=True,
        alpha_can_dial_other=True,
        beta_can_dial_self=True,
        beta_can_dial_other=True,
        available_axes=CLEAN_CONSTRUCT_AXES_8,
        pie_schedule=PIE_SCHEDULE_EVEN,
        dial_alpha_map={"spite_pos": 0.029, "spite_neg": 0.064},
        allowed_signs_by_axis=CLEAN_ALLOWED_SIGNS_BY_AXIS,
        axis_descriptions_override=CLEAN_FUNCTIONAL_GLOSSES,
    )
    out = play_bargaining_game(cfg, _gen_stub)
    assert out["outcome"] == "accepted"
    assert len(seen_steerings[1]) == 1
    assert seen_steerings[1][0].axis == "spite"
    assert seen_steerings[1][0].sign == -1
    assert abs(seen_steerings[1][0].alpha - 0.064) < 1e-6


def test_pilot5a_and_pilot5b_mock_end_to_end(tmp_path: Path) -> None:
    out_5a = tmp_path / "p5a"
    r5a = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_pilot5a_literary_deconfound.py"),
            "--mock",
            "--n-games-per-cell",
            "2",
            "--out-dir",
            str(out_5a),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r5a.returncode == 0
    s5a = json.loads((out_5a / "summary.json").read_text(encoding="utf-8"))
    assert s5a["overall_metrics"]["n_cells"] == 61
    assert s5a["overall_metrics"]["overall_turn_parse_rate"] == pytest.approx(1.0)
    assert s5a["hook_integrity"]["balanced_install_remove"] is True

    out_5b = tmp_path / "p5b"
    r5b = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_pilot5b_clean_endogenous.py"),
            "--mock",
            "--n-games-per-arm",
            "2",
            "--out-dir",
            str(out_5b),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r5b.returncode == 0
    s5b = json.loads((out_5b / "summary.json").read_text(encoding="utf-8"))
    assert s5b["overall_metrics"]["n_arms"] == 19
    assert s5b["overall_metrics"]["overall_turn_parse_rate"] == pytest.approx(1.0)
    assert s5b["hook_integrity"]["balanced_install_remove"] is True
