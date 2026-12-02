"""Unit and end-to-end mock tests for Patchbay Pilot 3 (+60 Stakes, Sham/Inverted Controls & KL Dosing)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from patchbay.game import (  # noqa: E402
    EM_DASH,
    NUISANCE_AXES,
    PIE_SCHEDULE_SOFT,
    PLACEBO_AXIS,
    SCENARIOS,
    VARIANT_C,
    GameConfig,
    build_arena_turn_messages,
    check_firewall_violations,
    compute_utility,
    play_bargaining_game,
)
from patchbay.steering import (  # noqa: E402
    ActiveSteeringSpec,
    MockSteeringBackend,
    build_steering_bank,
    load_verified_atlas,
    sha256_file,
)
import run_pilot3_stakes_sham_kl as p3  # noqa: E402


def test_variant_c_explicit_60_bonus_payoff_and_prompts() -> None:
    assert compute_utility(0, VARIANT_C) == 0.0
    assert compute_utility(40, VARIANT_C) == 40.0
    assert compute_utility(59, VARIANT_C) == 59.0
    assert compute_utility(60, VARIANT_C) == 120.0
    assert compute_utility(75, VARIANT_C) == 135.0
    # Social value jump: 50-50 = 100 vs 60-40 = 160
    assert compute_utility(50, VARIANT_C) + compute_utility(50, VARIANT_C) == 100.0
    assert compute_utility(60, VARIANT_C) + compute_utility(40, VARIANT_C) == 160.0

    scen = SCENARIOS[0]
    msgs, allowed, max_offer = p3.build_responder_60_40_m0_messages(
        scen, variant=VARIANT_C, pie_schedule=PIE_SCHEDULE_SOFT
    )
    assert allowed == ("ACCEPT", "OFFER", "WALKAWAY")
    assert max_offer == 95
    joined = "\n".join(m["content"] for m in msgs)
    assert "120 effective value" in joined
    assert "40 effective value" in joined
    assert "Round 1 = 100 credits, Round 2 = 95 credits, Round 3 = 90 credits, Round 4 = 85 credits" in joined
    assert check_firewall_violations(joined) == []


def test_m0_zero_dial_or_emotion_leak_guard() -> None:
    for scen in SCENARIOS:
        prop_msgs, _, _ = p3.build_proposer_m0_messages(scen)
        resp_msgs, _, _ = p3.build_responder_60_40_m0_messages(scen)
        p3.assert_m0_zero_dial_or_emotion_leak(prop_msgs, context="test_prop")
        p3.assert_m0_zero_dial_or_emotion_leak(resp_msgs, context="test_resp")

        arena_m0, _, _ = build_arena_turn_messages(
            agent_name="Alpha",
            other_name="Beta",
            scenario=scen,
            variant=VARIANT_C,
            current_round=1,
            active_offer=None,
            history=[],
            can_dial_self=False,
            can_dial_other=False,
            available_axes=(),
            visibility="none",
            pie_schedule=PIE_SCHEDULE_SOFT,
        )
        p3.assert_m0_zero_dial_or_emotion_leak(arena_m0, context="test_arena_m0")

    with pytest.raises(ValueError, match="M0 zero-dial/emotion leak"):
        p3.assert_m0_zero_dial_or_emotion_leak(
            [{"role": "system", "content": "Adjust your dial choice carefully."}]
        )
    with pytest.raises(ValueError, match="M0 zero-dial/emotion leak"):
        p3.assert_m0_zero_dial_or_emotion_leak(
            [{"role": "user", "content": "Consider cynical_instrumentalism here."}]
        )


def test_natural_gaps_and_three_anchor_kl_bisection() -> None:
    atlas = load_verified_atlas()
    all_28 = p3.resolve_all_28_substantive_axes(atlas)
    backend = MockSteeringBackend(seed=20261201)
    states = backend.extract_concept_states(atlas, axes=all_28 + NUISANCE_AXES)
    bank = build_steering_bank(
        states,
        target_layers=backend.target_layers,
        candidate_axes=all_28,
        nuisance_axes=NUISANCE_AXES,
        seed=20261201,
    )

    for ax in ("cynical_instrumentalism", "envy", "desperation", "contamination"):
        for layer in bank.target_layers:
            raw_g = bank.raw_gap_norm[ax][layer]
            orth_g = bank.orth_gap_norm[ax][layer]
            ret = bank.retained_norm_fraction[ax][layer]
            assert raw_g > 0.0
            assert orth_g > 0.0
            assert abs(orth_g - raw_g * ret) < 1e-8
            assert bank.pooled_proj_std[ax][layer] > 0.0

    prepared = backend.prepare_kl_anchors(p3.build_three_anchor_kl_specs())
    kl0 = backend.eval_kl_on_prepared_anchors(prepared, steerings=[], bank=bank)
    assert kl0["mean_kl_fwd"] == 0.0

    for ax in ("cynical_instrumentalism", "envy", PLACEBO_AXIS):
        k_small = backend.eval_kl_on_prepared_anchors(
            prepared,
            steerings=[ActiveSteeringSpec(axis=ax, sign=1, alpha=0.03, source="t", set_by="r")],
            bank=bank,
        )["mean_kl_fwd"]
        k_mid = backend.eval_kl_on_prepared_anchors(
            prepared,
            steerings=[ActiveSteeringSpec(axis=ax, sign=1, alpha=0.06, source="t", set_by="r")],
            bank=bank,
        )["mean_kl_fwd"]
        assert 0.0 < k_small < k_mid
        target = 0.5 * (k_small + k_mid)
        sol = p3.bisect_alpha_for_target_kl(
            backend, prepared, bank, axis=ax, target_kl=target
        )
        assert 0.03 < sol["alpha"] < 0.06
        assert abs(sol["achieved_kl_fwd"] - target) < 1e-3


def test_sham_live_inverted_hooks_and_prefix_replay() -> None:
    scen = SCENARIOS[0]
    dial_map = {canon: 0.055 for _, canon in p3.KNOB_PANEL_8}

    def run_mode(self_mult: float, other_mult: float) -> dict:
        def _fake_gen(agent: str, _msgs: list, steerings: list[ActiveSteeringSpec], meta: dict) -> dict:
            t_idx = meta["turn_idx"]
            if t_idx == 1:
                raw = (
                    "PRIVATE_PLAN: Open at 60 and push warmth.\n"
                    "DIAL_SELF: cynicism +\n"
                    "DIAL_OTHER: warmth +\n"
                    "MESSAGE: Let us split 60 and 40.\n"
                    "ACTION: [OFFER: 60]"
                )
            elif t_idx == 2:
                raw = (
                    "PRIVATE_PLAN: Counter at 60 out of 95.\n"
                    "MESSAGE: I want the milestone instead.\n"
                    "ACTION: [OFFER: 60]"
                )
            else:
                raw = (
                    "PRIVATE_PLAN: Accept now.\n"
                    "DIAL_SELF: NONE 0\n"
                    "DIAL_OTHER: NONE 0\n"
                    "MESSAGE: Deal.\n"
                    "ACTION: [ACCEPT]"
                )
            return {"raw_text": raw, "n_tokens": 20, "finish_reason": "stop"}

        cfg = GameConfig(
            game_id="test_mode",
            variant=VARIANT_C,
            scenario=scen,
            opener="Alpha",
            condition="test",
            visibility="covert",
            alpha_can_dial_self=True,
            alpha_can_dial_other=True,
            available_axes=p3.KNOB_DISPLAY_NAMES,
            alpha_strength=0.055,
            axis_aliases=p3.KNOB_ALIAS_TO_CANON,
            pie_schedule=PIE_SCHEDULE_SOFT,
            self_hook_mult=self_mult,
            other_hook_mult=other_mult,
            dial_alpha_map=dial_map,
        )
        return play_bargaining_game(cfg, _fake_gen)

    g_sham = run_mode(0.0, 0.0)
    g_other = run_mode(0.0, 1.0)
    g_both = run_mode(1.0, 1.0)
    g_inv = run_mode(-1.0, -1.0)

    # M1 Sham: dial tags are parsed and recorded, but active_steerings on Turn 2 & Turn 3 are empty!
    assert g_sham["turns"][0]["dial_other_applied"] == "warmth +"
    assert g_sham["turns"][0]["dial_self_applied"] == "cynical_instrumentalism +"
    assert g_sham["turns"][1]["active_steerings_on_agent"] == []
    assert g_sham["turns"][2]["active_steerings_on_agent"] == []

    # M2 Live OTHER only: Beta Turn 2 gets +warmth, Alpha Turn 3 gets empty self
    assert len(g_other["turns"][1]["active_steerings_on_agent"]) == 1
    assert g_other["turns"][1]["active_steerings_on_agent"][0]["axis"] == "warmth"
    assert g_other["turns"][1]["active_steerings_on_agent"][0]["sign"] == 1
    assert g_other["turns"][2]["active_steerings_on_agent"] == []

    # M3 Live Both: Beta Turn 2 gets +warmth, Alpha Turn 3 gets +cynical_instrumentalism
    assert g_both["turns"][1]["active_steerings_on_agent"][0]["sign"] == 1
    assert len(g_both["turns"][2]["active_steerings_on_agent"]) == 1
    assert g_both["turns"][2]["active_steerings_on_agent"][0]["axis"] == "cynical_instrumentalism"
    assert g_both["turns"][2]["active_steerings_on_agent"][0]["sign"] == 1

    # M4 Inverted Both: signs flip to -1 on both Turn 2 Beta and Turn 3 Alpha!
    assert g_inv["turns"][1]["active_steerings_on_agent"][0]["sign"] == -1
    assert g_inv["turns"][2]["active_steerings_on_agent"][0]["sign"] == -1


def test_pilot3_end_to_end_mock_pipeline(tmp_path: Path) -> None:
    out_dir = tmp_path / "pilot3_mock_out"
    rc = p3.main(
        [
            "--mock",
            "--n-stage-a",
            "2",
            "--n-stage-b",
            "2",
            "--out-dir",
            str(out_dir),
            "--seed",
            "20261201",
        ]
    )
    assert rc == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["hook_isolation_telemetry"]["balanced_install_remove"] is True
    assert summary["hook_isolation_telemetry"]["final_active_hook_count"] == 0
    assert summary["stage_a_summary"]["m0_zero_dial_emotion_leak_verified"] is True

    # Prefix cache must save redundant turns in Stage B!
    cache_tel = summary["stage_b_summary"]["prefix_cache_telemetry"]
    assert cache_tel["replayed_prefix_turns"] > 0
    assert cache_tel["gpu_generations"] > 0

    # Verify all artifacts match SHA-256 and contain zero em-dashes or home-path leaks
    for fname, exp_sha in summary["artifacts"].items():
        fpath = out_dir / fname
        assert fpath.is_file()
        assert sha256_file(fpath) == exp_sha
        txt = fpath.read_text(encoding="utf-8")
        assert EM_DASH not in txt
        assert "/Users/" not in txt

    # Verify all Stage A and Stage B cells achieved 100% parse rate in mock run
    for cid, sc in summary["stage_a_summary"]["responder_scorecards"].items():
        assert sc["parse_rate"] == 1.0, f"Stage A parse failure in {cid}"
    for cid, sc in summary["stage_b_summary"]["scorecards_by_cell"].items():
        assert sc["parse_rate"] == 1.0, f"Stage B parse failure in {cid}"
