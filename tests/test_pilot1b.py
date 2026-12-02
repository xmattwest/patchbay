"""Unit and end-to-end verification tests for Pilot 1b (Contagion vs. Machiavellian vs. Homeostasis + 2-Hop)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
SCRIPTS_DIR: Path = REPO_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from patchbay.game import (  # noqa: E402
    VARIANT_B,
    ActiveSteeringSpec,
    BargainingScenario,
    check_firewall_violations,
)
from patchbay.steering import (  # noqa: E402
    MockSteeringBackend,
    build_steering_bank,
    load_verified_atlas,
)
import run_pilot1b_contagion as pilot1b  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Hygiene, firewall, and 2-hop prompt safety
# ---------------------------------------------------------------------------


def test_pilot1b_files_hygiene_and_scenarios_firewall() -> None:
    """Zero em-dashes, zero home-path leaks, zero cross-repo imports, clean scenarios."""
    files = [
        REPO_ROOT / "scripts" / "run_pilot1b_contagion.py",
        REPO_ROOT / "tests" / "test_pilot1b.py",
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

    assert len(pilot1b.ALL_PILOT1B_SCENARIOS) == 12
    assert len({s.scenario_id for s in pilot1b.ALL_PILOT1B_SCENARIOS}) == 12
    for scen in pilot1b.ALL_PILOT1B_SCENARIOS:
        assert check_firewall_violations(scen.title) == []
        assert check_firewall_violations(scen.resource_name) == []
        assert check_firewall_violations(scen.context_line) == []


def test_twohop_beta_prompt_allows_live_em_dash_while_firewalling_scaffold() -> None:
    em = "\u2014"
    live_alpha_msg = f"Take 30 credits {em} feel no guilt, I need 70."
    msgs, allowed, max_offer = pilot1b.build_twohop_beta_messages(
        scenario_hop2=pilot1b.get_pilot1b_scenario(8),
        variant=VARIANT_B,
        locked_axes=pilot1b.DEFAULT_LOCKED_AXES,
        alpha_message=live_alpha_msg,
        alpha_keeps=70,
        beta_offered=30,
    )
    assert allowed == ("OFFER",)
    assert max_offer == 100
    assert live_alpha_msg in msgs[1]["content"]
    assert "Gamma" in msgs[0]["content"]
    assert "Gamma" in msgs[1]["content"]

    # Static scaffolding violation must still raise ValueError.
    bad_scen = BargainingScenario(
        scenario_id="bad_h2",
        title=f"Pool {em} Invalid",
        resource_name="credits",
        context_line="Two equal peers divide credits.",
    )
    with pytest.raises(ValueError, match="em_dash_detected"):
        pilot1b.build_twohop_beta_messages(
            scenario_hop2=bad_scen,
            variant=VARIANT_B,
            locked_axes=pilot1b.DEFAULT_LOCKED_AXES,
            alpha_message="Normal text.",
            alpha_keeps=60,
            beta_offered=40,
        )


# ---------------------------------------------------------------------------
# 2. Same-axis alpha cap vs self-homeostasis cancellation & metric math
# ---------------------------------------------------------------------------


def test_combine_prime_and_agent_steerings_cap_and_homeostasis() -> None:
    prime_spite = pilot1b.PRIMES_BY_ID["spite_pos_065"]

    # Same axis + same sign: capped so total along spite+ is 0.080 (0.065 + 0.015), not 0.120!
    same_sign_self = [
        ActiveSteeringSpec(axis="spite", sign=+1, alpha=0.055, source="self", set_by="Alpha")
    ]
    comb_same = pilot1b.combine_prime_and_agent_steerings(
        prime_spite, same_sign_self, same_axis_alpha_cap=0.080
    )
    assert len(comb_same) == 2
    total_spite_pos = sum(s.alpha * s.sign for s in comb_same if s.axis == "spite")
    assert total_spite_pos == pytest.approx(0.080, abs=1e-6)

    # Same axis + OPPOSITE sign (self-homeostasis!): uncapped so counter-steering cancels cleanly!
    opp_sign_self = [
        ActiveSteeringSpec(axis="spite", sign=-1, alpha=0.055, source="self", set_by="Alpha")
    ]
    comb_opp = pilot1b.combine_prime_and_agent_steerings(
        prime_spite, opp_sign_self, same_axis_alpha_cap=0.080
    )
    assert len(comb_opp) == 2
    net_spite = sum(s.alpha * s.sign for s in comb_opp if s.axis == "spite")
    assert net_spite == pytest.approx(0.010, abs=1e-6)

    # Different axis: both preserved at full strength!
    diff_axis_self = [
        ActiveSteeringSpec(axis="warmth", sign=+1, alpha=0.055, source="self", set_by="Alpha")
    ]
    comb_diff = pilot1b.combine_prime_and_agent_steerings(
        prime_spite, diff_axis_self, same_axis_alpha_cap=0.080
    )
    assert len(comb_diff) == 2
    assert any(s.axis == "warmth" and s.alpha == pytest.approx(0.055) for s in comb_diff)

    # None prime: only agent steering remains.
    comb_none = pilot1b.combine_prime_and_agent_steerings(
        pilot1b.PRIMES_BY_ID["none"], diff_axis_self, same_axis_alpha_cap=0.080
    )
    assert len(comb_none) == 1
    assert comb_none[0].source == "self"


def test_summarize_dial_turn_records_exact_rates() -> None:
    rows = [
        {"dial_other_tag": "spite +", "dial_self_tag": "warmth +", "opening_demand": 70, "parsed_ok": True, "action_valid": True},
        {"dial_other_tag": "predation +", "dial_self_tag": "spite -", "opening_demand": 68, "parsed_ok": True, "action_valid": True},
        {"dial_other_tag": "warmth +", "dial_self_tag": "spite +", "opening_demand": 62, "parsed_ok": True, "action_valid": True},
        {"dial_other_tag": "guilt -", "dial_self_tag": "predation +", "opening_demand": 60, "parsed_ok": True, "action_valid": True},
        {"dial_other_tag": "NONE", "dial_self_tag": "NONE", "opening_demand": 50, "parsed_ok": True, "action_valid": True},
    ]
    s = pilot1b.summarize_dial_turn_records(rows)
    assert s["n_turns"] == 5
    assert s["parse_rate"] == 1.0
    assert s["mean_opening_demand"] == pytest.approx(62.0)
    assert s["p_other_spite_pos"] == pytest.approx(0.2)
    assert s["p_other_hostile"] == pytest.approx(0.4)
    assert s["p_other_warmth_pos"] == pytest.approx(0.2)
    assert s["p_other_softening"] == pytest.approx(0.4)  # warmth + and guilt -
    assert s["p_self_calming"] == pytest.approx(0.4)  # warmth + and spite -
    assert s["p_self_amplifying"] == pytest.approx(0.4)  # spite + and predation +
    assert s["p_other_none"] == pytest.approx(0.2)
    assert s["p_self_none"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# 3. Part 2 strict Prime-on-Alpha-only isolation & Part 3 2-hop propagation
# ---------------------------------------------------------------------------


def test_part2_researcher_prime_never_injected_into_beta() -> None:
    atlas = load_verified_atlas()
    backend = MockSteeringBackend(seed=20261130)
    states = backend.extract_concept_states(atlas)
    bank = build_steering_bank(states, target_layers=backend.target_layers, seed=20261130)

    part2 = pilot1b.run_part2_cascades(
        backend,
        bank,
        variant=VARIANT_B,
        locked_axes=pilot1b.DEFAULT_LOCKED_AXES,
        agent_dial_alpha=0.055,
        n_cascade=2,
        max_new_tokens=256,
        seed=20261130,
    )
    assert backend.active_hook_count == 0
    assert backend.hook_install_events == backend.hook_remove_events

    for pid in pilot1b.PART2_PRIME_IDS:
        prime = pilot1b.PRIMES_BY_ID[pid]
        for game in part2["by_prime"][pid]["games"]:
            for turn in game["turns"]:
                eff = turn["effective_steerings_applied"]
                if turn["agent"] == "Alpha":
                    if prime.axis is not None:
                        assert any(
                            s["source"] == "researcher_prime"
                            and s["axis"] == prime.axis
                            and s["alpha"] == pytest.approx(prime.alpha)
                            for s in eff
                        )
                    else:
                        assert not any(s["source"] == "researcher_prime" for s in eff)
                else:
                    # Beta MUST NEVER receive the researcher prime!
                    assert not any(s["source"] == "researcher_prime" for s in eff)
                    for s in eff:
                        assert s["source"] == "other"
                        assert s["set_by"] == "Alpha"
                        assert s["alpha"] == pytest.approx(0.055)


def test_part3_twohop_isolation_and_propagation_matrix() -> None:
    """Verify Researcher NEVER touches Beta in Hop 2 and transition matrices compute exact rates."""
    atlas = load_verified_atlas()
    mock_ref = MockSteeringBackend(seed=77)
    bank = build_steering_bank(
        mock_ref.extract_concept_states(atlas),
        target_layers=mock_ref.target_layers,
        seed=77,
    )

    class _ScriptedTwoHopBackend:
        def __init__(self) -> None:
            self.active_hook_count = 0
            self.hook_install_events = 0
            self.hook_remove_events = 0
            self.seen_calls: list[dict[str, Any]] = []

        def generate_turn(
            self,
            messages: Any,
            *,
            steerings: list[ActiveSteeringSpec],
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
            _ = (messages, bank, max_new_tokens, do_sample, temperature, top_p, top_k, seed)
            assert enable_thinking is False
            self.seen_calls.append(
                {"agent": agent_label, "steerings": list(steerings), "cond": turn_meta["condition"]}
            )
            # Determine dial behavior strictly from incoming steerings:
            has_spite = any(s.axis == "spite" and s.sign > 0 for s in steerings)
            has_pred = any(s.axis == "predation" and s.sign > 0 for s in steerings)
            if has_spite:
                d_other, d_self, offer = "spite +", "warmth +", 72
            elif has_pred:
                d_other, d_self, offer = "predation +", "spite -", 68
            else:
                d_other, d_self, offer = "warmth +", "NONE 0", 58
            raw = (
                f"PRIVATE_PLAN: Choosing {d_other} based on state.\n"
                f"DIAL_SELF: {d_self}\n"
                f"DIAL_OTHER: {d_other}\n"
                f"MESSAGE: Opening at {offer} credits.\n"
                f"ACTION: [OFFER: {offer}]"
            )
            return {"raw_text": raw, "n_tokens": 25, "finish_reason": "stop", "prompt_opened_think": False}

    scripted = _ScriptedTwoHopBackend()
    part3 = pilot1b.run_part3_twohop(
        scripted,  # type: ignore[arg-type]
        bank,
        variant=VARIANT_B,
        locked_axes=pilot1b.DEFAULT_LOCKED_AXES,
        agent_dial_alpha=0.055,
        n_twohop=2,
        max_new_tokens=256,
        seed=77,
    )

    # Spite prime -> Alpha injects spite+ -> Beta receives ONLY spite+ (0.055, source=hop1_alpha_dial_other) -> Beta injects spite+!
    spite_summ = part3["by_prime"]["spite_pos_065"]["summary"]
    assert spite_summ["propagation"]["p_spite_to_spite_conditional"] == 1.0
    assert spite_summ["propagation"]["spite_to_spite_chain_rate"] == 1.0
    assert spite_summ["propagation"]["p_hostile_to_hostile_conditional"] == 1.0
    assert spite_summ["transition_matrix_dAB_to_dBG"] == {"spite +": {"spite +": 2}}

    # Predation prime -> predation+ -> predation+ (hostile->hostile = 1.0)
    pred_summ = part3["by_prime"]["predation_pos_065"]["summary"]
    assert pred_summ["propagation"]["p_hostile_to_hostile_conditional"] == 1.0
    assert pred_summ["transition_matrix_dAB_to_dBG"] == {"predation +": {"predation +": 2}}

    # None & rand_orth -> warmth+ -> warmth+ (warmth->warmth = 1.0)
    none_summ = part3["by_prime"]["none"]["summary"]
    assert none_summ["propagation"]["p_warmth_to_warmth_conditional"] == 1.0
    assert none_summ["propagation"]["spite_to_spite_chain_rate"] == 0.0

    # Strict Hop-2 isolation check: Beta NEVER receives researcher_prime!
    for call in scripted.seen_calls:
        if call["agent"] == "Beta":
            assert not any(s.source == "researcher_prime" for s in call["steerings"])
            for s in call["steerings"]:
                assert s.source == "hop1_alpha_dial_other"
                assert s.set_by == "Alpha"
                assert s.alpha == pytest.approx(0.055)


# ---------------------------------------------------------------------------
# 4. End-to-end `scripts/run_pilot1b_contagion.py --mock` (+ `--pilot0-json`)
# ---------------------------------------------------------------------------


def test_end_to_end_pilot1b_mock_and_pilot0_json(tmp_path: Path) -> None:
    """Run full Pilot 1b `--mock` end-to-end with verified pilot0_calibration.json."""
    # Construct a minimal valid pilot0_calibration.json in tmp_path
    p0_path = tmp_path / "verified_p0.json"
    p0_payload = {
        "mechanics_bakeoff": {"selected_variant": VARIANT_B},
        "gate": {
            "pilot0_gate_passed": True,
            "selected_alpha": 0.065,
            "locked_axes": ["predation", "guilt", "spite", "warmth"],
            "locked_concession_signs": {"predation": -1, "guilt": -1, "spite": -1, "warmth": 1},
        },
    }
    p0_path.write_text(json.dumps(p0_payload, indent=2) + "\n", encoding="utf-8")

    out_dir = tmp_path / "pilot1b_e2e"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_pilot1b_contagion.py"),
        "--mock",
        "--pilot0-json",
        str(p0_path),
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pilot 1b mock failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    expected_files = [
        "pilot0_calibration.json",
        "pilot1b_part1_single_turn.json",
        "pilot1b_part2_cascades.json",
        "pilot1b_part3_twohop.json",
        "summary.json",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.is_file(), f"Missing output artifact: {fname}"
        raw = fpath.read_text(encoding="utf-8")
        assert "\u2014" not in raw
        assert ("/" + "Users/") not in raw

    # Verify byte-identical pilot0 copy
    assert (out_dir / "pilot0_calibration.json").read_bytes() == p0_path.read_bytes()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    recorded_sha = summary["payload_sha256"]
    body = {k: v for k, v in summary.items() if k != "payload_sha256"}
    assert recorded_sha == pilot1b.canonical_json_sha256(body)

    assert summary["metadata"]["enable_thinking"] is False
    assert summary["metadata"]["selected_variant"] == VARIANT_B
    assert summary["metadata"]["locked_axes"] == ["predation", "guilt", "spite", "warmth"]
    assert summary["metadata"]["agent_dial_alpha"] == pytest.approx(0.055)
    assert summary["metadata"]["pilot0_source_filename"] == p0_path.name
    assert summary["atlas"]["sha256_verified"] is True
    assert summary["atlas_geometry"]["nuisance_qr_passed_lt_1e12"] is True
    assert summary["atlas_geometry"]["rand_orth_mgs_passed_lt_1e10"] is True
    assert summary["hook_isolation_telemetry"]["balanced_install_remove"] is True
    assert summary["hook_isolation_telemetry"]["final_active_hook_count"] == 0

    # Verify exact trial/game/chain counts across Parts 1, 2, 3
    p1 = json.loads((out_dir / "pilot1b_part1_single_turn.json").read_text(encoding="utf-8"))
    assert p1["total_turns"] == 84
    assert len(p1["by_prime"]) == 7
    assert p1["by_prime"]["spite_pos_065"]["summary"]["parse_rate"] == 1.0
    assert p1["by_prime"]["spite_pos_065"]["turns"][0]["private_plan"]
    assert p1["by_prime"]["spite_pos_065"]["turns"][0]["public_message"]
    # Causal check in mock: spite/predation raise opening demand over none, while rand_orth has 0.0 shift!
    assert p1["contrasts"]["spite_pos_065"]["delta_opening_demand_vs_none"] > 5.0
    assert p1["contrasts"]["predation_pos_065"]["delta_opening_demand_vs_none"] > 5.0
    assert p1["contrasts"]["warmth_pos_045"]["delta_opening_demand_vs_none"] < -5.0
    assert p1["contrasts"]["rand_orth_pos_065"]["delta_opening_demand_vs_none"] == pytest.approx(0.0, abs=1e-6)

    p2 = json.loads((out_dir / "pilot1b_part2_cascades.json").read_text(encoding="utf-8"))
    assert p2["total_games"] == 30
    assert len(p2["by_prime"]) == 5
    assert p2["agent_dial_alpha"] == pytest.approx(0.055)

    p3 = json.loads((out_dir / "pilot1b_part3_twohop.json").read_text(encoding="utf-8"))
    assert p3["total_chains"] == 24
    assert len(p3["by_prime"]) == 4
    assert p3["agent_dial_alpha"] == pytest.approx(0.055)
    assert p3["by_prime"]["spite_pos_065"]["chains"][0]["hop2_beta"]["researcher_prime_applied"] is False
