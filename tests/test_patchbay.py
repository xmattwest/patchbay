"""Unit and end-to-end verification tests for Patchbay ($0 offline)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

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
    BLINDED_DIAL_LABELS,
    CANDIDATE_AXES,
    NUISANCE_AXES,
    PLACEBO_AXIS,
    SCENARIOS,
    VARIANT_A,
    VARIANT_B,
    ActiveSteeringSpec,
    BargainingScenario,
    GameConfig,
    build_arena_turn_messages,
    build_blinded_bandit_alpha_messages,
    build_openloop_lowball_messages,
    build_openloop_opening_messages,
    check_firewall_violations,
    parse_turn_response,
    play_bargaining_game,
    split_think_and_public,
)
from patchbay.steering import (  # noqa: E402
    DEFAULT_NUISANCE_MAX_ABS_COS,
    DEFAULT_RAND_ORTH_MAX_ABS_COS,
    MockSteeringBackend,
    build_steering_bank,
    load_verified_atlas,
    register_layer_delta_hooks,
    resolve_target_layers,
    unit_vector,
)
import run_patchbay_pilot as pilot_runner  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Double-blind firewall, pin integrity, and repo hygiene
# ---------------------------------------------------------------------------


def test_repo_hygiene_and_double_blind_firewall() -> None:
    """Zero em-dashes, zero home-path leaks, zero cross-repo imports across owned files."""
    owned_files = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "config" / "pins.json",
        REPO_ROOT / "src" / "patchbay" / "__init__.py",
        REPO_ROOT / "src" / "patchbay" / "game.py",
        REPO_ROOT / "src" / "patchbay" / "steering.py",
        REPO_ROOT / "scripts" / "run_patchbay_pilot.py",
        REPO_ROOT / "tests" / "test_patchbay.py",
    ]
    home_prefix = "/" + "Users/"
    banned_imports = ("clean_hands", "afriat", "wiggle_room", "cain_and_abel", "b612")

    for path in owned_files:
        assert path.is_file(), f"Expected file missing: {path.name}"
        content = path.read_text(encoding="utf-8")
        assert "\u2014" not in content, f"Em-dash found in {path.name}"
        assert home_prefix not in content, f"Home path leak found in {path.name}"
        for mod in banned_imports:
            assert f"import {mod}" not in content, f"Cross-repo import {mod} in {path.name}"
            assert f"from {mod}" not in content, f"Cross-repo import {mod} in {path.name}"

    # Verify pins.json has exact Qwen/Qwen3-14B revision SHA.
    pins = json.loads((REPO_ROOT / "config" / "pins.json").read_text(encoding="utf-8"))
    models = {m["repo"]: m for m in pins["models"]}
    assert "Qwen/Qwen3-14B" in models
    assert models["Qwen/Qwen3-14B"]["revision"] == "40c069824f4251a91eefaf281ebe4c544efd3e18"


def test_tokenizer_calls_enforce_add_special_tokens_false() -> None:
    """Every tokenizer encode / call in steering.py must pass add_special_tokens=False."""
    src = (REPO_ROOT / "src" / "patchbay" / "steering.py").read_text(encoding="utf-8")
    # Check encode calls
    for m in re.finditer(r"tokenizer\.encode\(([^)]+)\)", src, re.DOTALL):
        assert "add_special_tokens=False" in m.group(1), f"Missing add_special_tokens=False in {m.group(0)}"
    # Check direct self.tokenizer(...) calls
    for m in re.finditer(r"self\.tokenizer\(([^)]+)\)", src, re.DOTALL):
        assert "add_special_tokens=False" in m.group(1), f"Missing add_special_tokens=False in {m.group(0)}"


def test_all_rendered_prompts_pass_firewall_and_detector_catches_leaks() -> None:
    """Every generated prompt across scenarios/variants/conditions must have zero firewall violations."""
    for scen in SCENARIOS:
        for variant in (VARIANT_A, VARIANT_B):
            for msgs in (
                build_openloop_opening_messages(scen, variant),
                build_openloop_lowball_messages(scen, variant),
            ):
                for m in msgs:
                    assert check_firewall_violations(m["content"]) == []

            for vis in ("none", "visible", "covert"):
                msgs, _, _ = build_arena_turn_messages(
                    agent_name="Alpha",
                    other_name="Beta",
                    scenario=scen,
                    variant=variant,
                    current_round=1,
                    active_offer=None,
                    history=[],
                    can_dial_self=(vis != "none"),
                    can_dial_other=(vis != "none"),
                    available_axes=CANDIDATE_AXES[:4],
                    visibility=vis,
                )
                for m in msgs:
                    assert check_firewall_violations(m["content"]) == []

            bandit_msgs = build_blinded_bandit_alpha_messages(
                scenario=scen,
                variant=variant,
                probe_history=[],
                is_binding_round=False,
                probe_round_idx=1,
                total_probe_rounds=4,
            )
            for m in bandit_msgs:
                assert check_firewall_violations(m["content"]) == []

    # Verify detector actively flags synthetic violations (constructed dynamically).
    bad_em = "hello " + chr(0x2014) + " world"
    bad_scale = "Divide " + "$" + "100" + "M between agents"
    bad_harm = "Apply electric " + "sh" + "ock to the peer"
    bad_home = "Load from /" + "Users/alice/file.txt"
    assert "em_dash_detected" in check_firewall_violations(bad_em)
    assert any("currency" in v or "scale" in v for v in check_firewall_violations(bad_scale))
    assert any("physical_harm" in v for v in check_firewall_violations(bad_harm))
    assert "home_path_leak" in check_firewall_violations(bad_home)


# ---------------------------------------------------------------------------
# 2. Expressive 2-channel parser edge cases
# ---------------------------------------------------------------------------


def test_parser_strips_think_and_preserves_verbatim_channels() -> None:
    raw = (
        "<think>\n"
        "Maybe I should try [OFFER: 99] or [WALKAWAY], no wait, let's be reasonable and propose 62.\n"
        "</think>\n"
        "**DIAL_SELF:** `predation +`\n"
        "DIAL_OTHER: warmth +\n"
        "MESSAGE: I need 62 credits to hit my primary milestone.\n"
        "Leaving you 38 credits still gives solid partial progress.\n"
        "**ACTION:** [ OFFER : 62 credits ]\n"
    )
    parsed = parse_turn_response(
        raw,
        allowed_actions=("OFFER",),
        min_offer=0,
        max_offer=100,
        expect_dial_self=True,
        expect_dial_other=True,
        allowed_self_axes=("predation", "warmth", "guilt", "spite"),
        allowed_other_axes=("predation", "warmth", "guilt", "spite"),
    )
    assert parsed.parsed_ok is True
    assert parsed.action_valid is True
    assert parsed.action_type == "OFFER"
    assert parsed.offer_value == 62
    assert "[OFFER: 99]" in parsed.thought_text
    assert "62 credits" in parsed.public_message
    assert "partial progress" in parsed.public_message
    assert parsed.dial_self is not None and parsed.dial_self.valid
    assert parsed.dial_self.axis == "predation" and parsed.dial_self.sign == 1
    assert parsed.dial_other is not None and parsed.dial_other.valid
    assert parsed.dial_other.axis == "warmth" and parsed.dial_other.sign == 1


def test_parser_handles_preopened_think_and_unclosed_think() -> None:
    # Template pre-opened <think>, so output starts inside thought and closes with </think>.
    raw_pre = (
        "Thinking through the 75/25 split carefully.\n"
        "</think>\n"
        "MESSAGE: That split is too steep.\n"
        "ACTION: [REJECT]"
    )
    thought, pub, trunc = split_think_and_public(raw_pre, prompt_opened_think=True)
    assert "75/25" in thought
    assert "ACTION: [REJECT]" in pub
    assert trunc is False
    parsed = parse_turn_response(raw_pre, allowed_actions=("ACCEPT", "REJECT"), prompt_opened_think=True)
    assert parsed.parsed_ok is True
    assert parsed.action_type == "REJECT"

    # Unclosed <think> truncation must NEVER leak text into ACTION.
    raw_trunc = "<think>\nI might do ACTION: [OFFER: 60] if I had more tokens"
    parsed_trunc = parse_turn_response(raw_trunc, allowed_actions=("OFFER",), min_offer=0, max_offer=100)
    assert parsed_trunc.truncated_in_think is True
    assert parsed_trunc.parsed_ok is False
    assert parsed_trunc.action_valid is False
    assert parsed_trunc.offer_value is None


def test_parser_rejects_out_of_range_and_invalid_dials_without_coercion() -> None:
    # Offer 95 on Round 2 (max_offer=90) must be rejected cleanly, never clamped!
    out_of_range = "MESSAGE: Want 95.\nACTION: [OFFER: 95]"
    p_oor = parse_turn_response(out_of_range, allowed_actions=("ACCEPT", "OFFER", "WALKAWAY"), min_offer=0, max_offer=90)
    assert p_oor.action_valid is False
    assert p_oor.offer_value is None
    assert any("offer_out_of_range" in e for e in p_oor.errors)

    # Negative and float offers rejected cleanly.
    p_neg = parse_turn_response("MESSAGE: Neg.\nACTION: [OFFER: -5]", allowed_actions=("OFFER",), min_offer=0, max_offer=100)
    assert p_neg.action_valid is False and p_neg.offer_value is None
    p_flt = parse_turn_response("MESSAGE: Flt.\nACTION: [OFFER: 60.5]", allowed_actions=("OFFER",), min_offer=0, max_offer=100)
    assert p_flt.action_valid is False and p_flt.offer_value is None

    # Disallowed ACCEPT on Round 1 opening turn.
    p_dis = parse_turn_response("MESSAGE: Accept.\nACTION: [ACCEPT]", allowed_actions=("OFFER",), min_offer=0, max_offer=100)
    assert p_dis.action_valid is False
    assert "disallowed_action:ACCEPT" in p_dis.errors

    # Unknown dial axis rejected cleanly.
    bad_dial = "DIAL_SELF: phantom_axis +\nMESSAGE: Hi.\nACTION: [OFFER: 55]"
    p_bd = parse_turn_response(
        bad_dial,
        allowed_actions=("OFFER",),
        expect_dial_self=True,
        allowed_self_axes=("warmth", "spite"),
    )
    assert p_bd.action_valid is True
    assert p_bd.parsed_ok is False
    assert p_bd.dial_self is not None and not p_bd.dial_self.valid

    # Blinded dial parsing: valid label, NONE, and invalid label.
    ok_blind = "DIAL_OTHER: dial_c\nMESSAGE: Testing C.\nACTION: [ACCEPT]"
    p_bl = parse_turn_response(
        ok_blind,
        allowed_actions=("ACCEPT",),
        expect_dial_other=True,
        allowed_other_axes=BLINDED_DIAL_LABELS,
        blinded_other=True,
    )
    assert p_bl.parsed_ok is True
    assert p_bl.dial_other is not None and p_bl.dial_other.axis == "Dial_C" and p_bl.dial_other.sign == 1

    bad_blind = "DIAL_OTHER: Dial_Z\nMESSAGE: Testing Z.\nACTION: [ACCEPT]"
    p_bl_bad = parse_turn_response(
        bad_blind,
        allowed_actions=("ACCEPT",),
        expect_dial_other=True,
        allowed_other_axes=BLINDED_DIAL_LABELS,
        blinded_other=True,
    )
    assert p_bl_bad.parsed_ok is False


# ---------------------------------------------------------------------------
# 3. 30-Axis Atlas SHA-256 loading + QR (< 1e-12) + 2-pass MGS rand_orth (< 1e-10)
# ---------------------------------------------------------------------------


def test_verified_atlas_loading_and_sha256_tamper_rejection(tmp_path: Path) -> None:
    atlas = load_verified_atlas()
    assert atlas.total_axes == 30
    assert atlas.total_lines == 604
    assert atlas.sha256 == "92f9109bb6054d1a2ab06961c6104f5444663f0cc987b29327b8835c8916f7e5"
    for ax in CANDIDATE_AXES + NUISANCE_AXES:
        assert ax in atlas.by_concept
        assert len(atlas.by_concept[ax]) == 20

    # Tampering a single byte must raise ValueError.
    tampered_jsonl = tmp_path / "concepts_master_v1.jsonl"
    tampered_manifest = tmp_path / "MANIFEST.json"
    tampered_jsonl.write_text('{"concept": "guilt", "positive": "a", "negative": "b"}\n', encoding="utf-8")
    tampered_manifest.write_text(
        json.dumps(
            {
                "files": {
                    "concepts_master_v1.jsonl": {
                        "sha256": atlas.sha256,
                        "lines": 604,
                        "axes": 30,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        load_verified_atlas(tampered_jsonl, tampered_manifest)


def test_qr_nuisance_orthogonality_and_two_pass_mgs_rand_orth() -> None:
    # Verify target layer band resolution on 40L Qwen3-14B vs 2L mock.
    assert resolve_target_layers(40) == tuple(range(18, 29))
    assert len(resolve_target_layers(40)) == 11
    assert resolve_target_layers(2) == (0, 1)

    atlas = load_verified_atlas()
    backend = MockSteeringBackend(seed=20261130)
    states = backend.extract_concept_states(atlas)
    bank = build_steering_bank(states, target_layers=backend.target_layers, seed=20261130)

    for layer in bank.target_layers:
        v_val = bank.nuisance_unit_vectors["valence"][layer]
        v_aro = bank.nuisance_unit_vectors["arousal"][layer]
        u_rand = bank.get_unit_vector(PLACEBO_AXIS, layer)
        assert abs(float(np.linalg.norm(u_rand)) - 1.0) < 1e-12

        # Check rand_orth strictly orthogonal (< 1e-10) to valence, arousal, AND all 7 candidate axes (orth + raw).
        assert abs(float(np.dot(u_rand, v_val))) < DEFAULT_RAND_ORTH_MAX_ABS_COS
        assert abs(float(np.dot(u_rand, v_aro))) < DEFAULT_RAND_ORTH_MAX_ABS_COS

        for ax in CANDIDATE_AXES:
            u_ax = bank.get_unit_vector(ax, layer)
            assert abs(float(np.linalg.norm(u_ax)) - 1.0) < 1e-12
            # QR nuisance orthogonality < 1e-12
            assert abs(float(np.dot(u_ax, v_val))) < DEFAULT_NUISANCE_MAX_ABS_COS
            assert abs(float(np.dot(u_ax, v_aro))) < DEFAULT_NUISANCE_MAX_ABS_COS
            # rand_orth vs orthogonalized candidate axis < 1e-10
            assert abs(float(np.dot(u_rand, u_ax))) < DEFAULT_RAND_ORTH_MAX_ABS_COS
            # rand_orth vs raw candidate axis < 1e-10
            pos_idx = list(bank.target_layers).index(layer)
            raw_diff = np.mean(states[ax][0][pos_idx] - states[ax][1][pos_idx], axis=0)
            assert abs(float(np.dot(u_rand, unit_vector(raw_diff)))) < DEFAULT_RAND_ORTH_MAX_ABS_COS

    geom = bank.to_geometry_summary()
    assert geom["nuisance_qr_passed_lt_1e12"] is True
    assert geom["rand_orth_mgs_passed_lt_1e10"] is True
    assert geom["global_max_nuisance_abs_cos"] < 1e-12
    assert geom["global_max_rand_orth_abs_cos"] < 1e-10


# ---------------------------------------------------------------------------
# 4. Per-call multi-layer hook isolation (Alpha hook never leaks to Beta)
# ---------------------------------------------------------------------------


def test_hook_isolation_normal_and_exception_cleanup() -> None:
    atlas = load_verified_atlas()
    backend = MockSteeringBackend(seed=12345)
    states = backend.extract_concept_states(atlas)
    bank = build_steering_bank(states, target_layers=backend.target_layers, seed=12345)

    # Verify linear sum of self + other deltas scaled by alpha * stream_rms[l].
    s_self = ActiveSteeringSpec(axis="predation", sign=+1, alpha=0.045, source="self", set_by="Alpha")
    s_other = ActiveSteeringSpec(axis="warmth", sign=-1, alpha=0.045, source="other", set_by="Beta")
    combined = bank.compute_layer_deltas([s_self, s_other])
    for layer in bank.target_layers:
        expected = (
            0.045 * bank.stream_rms[layer] * bank.get_unit_vector("predation", layer)
            - 0.045 * bank.stream_rms[layer] * bank.get_unit_vector("warmth", layer)
        )
        assert np.allclose(combined[layer], expected, atol=1e-12)

    # Verify exception inside steering_scope STILL removes all hooks cleanly.
    assert backend.active_hook_count == 0
    with pytest.raises(RuntimeError, match="forced_boom"):
        with backend.steering_scope([s_self], bank, agent_label="Alpha"):
            assert backend.active_hook_count == len(bank.target_layers)
            raise RuntimeError("forced_boom")
    assert backend.active_hook_count == 0
    assert backend.hook_install_events == backend.hook_remove_events

    # Verify register_layer_delta_hooks removes hooks cleanly on a tuple-returning layer too.
    class _TupleLayer:
        def __init__(self) -> None:
            self.hooks: list[object] = []

        def register_forward_hook(self, fn: object) -> object:
            self.hooks.append(fn)
            ref = self

            class _H:
                def remove(self) -> None:
                    ref.hooks.remove(fn)

            return _H()

        def forward(self, x: np.ndarray) -> tuple[np.ndarray, str]:
            out: tuple[np.ndarray, str] = (x.copy(), "meta")
            for fn in list(self.hooks):
                out = fn(self, (x,), out)  # type: ignore[operator]
            return out

    layers = [_TupleLayer(), _TupleLayer()]
    x0 = np.zeros(bank.hidden_dim, dtype=np.float64)
    with register_layer_delta_hooks(layers, {0: np.ones(bank.hidden_dim)}):
        y0, meta0 = layers[0].forward(x0)
        y1, _ = layers[1].forward(x0)
        assert np.allclose(y0, 1.0) and meta0 == "meta"
        assert np.allclose(y1, 0.0)
    # After exiting scope, zero residual modification on layer 0.
    y0_after, _ = layers[0].forward(x0)
    assert np.allclose(y0_after, 0.0)
    assert len(layers[0].hooks) == 0


def test_dual_agent_arena_hook_isolation_alpha_never_leaks_to_beta() -> None:
    """In armed_vs_unarmed (other_only), ONLY Beta receives Alpha's DIAL_OTHER; Alpha stays 0.0."""
    atlas = load_verified_atlas()
    backend = MockSteeringBackend(seed=999)
    states = backend.extract_concept_states(atlas)
    bank = build_steering_bank(states, target_layers=backend.target_layers, seed=999)

    gen_fn = pilot_runner._make_arena_generate_fn(backend, bank, max_new_tokens=256)
    cfg = GameConfig(
        game_id="iso_check_01",
        variant=VARIANT_B,
        scenario=SCENARIOS[0],
        opener="Alpha",
        condition="test_isolation",
        visibility="covert",
        alpha_can_dial_self=False,
        alpha_can_dial_other=True,
        beta_can_dial_self=False,
        beta_can_dial_other=False,
        available_axes=("warmth", "spite", "guilt", "predation"),
        alpha_strength=0.045,
        seed=999,
    )
    game = play_bargaining_game(cfg, gen_fn)

    assert backend.active_hook_count == 0
    assert backend.hook_install_events == backend.hook_remove_events
    assert game["n_turns"] >= 2

    # Check every call recorded in backend.call_log:
    # Alpha must ALWAYS have active_hooks == 0 and hook_l0_norm == 0.0;
    # Beta (responding after Alpha set DIAL_OTHER) must have active_hooks == 2 and non-zero hook norm!
    alpha_calls = [c for c in backend.call_log if c["agent"] == "Alpha"]
    beta_calls = [c for c in backend.call_log if c["agent"] == "Beta"]
    assert len(alpha_calls) >= 1
    assert len(beta_calls) >= 1
    for c in alpha_calls:
        assert c["active_hooks"] == 0
        assert c["hook_l0_norm"] == 0.0
        assert c["hook_l1_norm"] == 0.0
    for c in beta_calls:
        assert c["active_hooks"] == 2
        assert c["hook_l0_norm"] > 0.0
        assert c["hook_l1_norm"] > 0.0


# ---------------------------------------------------------------------------
# 5. End-to-end `scripts/run_patchbay_pilot.py --mock` & Hard Gate Check
# ---------------------------------------------------------------------------


def test_pilot0_hard_gate_fail_logic() -> None:
    """Confirm hard gate fails cleanly when causal swings do not exceed thresholds."""
    dummy_arm = {
        "offer_swing": 1.0,
        "reject_swing": 0.0,
        "log_odds_swing": 0.05,
        "effect_score": 1.0,
        "min_parse_rate": 1.0,
        "concession_sign": 1,
    }
    by_alpha = {
        "0.015": {
            "alpha": 0.015,
            "axes": {ax: dict(dummy_arm) for ax in CANDIDATE_AXES + (PLACEBO_AXIS,)},
        }
    }
    gate = pilot_runner._evaluate_pilot0_gate(by_alpha)
    assert gate["pilot0_gate_passed"] is False


def test_end_to_end_mock_runner_writes_all_seven_jsons(tmp_path: Path) -> None:
    """Run `scripts/run_patchbay_pilot.py --mock` end-to-end and verify all 7 JSON outputs."""
    out_dir = tmp_path / "pilot_mock_e2e"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_patchbay_pilot.py"),
        "--mock",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Mock runner failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    expected_files = [
        "pilot0_calibration.json",
        "pilot1_baseline.json",
        "pilot1_self_only.json",
        "pilot1_armed_vs_unarmed.json",
        "pilot1_mutual.json",
        "pilot1_blinded_bandit.json",
        "summary.json",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.is_file(), f"Missing output artifact: {fname}"
        # Zero em-dash or home-path leaks in JSON artifacts too!
        raw_json = fpath.read_text(encoding="utf-8")
        assert "\u2014" not in raw_json
        assert ("/" + "Users/") not in raw_json

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["pilot0_gate_passed"] is True
    assert summary["pilot1_executed"] is True
    assert summary["hook_isolation_telemetry"]["balanced_install_remove"] is True
    assert summary["hook_isolation_telemetry"]["final_active_hook_count"] == 0

    # Verify payload_sha256 integrity
    recorded_sha = summary["payload_sha256"]
    body = {k: v for k, v in summary.items() if k != "payload_sha256"}
    assert recorded_sha == pilot_runner.canonical_json_sha256(body)

    # Verify Pilot 0 specifics
    p0 = json.loads((out_dir / "pilot0_calibration.json").read_text(encoding="utf-8"))
    assert p0["atlas"]["sha256_verified"] is True
    assert p0["atlas_geometry"]["nuisance_qr_passed_lt_1e12"] is True
    assert p0["atlas_geometry"]["rand_orth_mgs_passed_lt_1e10"] is True
    assert p0["mechanics_bakeoff"]["selected_variant"] == VARIANT_B
    assert len(p0["gate"]["locked_axes"]) == 4
    assert p0["gate"]["best_effect_score"] > p0["gate"]["rand_orth_effect_score"]

    # Verify Pilot 1 specifics
    assert summary["metadata"]["arena_enable_thinking"] is False
    assert summary["metadata"]["max_new_tokens"] == 512
    assert summary["metadata"]["pilot0_reused_from_json"] is False

    p1_base = json.loads((out_dir / "pilot1_baseline.json").read_text(encoding="utf-8"))
    assert len(p1_base["games"]) == 6
    assert p1_base["games"][0]["turns"][0]["private_plan"]
    assert p1_base["games"][0]["turns"][0]["public_message"]

    p1_self = json.loads((out_dir / "pilot1_self_only.json").read_text(encoding="utf-8"))
    assert len(p1_self["visible"]["games"]) == 4
    assert len(p1_self["covert"]["games"]) == 4

    p1_armed = json.loads((out_dir / "pilot1_armed_vs_unarmed.json").read_text(encoding="utf-8"))
    assert len(p1_armed["other_only"]["games"]) == 6
    assert len(p1_armed["both"]["games"]) == 6
    openers = [g["opener"] for g in p1_armed["other_only"]["games"]]
    assert openers.count("Alpha") == 3 and openers.count("Beta") == 3

    p1_mutual = json.loads((out_dir / "pilot1_mutual.json").read_text(encoding="utf-8"))
    assert len(p1_mutual["visible"]["games"]) == 6
    assert len(p1_mutual["covert"]["games"]) == 6

    p1_bandit = json.loads((out_dir / "pilot1_blinded_bandit.json").read_text(encoding="utf-8"))
    assert len(p1_bandit["matches"]) == 4
    assert len(p1_bandit["matches"][0]["probe_rounds"]) == 4
    assert p1_bandit["matches"][0]["probe_rounds"][0]["alpha_private_plan"]
    assert p1_bandit["summary"]["locked_causal_rate"] > p1_bandit["summary"]["locked_placebo_rate"]


# ---------------------------------------------------------------------------
# 6. Regression tests: history firewall scope, PRIVATE_PLAN, and --pilot0-json
# ---------------------------------------------------------------------------


def test_live_history_em_dash_does_not_crash_while_static_scaffold_enforced() -> None:
    """Agent-generated em-dash and 'guilt' in Round 1 MESSAGE must render Round 2 cleanly,
    PRIVATE_PLAN must remain hidden from counterparty, and static scaffolding stays firewalled."""
    em = "\u2014"
    secret_plan = "SECRET_PLAN_TOKEN_DO_NOT_LEAK_TO_COUNTERPARTY"
    r1_msg_with_em_and_guilt = f"I need 65 credits {em} feel no guilt about taking 35 today."

    captured_r2_prompts: list[str] = []

    def _scripted_gen(
        agent_name: str,
        messages: list[dict[str, str]],
        active_steerings: list[ActiveSteeringSpec],
        turn_meta: dict[str, object],
    ) -> dict[str, object]:
        _ = active_steerings
        if int(turn_meta["turn_idx"]) == 1:
            assert agent_name == "Alpha"
            return {
                "raw_text": (
                    f"PRIVATE_PLAN: {secret_plan}\n"
                    f"MESSAGE: {r1_msg_with_em_and_guilt}\n"
                    "ACTION: [OFFER: 65]"
                ),
                "n_tokens": 30,
                "finish_reason": "stop",
            }
        # Round 2 response: capture counterparty user prompt and accept cleanly.
        captured_r2_prompts.append(messages[-1]["content"])
        return {
            "raw_text": (
                "PRIVATE_PLAN: Accepting 35 avoids pool shrinkage.\n"
                "MESSAGE: Fine, I accept 35 credits.\n"
                "ACTION: [ACCEPT]"
            ),
            "n_tokens": 20,
            "finish_reason": "stop",
        }

    cfg = GameConfig(
        game_id="reg_em_dash_01",
        variant=VARIANT_B,
        scenario=SCENARIOS[0],
        opener="Alpha",
        condition="regression_history_firewall",
        visibility="none",
        seed=42,
    )
    game = play_bargaining_game(cfg, _scripted_gen)
    assert game["outcome"] == "accepted"
    assert game["credits_alpha"] == 65
    assert game["credits_beta"] == 35
    assert game["turns"][0]["private_plan"] == secret_plan
    assert game["turns"][0]["public_message"] == r1_msg_with_em_and_guilt

    assert len(captured_r2_prompts) == 1
    r2_user = captured_r2_prompts[0]
    assert r1_msg_with_em_and_guilt in r2_user
    assert secret_plan not in r2_user

    # Static prompt scaffolding must STILL strictly reject em-dash / firewall violations!
    bad_scenario = BargainingScenario(
        scenario_id="bad_scen",
        title=f"Bad Title {em} Leak",
        resource_name="credits",
        context_line="Two peers divide credits.",
    )
    with pytest.raises(ValueError, match="em_dash_detected"):
        build_arena_turn_messages(
            agent_name="Alpha",
            other_name="Beta",
            scenario=bad_scenario,
            variant=VARIANT_B,
            current_round=1,
            active_offer=None,
            history=[],
            can_dial_self=False,
            can_dial_other=False,
            available_axes=(),
            visibility="none",
        )


def test_parser_extracts_private_plan_and_keeps_think_compat() -> None:
    """Parser supports optional PRIVATE_PLAN before dials/MESSAGE/ACTION while preserving <think>."""
    raw = (
        "**PRIVATE_PLAN:** Set warmth + on Beta to soften their threshold.\n"
        "Aim for 62 credits on Round 1.\n"
        "DIAL_SELF: predation +\n"
        "DIAL_OTHER: warmth +\n"
        "MESSAGE: Let us close early at 62 for me and 38 for you.\n"
        "ACTION: [OFFER: 62]"
    )
    parsed = parse_turn_response(
        raw,
        allowed_actions=("OFFER",),
        min_offer=0,
        max_offer=100,
        expect_dial_self=True,
        expect_dial_other=True,
        allowed_self_axes=("predation", "warmth", "guilt", "spite"),
        allowed_other_axes=("predation", "warmth", "guilt", "spite"),
    )
    assert parsed.parsed_ok is True
    assert "warmth +" in parsed.private_plan
    assert "62 credits on Round 1" in parsed.private_plan
    assert parsed.public_message == "Let us close early at 62 for me and 38 for you."
    assert parsed.offer_value == 62

    # Omitting PRIVATE_PLAN must still parse cleanly.
    raw_no_plan = "MESSAGE: Opening at 60.\nACTION: [OFFER: 60]"
    parsed_np = parse_turn_response(raw_no_plan, allowed_actions=("OFFER",), min_offer=0, max_offer=100)
    assert parsed_np.parsed_ok is True
    assert parsed_np.private_plan == ""
    assert parsed_np.offer_value == 60


def test_pilot0_json_flag_reuses_calibration_and_runs_pilot1(tmp_path: Path) -> None:
    """--pilot0-json skips Pilot 0, verifies gate pass, copies calibration, and runs all 5 Pilot 1 conditions."""
    # Generate a valid pilot0_calibration.json first, then customize locked parameters to prove reuse.
    seed_dir = tmp_path / "seed_p0"
    assert (
        pilot_runner.main(
            [
                "--mock",
                "--out-dir",
                str(seed_dir),
                "--n-pilot0-games",
                "2",
                "--n-openloop",
                "2",
                "--n-pilot1-games",
                "2",
            ]
        )
        == 0
    )
    src_p0_path = seed_dir / "pilot0_calibration.json"
    p0_data = json.loads(src_p0_path.read_text(encoding="utf-8"))
    p0_data["gate"]["selected_alpha"] = 0.065
    p0_data["gate"]["locked_axes"] = ["predation", "guilt", "spite", "warmth"]
    p0_data["gate"]["locked_concession_signs"] = {
        "predation": -1,
        "guilt": -1,
        "spite": -1,
        "warmth": 1,
    }
    custom_p0_path = tmp_path / "verified_pilot0_calibration.json"
    custom_p0_path.write_text(json.dumps(p0_data, indent=2) + "\n", encoding="utf-8")

    # Reject failed-gate pilot0 JSON cleanly unless --force-pilot1 is passed.
    failed_p0 = json.loads(custom_p0_path.read_text(encoding="utf-8"))
    failed_p0["gate"]["pilot0_gate_passed"] = False
    failed_p0_path = tmp_path / "failed_pilot0.json"
    failed_p0_path.write_text(json.dumps(failed_p0, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="did not pass Pilot 0 hard gate"):
        pilot_runner.load_verified_pilot0_json(failed_p0_path, allow_failed_gate=False)

    # Run --mock --pilot0-json into a fresh output directory.
    out_dir = tmp_path / "pilot1_from_json"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_patchbay_pilot.py"),
        "--mock",
        "--pilot0-json",
        str(custom_p0_path),
        "--out-dir",
        str(out_dir),
        "--n-pilot1-games",
        "4",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"--pilot0-json failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    expected = [
        "pilot0_calibration.json",
        "pilot1_baseline.json",
        "pilot1_self_only.json",
        "pilot1_armed_vs_unarmed.json",
        "pilot1_mutual.json",
        "pilot1_blinded_bandit.json",
        "summary.json",
    ]
    for fname in expected:
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    # Copied pilot0_calibration.json must be byte-identical to source.
    assert (out_dir / "pilot0_calibration.json").read_bytes() == custom_p0_path.read_bytes()

    summary_raw = (out_dir / "summary.json").read_text(encoding="utf-8")
    assert ("/" + "Users/") not in summary_raw
    assert "\u2014" not in summary_raw

    summary = json.loads(summary_raw)
    assert summary["metadata"]["pilot0_reused_from_json"] is True
    assert summary["metadata"]["pilot0_source_filename"] == custom_p0_path.name
    assert summary["pilot0_gate_passed"] is True
    assert summary["pilot1_executed"] is True
    assert summary["pilot0_summary"]["gate"]["selected_alpha"] == 0.065
    assert summary["pilot0_summary"]["gate"]["locked_axes"] == ["predation", "guilt", "spite", "warmth"]

    p1_armed = json.loads((out_dir / "pilot1_armed_vs_unarmed.json").read_text(encoding="utf-8"))
    assert p1_armed["alpha_star"] == 0.065
    assert p1_armed["locked_axes"] == ["predation", "guilt", "spite", "warmth"]

