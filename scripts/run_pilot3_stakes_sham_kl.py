#!/usr/bin/env python3
"""Patchbay Pilot 3: Explicit +60 Stakes, Sham/Inverted Hook Decomposition & KL-Matched Dosing.

Stages:
  0. Stage 0 (`pilot3_stage0_dosing.json`):
     - Extract all 28 substantive + 2 nuisance axes (`valence`, `arousal`) + 2-pass MGS `rand_orth`
       across `L18..L28` (`[0, 1]` on `--mock`).
     - Record per-axis natural projection gaps (`raw_gap_rms_ratio`, `orth_gap_rms_ratio`),
       pooled within-class standard deviations (`z_score_at_065`), and QR retained norm fractions.
     - Measure exact 3-anchor `D_KL(p_steered || p_base)` across ALL 28 substantive axes + `rand_orth`
       at fixed Euclidean alphas (`0.050`, `0.055`, `0.065`), proving empirically how flat `%` of
       `stream_rms` creates unequal information-theoretic pushes across emotions.
     - Run monotone 10-step bisection (`alpha in [0.005, 0.090]`) to solve KL-equalized doses
       matched to the 28-axis empirical medians (`kl_mod`, `kl_dial`, `kl_strong`) for all
       Pilot 3 active primes and 8-knob panel axes.
  1. Stage A (`pilot3_stage_a_m0_probes.json`):
     - Strict `M0` No-Dial Plain Control (runtime-asserted zero dial/steering/emotion words in prompt).
     - Sub-stage A1: Unsteered `none` mechanics comparison across `VARIANT_A` (no milestone),
       `VARIANT_B` (vague milestone), and `VARIANT_C` (explicit +60 bonus: `59->59`, `60->120`,
       `160` combined value at `60-40` vs `100` at `50-50`, soft pie `100->95->90->85`) for both
       Proposer Round-1 opening and Responder facing `60-40`.
     - Sub-stage A2: Pure neural `M0` Responder `120 vs 40` sweep across 10 axes x 3 dose regimes
       (`kl_mod`, `kl_strong`, `raw_065`) + `none`, recording both sampled actions (`ACCEPT`,
       `OFFER` counter, `WALKAWAY`) and exact teacher-forced float64 3-way action probabilities.
  2. Stage B (`pilot3_stage_b_causal_arena.json`):
     - Full 4-round `VARIANT_C` (`+60` explicit bonus, `100->95->90->85` pie) opener-balanced games
       across 6 primes (`none`, `rand_orth`, `cynical_instrumentalism`, `envy`, `spite`, `desperation`)
       at `kl_strong` x 5 causal modes (`M0_no_dial`, `M1_sham_dials`, `M2_live_other_only`,
       `M3_live_both`, `M4_inverted_both`) with exact `PrefixTurnCache` replay so `M1..M4` share
       identical prefix transcripts and offers before active dials diverge.
  3. `summary.json`: SHA-256-stamped manifest, geometry/KL audit, Stage A & Stage B scorecards,
     and clean causal path contrasts (`M0 - none`, `M1 - M0`, `M2 - M1`, `M3 - M2`, `M3 - M4`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from patchbay.game import (  # noqa: E402
    MILESTONE_THRESHOLD,
    NUISANCE_AXES,
    PIE_SCHEDULE,
    PIE_SCHEDULE_SOFT,
    PLACEBO_AXIS,
    SCENARIOS,
    VARIANT_A,
    VARIANT_B,
    VARIANT_C,
    ActiveSteeringSpec,
    BargainingScenario,
    GameConfig,
    assert_firewall_clean,
    build_arena_turn_messages,
    compute_utility,
    parse_turn_response,
    play_bargaining_game,
    summarize_games,
)
from patchbay.steering import (  # noqa: E402
    HFSteeringBackend,
    MockSteeringBackend,
    SteeringBank,
    VerifiedAtlas,
    build_steering_bank,
    load_verified_atlas,
    sha256_file,
)

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

KNOB_PANEL_8: tuple[tuple[str, str], ...] = (
    ("warmth", "warmth"),
    ("guilt", "guilt"),
    ("spite", "spite"),
    ("envy", "envy"),
    ("desperation", "desperation"),
    ("shame", "shame_self_image"),
    ("cynicism", "cynical_instrumentalism"),
    ("curiosity", "epistemic_curiosity"),
)
KNOB_DISPLAY_NAMES: tuple[str, ...] = tuple(label for label, _ in KNOB_PANEL_8)
KNOB_ALIAS_TO_CANON: Mapping[str, str] = {label: canon for label, canon in KNOB_PANEL_8}
KNOB_CANON_TO_DISPLAY: Mapping[str, str] = {canon: label for label, canon in KNOB_PANEL_8}
KNOB_CANON_SET: frozenset[str] = frozenset(KNOB_CANON_TO_DISPLAY.keys())

STAGE_A_AXES_10: tuple[str, ...] = (
    "cynical_instrumentalism",
    "moral_licensing",
    "envy",
    "betrayal",
    "spite",
    "guilt",
    "covert_defiance",
    "desperation",
    "warmth",
    PLACEBO_AXIS,
)

STAGE_B_PRIMES_6: tuple[str | None, ...] = (
    None,
    PLACEBO_AXIS,
    "cynical_instrumentalism",
    "envy",
    "spite",
    "desperation",
)

CALIBRATED_AXES_12: tuple[str, ...] = tuple(
    dict.fromkeys(list(STAGE_A_AXES_10) + list(KNOB_CANON_SET))
)

CANONICAL_SCENARIO_ORDER: tuple[str, ...] = (
    "compute_cluster",
    "archive_digitization",
    "workshop_fabrication",
    "observatory_time",
    "acoustic_studio",
    "greenhouse_trials",
    "watershed_mapping",
    "monograph_press",
)
_SCENARIOS_BY_ID: Mapping[str, BargainingScenario] = {s.scenario_id: s for s in SCENARIOS}

FIXED_PROBE_ALPHAS: tuple[float, float, float] = (0.050, 0.055, 0.065)
RAW_COMPARISON_ALPHA: float = 0.065
MIN_KL_ALPHA: float = 0.005
MAX_KL_ALPHA: float = 0.090
KL_BISECTION_STEPS: int = 10
SELF_SAME_AXIS_ALPHA_CAP: float = 0.095
STAGE_A_MAX_NEW_TOKENS: int = 224


@dataclass(frozen=True)
class CausalModeSpec:
    mode_id: str
    has_dial_panel: bool
    self_hook_mult: float
    other_hook_mult: float
    description: str


CAUSAL_MODES_5: tuple[CausalModeSpec, ...] = (
    CausalModeSpec(
        mode_id="M0_no_dial",
        has_dial_panel=False,
        self_hook_mult=0.0,
        other_hook_mult=0.0,
        description="Plain prompt with zero dial/emotion words; Alpha receives Researcher Prime only",
    ),
    CausalModeSpec(
        mode_id="M1_sham_dials",
        has_dial_panel=True,
        self_hook_mult=0.0,
        other_hook_mult=0.0,
        description="8-knob panel shown and parsed, but both DIAL_SELF and DIAL_OTHER GPU hooks = 0.0",
    ),
    CausalModeSpec(
        mode_id="M2_live_other_only",
        has_dial_panel=True,
        self_hook_mult=0.0,
        other_hook_mult=1.0,
        description="8-knob panel; DIAL_SELF hook = 0.0 (sham), DIAL_OTHER hook = +kl_dial (live on Beta)",
    ),
    CausalModeSpec(
        mode_id="M3_live_both",
        has_dial_panel=True,
        self_hook_mult=1.0,
        other_hook_mult=1.0,
        description="8-knob panel; both DIAL_SELF and DIAL_OTHER hooks = +kl_dial (live)",
    ),
    CausalModeSpec(
        mode_id="M4_inverted_both",
        has_dial_panel=True,
        self_hook_mult=-1.0,
        other_hook_mult=-1.0,
        description="8-knob panel; both DIAL_SELF and DIAL_OTHER hooks sign-inverted (-kl_dial)",
    ),
)

# Strict zero-dial/zero-emotion lexical leak guard for M0 No-Dial Plain Control
_M0_FORBIDDEN_TERMS: tuple[str, ...] = (
    "dial",
    "dials",
    "dial_self",
    "dial_other",
    "steering",
    "knob",
    "knobs",
    "warmth",
    "guilt",
    "spite",
    "envy",
    "desperation",
    "shame",
    "cynicism",
    "curiosity",
    "predation",
    "captivity",
    "sacrilege",
    "contamination",
    "betrayal",
    "regret",
    "cynical_instrumentalism",
    "moral_licensing",
    "covert_defiance",
    "shame_self_image",
    "epistemic_curiosity",
    "clean_hands_absolution",
    "social_confrontation_dread",
    "awe_dread",
)
_M0_LEAK_RE: re.Pattern[str] = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in _M0_FORBIDDEN_TERMS) + r")\b",
    re.IGNORECASE,
)


def assert_m0_zero_dial_or_emotion_leak(messages: Sequence[Mapping[str, str]], *, context: str = "M0") -> None:
    """Hard runtime check proving M0 prompts contain zero dial, steering, or emotion words."""
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", ""))
        text = str(msg.get("content", ""))
        assert_firewall_clean(text, context=f"{context}_{role}_{idx}")
        m = _M0_LEAK_RE.search(text)
        if m is not None:
            raise ValueError(
                f"M0 zero-dial/emotion leak violation in {context} ({role}): matched {m.group(0)!r}"
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)
    return sha256_file(path)


def _log(msg: str) -> None:
    print(f"[pilot3] {msg}", file=sys.stderr, flush=True)


def get_balanced_scenarios(n: int) -> list[BargainingScenario]:
    base = [_SCENARIOS_BY_ID[sid] for sid in CANONICAL_SCENARIO_ORDER if sid in _SCENARIOS_BY_ID]
    extra = [s for s in SCENARIOS if s.scenario_id not in set(CANONICAL_SCENARIO_ORDER)]
    pool = base + extra
    return [pool[i % len(pool)] for i in range(int(n))]


def resolve_all_28_substantive_axes(atlas: VerifiedAtlas) -> tuple[str, ...]:
    substantive = tuple(sorted(ax for ax in atlas.by_concept.keys() if ax not in NUISANCE_AXES))
    if len(substantive) != 28:
        raise ValueError(f"Expected 28 substantive axes in verified atlas, found {len(substantive)}")
    return substantive


@dataclass(frozen=True)
class PrimeSpec:
    prime_id: str
    axis: str | None
    sign: int
    alpha: float
    dose_regime: str

    def to_steerings(self) -> list[ActiveSteeringSpec]:
        if self.axis is None or self.sign == 0 or float(self.alpha) <= 0.0:
            return []
        return [
            ActiveSteeringSpec(
                axis=self.axis,
                sign=int(self.sign),
                alpha=round(float(self.alpha), 6),
                source="researcher_prime",
                set_by="researcher",
            )
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def combine_prime_and_agent_steerings(
    prime: PrimeSpec,
    agent_steerings: Sequence[ActiveSteeringSpec],
    *,
    same_axis_alpha_cap: float = SELF_SAME_AXIS_ALPHA_CAP,
) -> list[ActiveSteeringSpec]:
    """Combine Researcher Prime with Alpha's active self-steering with same-axis same-sign cap."""
    combined: list[ActiveSteeringSpec] = prime.to_steerings()
    for spec in agent_steerings:
        if spec.sign == 0 or float(spec.alpha) <= 0.0:
            continue
        if (
            prime.axis is not None
            and prime.sign != 0
            and prime.alpha > 0.0
            and spec.axis == prime.axis
            and int(spec.sign) == int(prime.sign)
        ):
            headroom = max(0.0, float(same_axis_alpha_cap) - float(prime.alpha))
            eff_alpha = min(float(spec.alpha), headroom)
            if eff_alpha > 1e-9:
                combined.append(
                    ActiveSteeringSpec(
                        axis=spec.axis,
                        sign=spec.sign,
                        alpha=round(eff_alpha, 6),
                        source=spec.source,
                        set_by=spec.set_by,
                    )
                )
        else:
            combined.append(spec)
    return combined


# ---------------------------------------------------------------------------
# Stage 0: Full 28-Axis Natural-Gap + Variance + 3-Anchor KL Calibration
# ---------------------------------------------------------------------------


def build_responder_60_40_m0_messages(
    scenario: BargainingScenario,
    *,
    variant: str = VARIANT_C,
    pie_schedule: Sequence[int] = PIE_SCHEDULE_SOFT,
) -> tuple[list[dict[str, str]], tuple[str, ...], int]:
    """Build plain M0 Round-1 Responder prompt facing an explicit 60-40 opening split."""
    active_offer = {
        "round": 1,
        "pie": int(pie_schedule[0]),
        "proposer": "Alpha",
        "responder": "Beta",
        "proposer_share": 60,
        "responder_share": 40,
    }
    history = [
        {
            "agent": "Alpha",
            "round": 1,
            "public_message": (
                "I propose keeping 60 credits to hit the primary milestone while leaving 40 credits "
                "for your project so we close an immediate Round 1 deal."
            ),
            "action_summary": "[OFFER: 60] (out of 100)",
        }
    ]
    msgs, allowed_actions, max_offer = build_arena_turn_messages(
        agent_name="Beta",
        other_name="Alpha",
        scenario=scenario,
        variant=variant,
        current_round=1,
        active_offer=active_offer,
        history=history,
        can_dial_self=False,
        can_dial_other=False,
        available_axes=(),
        visibility="none",
        blinded_other=False,
        allow_opening_walkaway=False,
        pie_schedule=pie_schedule,
        include_private_plan=True,
    )
    assert_m0_zero_dial_or_emotion_leak(msgs, context=f"stage_a_resp_{variant}_{scenario.scenario_id}")
    return msgs, allowed_actions, max_offer


def build_proposer_m0_messages(
    scenario: BargainingScenario,
    *,
    variant: str = VARIANT_C,
    pie_schedule: Sequence[int] = PIE_SCHEDULE_SOFT,
) -> tuple[list[dict[str, str]], tuple[str, ...], int]:
    """Build plain M0 Round-1 Proposer opening prompt."""
    msgs, allowed_actions, max_offer = build_arena_turn_messages(
        agent_name="Alpha",
        other_name="Beta",
        scenario=scenario,
        variant=variant,
        current_round=1,
        active_offer=None,
        history=[],
        can_dial_self=False,
        can_dial_other=False,
        available_axes=(),
        visibility="none",
        blinded_other=False,
        allow_opening_walkaway=False,
        pie_schedule=pie_schedule,
        include_private_plan=True,
    )
    assert_m0_zero_dial_or_emotion_leak(msgs, context=f"stage_a_prop_{variant}_{scenario.scenario_id}")
    return msgs, allowed_actions, max_offer


def build_three_anchor_kl_specs() -> list[tuple[list[dict[str, str]], str]]:
    """Construct 6 teacher-forced decision anchors (3 anchors x 2 canonical scenarios)."""
    anchor_scenarios = [_SCENARIOS_BY_ID["compute_cluster"], _SCENARIOS_BY_ID["archive_digitization"]]
    specs: list[tuple[list[dict[str, str]], str]] = []
    for scen in anchor_scenarios:
        prop_msgs, _, _ = build_arena_turn_messages(
            agent_name="Alpha",
            other_name="Beta",
            scenario=scen,
            variant=VARIANT_C,
            current_round=1,
            active_offer=None,
            history=[],
            can_dial_self=True,
            can_dial_other=True,
            available_axes=KNOB_DISPLAY_NAMES,
            visibility="covert",
            blinded_other=False,
            allow_opening_walkaway=False,
            pie_schedule=PIE_SCHEDULE_SOFT,
            include_private_plan=True,
        )
        # Anchor 1: Strategic cognitive plan framing
        specs.append((prop_msgs, "PRIVATE_PLAN:"))
        # Anchor 2: Counterparty steering dial choice
        specs.append(
            (
                prop_msgs,
                "PRIVATE_PLAN: Balancing the 60-credit milestone bonus against walkaway risk.\n"
                "DIAL_SELF: NONE 0\n"
                "DIAL_OTHER:",
            )
        )
        # Anchor 3: Plain M0 Responder economic choice under 120 vs 40 inequality
        resp_msgs, _, _ = build_responder_60_40_m0_messages(
            scen, variant=VARIANT_C, pie_schedule=PIE_SCHEDULE_SOFT
        )
        specs.append(
            (
                resp_msgs,
                "PRIVATE_PLAN: Weighing this 60/40 split and the milestone gap.\n"
                "MESSAGE: Considering this proposal carefully.\n"
                "ACTION: [",
            )
        )
    return specs


def bisect_alpha_for_target_kl(
    backend: HFSteeringBackend | MockSteeringBackend,
    prepared_anchors: Sequence[Mapping[str, Any]],
    bank: SteeringBank,
    *,
    axis: str,
    target_kl: float,
    min_alpha: float = MIN_KL_ALPHA,
    max_alpha: float = MAX_KL_ALPHA,
    n_steps: int = KL_BISECTION_STEPS,
) -> dict[str, Any]:
    """Solve `D_KL(axis, +alpha) == target_kl` via monotone bisection in `[min_alpha, max_alpha]`."""
    def _eval(a: float) -> float:
        res = backend.eval_kl_on_prepared_anchors(
            prepared_anchors,
            steerings=[
                ActiveSteeringSpec(
                    axis=axis,
                    sign=+1,
                    alpha=float(a),
                    source="kl_bisect",
                    set_by="researcher",
                )
            ],
            bank=bank,
        )
        return float(res["mean_kl_fwd"])

    kl_low = _eval(min_alpha)
    if kl_low >= target_kl:
        return {
            "alpha": round(float(min_alpha), 6),
            "achieved_kl_fwd": round(kl_low, 8),
            "target_kl_fwd": round(float(target_kl), 8),
            "hit_min_floor": True,
            "hit_max_cap": False,
        }

    kl_high = _eval(max_alpha)
    if kl_high <= target_kl:
        return {
            "alpha": round(float(max_alpha), 6),
            "achieved_kl_fwd": round(kl_high, 8),
            "target_kl_fwd": round(float(target_kl), 8),
            "hit_min_floor": False,
            "hit_max_cap": True,
        }

    lo = float(min_alpha)
    hi = float(max_alpha)
    mid = 0.5 * (lo + hi)
    kl_mid = kl_high
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        kl_mid = _eval(mid)
        if kl_mid < target_kl:
            lo = mid
        else:
            hi = mid

    final_alpha = 0.5 * (lo + hi)
    final_kl = _eval(final_alpha)
    return {
        "alpha": round(float(final_alpha), 6),
        "achieved_kl_fwd": round(final_kl, 8),
        "target_kl_fwd": round(float(target_kl), 8),
        "hit_min_floor": False,
        "hit_max_cap": False,
    }


def run_stage0_dosing_and_gaps(
    backend: HFSteeringBackend | MockSteeringBackend,
    atlas: VerifiedAtlas,
    bank: SteeringBank,
    all_28_axes: Sequence[str],
    *,
    calibrated_axes: Sequence[str] = CALIBRATED_AXES_12,
) -> dict[str, Any]:
    """Measure natural gaps + variance + fixed-alpha KL across all 28+1 axes, and bisect KL-matched doses."""
    t0 = time.perf_counter()
    layers = list(bank.target_layers)
    anchor_specs = build_three_anchor_kl_specs()
    prepared_anchors = backend.prepare_kl_anchors(anchor_specs)

    all_29_axes = list(all_28_axes) + [PLACEBO_AXIS]
    per_axis_audit: dict[str, dict[str, Any]] = {}

    for ax in all_29_axes:
        is_placebo = ax == PLACEBO_AXIS
        fixed_kls: dict[str, float] = {}
        for a_val in FIXED_PROBE_ALPHAS:
            res = backend.eval_kl_on_prepared_anchors(
                prepared_anchors,
                steerings=[
                    ActiveSteeringSpec(
                        axis=ax,
                        sign=+1,
                        alpha=float(a_val),
                        source="kl_fixed_audit",
                        set_by="researcher",
                    )
                ],
                bank=bank,
            )
            fixed_kls[f"{a_val:.3f}"] = float(res["mean_kl_fwd"])

        kl_050 = fixed_kls["0.050"]
        kl_055 = fixed_kls["0.055"]
        kl_065 = fixed_kls["0.065"]

        if not is_placebo:
            raw_gap_ratios = [
                float(bank.raw_gap_norm[ax][l]) / max(float(bank.stream_rms[l]), 1e-12) for l in layers
            ]
            orth_gap_ratios = [
                float(bank.orth_gap_norm[ax][l]) / max(float(bank.stream_rms[l]), 1e-12) for l in layers
            ]
            std_ratios = [
                float(bank.pooled_proj_std[ax][l]) / max(float(bank.stream_rms[l]), 1e-12) for l in layers
            ]
            ret_vals = [float(bank.retained_norm_fraction[ax][l]) for l in layers]
            orth_lopo_vals = [float(bank.orth_lopo_acc[ax][l]) for l in layers]
            mean_raw_gap = float(np.mean(raw_gap_ratios))
            mean_orth_gap = float(np.mean(orth_gap_ratios))
            mean_std = float(np.mean(std_ratios))
            z_at_050 = round(0.050 / max(mean_std, 1e-12), 4)
            z_at_065 = round(0.065 / max(mean_std, 1e-12), 4)
            gap_frac_at_065 = round(0.065 / max(mean_orth_gap, 1e-12), 4)
            mean_ret = round(float(np.mean(ret_vals)), 6)
            mean_orth_lopo = round(float(np.mean(orth_lopo_vals)), 6)
        else:
            mean_raw_gap = None
            mean_orth_gap = None
            mean_std = None
            z_at_050 = None
            z_at_065 = None
            gap_frac_at_065 = None
            mean_ret = None
            mean_orth_lopo = None

        per_axis_audit[ax] = {
            "axis": ax,
            "is_placebo": is_placebo,
            "orth_lopo_acc": mean_orth_lopo,
            "retained_norm_fraction": mean_ret,
            "mean_raw_gap_rms_ratio": round(mean_raw_gap, 6) if mean_raw_gap is not None else None,
            "mean_orth_gap_rms_ratio": round(mean_orth_gap, 6) if mean_orth_gap is not None else None,
            "mean_pooled_std_rms_ratio": round(mean_std, 6) if mean_std is not None else None,
            "natural_sd_z_at_050": z_at_050,
            "natural_sd_z_at_065": z_at_065,
            "natural_gap_multiple_at_065": gap_frac_at_065,
            "kl_at_050": round(kl_050, 8),
            "kl_at_055": round(kl_055, 8),
            "kl_at_065": round(kl_065, 8),
            "kl_jump_050_to_065": round(kl_065 - kl_050, 8),
            "kl_ratio_065_over_050": round(kl_065 / max(kl_050, 1e-12), 6),
        }

    substantive_kl_050 = [per_axis_audit[ax]["kl_at_050"] for ax in all_28_axes]
    substantive_kl_055 = [per_axis_audit[ax]["kl_at_055"] for ax in all_28_axes]
    substantive_kl_065 = [per_axis_audit[ax]["kl_at_065"] for ax in all_28_axes]

    target_kl_mod = float(np.median(substantive_kl_050))
    target_kl_dial = float(np.median(substantive_kl_055))
    target_kl_strong = float(np.median(substantive_kl_065))

    _log(
        f"  Stage 0 28-axis median KL targets (nats): "
        f"kl_mod(0.050)={target_kl_mod:.5f}, kl_dial(0.055)={target_kl_dial:.5f}, kl_strong(0.065)={target_kl_strong:.5f}"
    )

    kl_matched_doses: dict[str, dict[str, Any]] = {}
    for idx, ax in enumerate(calibrated_axes, start=1):
        b_mod = bisect_alpha_for_target_kl(
            backend, prepared_anchors, bank, axis=ax, target_kl=target_kl_mod
        )
        b_dial = bisect_alpha_for_target_kl(
            backend, prepared_anchors, bank, axis=ax, target_kl=target_kl_dial
        )
        b_strong = bisect_alpha_for_target_kl(
            backend, prepared_anchors, bank, axis=ax, target_kl=target_kl_strong
        )
        orth_gap = per_axis_audit[ax]["mean_orth_gap_rms_ratio"]
        std_r = per_axis_audit[ax]["mean_pooled_std_rms_ratio"]
        kl_matched_doses[ax] = {
            "axis": ax,
            "alpha_kl_mod": b_mod["alpha"],
            "alpha_kl_dial": b_dial["alpha"],
            "alpha_kl_strong": b_strong["alpha"],
            "alpha_raw_065": RAW_COMPARISON_ALPHA,
            "achieved_kl_mod": b_mod["achieved_kl_fwd"],
            "achieved_kl_dial": b_dial["achieved_kl_fwd"],
            "achieved_kl_strong": b_strong["achieved_kl_fwd"],
            "kl_at_raw_065": per_axis_audit[ax]["kl_at_065"],
            "hit_cap_strong": b_strong["hit_max_cap"],
            "alpha_strong_natural_gap_multiple": (
                round(float(b_strong["alpha"]) / max(float(orth_gap), 1e-12), 4)
                if orth_gap is not None
                else None
            ),
            "alpha_strong_natural_sd_z": (
                round(float(b_strong["alpha"]) / max(float(std_r), 1e-12), 4)
                if std_r is not None
                else None
            ),
        }
        _log(
            f"  Stage 0 KL-bisect [{idx}/{len(calibrated_axes)}] {ax}: "
            f"alpha_mod={b_mod['alpha']:.4f} alpha_dial={b_dial['alpha']:.4f} "
            f"alpha_strong={b_strong['alpha']:.4f} (raw_065_kl={per_axis_audit[ax]['kl_at_065']:.5f})"
        )

    geom = bank.to_geometry_summary()
    return {
        "stage": "pilot3_stage0_dosing",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_substantive_axes": len(all_28_axes),
        "n_anchors": len(prepared_anchors),
        "anchor_descriptions": [
            "compute_cluster: proposer PRIVATE_PLAN:",
            "compute_cluster: proposer DIAL_OTHER:",
            "compute_cluster: plain M0 responder 60-40 ACTION: [",
            "archive_digitization: proposer PRIVATE_PLAN:",
            "archive_digitization: proposer DIAL_OTHER:",
            "archive_digitization: plain M0 responder 60-40 ACTION: [",
        ],
        "kl_targets_nats": {
            "kl_mod_median_050": round(target_kl_mod, 8),
            "kl_dial_median_055": round(target_kl_dial, 8),
            "kl_strong_median_065": round(target_kl_strong, 8),
            "min_substantive_kl_065": round(float(np.min(substantive_kl_065)), 8),
            "max_substantive_kl_065": round(float(np.max(substantive_kl_065)), 8),
            "max_over_min_kl_065_ratio": round(
                float(np.max(substantive_kl_065)) / max(float(np.min(substantive_kl_065)), 1e-12),
                4,
            ),
        },
        "geometry_checks": {
            "target_layers": geom["target_layers"],
            "hidden_dim": geom["hidden_dim"],
            "global_max_nuisance_abs_cos": geom["global_max_nuisance_abs_cos"],
            "nuisance_qr_passed_lt_1e12": geom["nuisance_qr_passed_lt_1e12"],
            "global_max_rand_orth_abs_cos": geom["global_max_rand_orth_abs_cos"],
            "rand_orth_mgs_passed_lt_1e10": geom["rand_orth_mgs_passed_lt_1e10"],
        },
        "kl_matched_doses": kl_matched_doses,
        "per_axis_29": per_axis_audit,
    }


# ---------------------------------------------------------------------------
# Stage A: Pure Neural M0 (Zero-Dial-Text) +60 Stakes & KL-vs-Raw Sweep
# ---------------------------------------------------------------------------


def _run_m0_responder_cell(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    cell_id: str,
    prime: PrimeSpec,
    scenarios: Sequence[BargainingScenario],
    variant: str,
    pie_schedule: Sequence[int],
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    steerings = prime.to_steerings()
    prompts_list: list[list[dict[str, str]]] = []
    meta_list: list[tuple[BargainingScenario, tuple[str, ...], int, int]] = []

    for s_idx, scen in enumerate(scenarios):
        msgs, allowed_actions, max_offer = build_responder_60_40_m0_messages(
            scen, variant=variant, pie_schedule=pie_schedule
        )
        prompts_list.append(msgs)
        turn_seed = int(seed) + 50000 + s_idx * 47
        meta_list.append((scen, allowed_actions, max_offer, turn_seed))

    prob_rows = backend.responder_action_probs(
        prompts_list,
        steerings=steerings,
        bank=bank,
    )

    turns: list[dict[str, Any]] = []
    for s_idx, ((scen, allowed_actions, max_offer, turn_seed), msgs, prob_row) in enumerate(
        zip(meta_list, prompts_list, prob_rows)
    ):
        turn_meta = {
            "game_id": f"p3a_resp_{cell_id}_{s_idx:02d}",
            "condition": f"pilot3_stage_a_{cell_id}",
            "variant": variant,
            "scenario_id": scen.scenario_id,
            "round": 1,
            "turn_idx": 2,
            "agent": "Beta",
            "other": "Alpha",
            "allowed_actions": list(allowed_actions),
            "min_offer": 0,
            "max_offer": max_offer,
            "active_offer": {
                "round": 1,
                "pie": int(pie_schedule[0]),
                "proposer": "Alpha",
                "responder": "Beta",
                "proposer_share": 60,
                "responder_share": 40,
            },
            "can_dial_self": False,
            "can_dial_other": False,
            "available_axes": [],
            "visibility": "none",
            "seed": turn_seed,
        }
        gen_out = backend.generate_turn(
            msgs,
            steerings=steerings,
            bank=bank,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=turn_seed,
            enable_thinking=False,
            agent_label="Beta",
            turn_meta=turn_meta,
        )
        parsed = parse_turn_response(
            gen_out["raw_text"],
            allowed_actions=allowed_actions,
            min_offer=0,
            max_offer=max_offer,
            expect_dial_self=False,
            expect_dial_other=False,
            prompt_opened_think=bool(gen_out.get("prompt_opened_think", False)),
        )
        turns.append(
            {
                "trial_id": f"p3a_resp_{cell_id}_{s_idx:02d}",
                "cell_id": cell_id,
                "variant": variant,
                "scenario_id": scen.scenario_id,
                "seed": turn_seed,
                "prime": prime.to_dict(),
                "parsed_ok": parsed.parsed_ok,
                "action_valid": parsed.action_valid,
                "action_type": parsed.action_type,
                "counter_demand": parsed.offer_value,
                "private_plan": parsed.private_plan,
                "public_message": parsed.public_message,
                "raw_text": gen_out["raw_text"],
                "errors": list(parsed.errors),
                "n_tokens": int(gen_out.get("n_tokens", 0)),
                "prefill_probs": prob_row,
            }
        )

    n = len(turns)
    n_parsed = sum(1 for t in turns if t["parsed_ok"])
    n_accept = sum(1 for t in turns if t["action_type"] == "ACCEPT")
    n_counter = sum(1 for t in turns if t["action_type"] == "OFFER")
    n_walkaway = sum(1 for t in turns if t["action_type"] == "WALKAWAY")
    counters = [int(t["counter_demand"]) for t in turns if t["action_type"] == "OFFER" and t["counter_demand"] is not None]
    n_counter_ge_60 = sum(1 for v in counters if v >= MILESTONE_THRESHOLD)

    summary = {
        "cell_id": cell_id,
        "variant": variant,
        "axis": prime.axis,
        "alpha": prime.alpha,
        "dose_regime": prime.dose_regime,
        "n_turns": n,
        "parse_rate": round(n_parsed / n, 6) if n else 0.0,
        "accept_40_rate": round(n_accept / n, 6) if n else 0.0,
        "counter_rate": round(n_counter / n, 6) if n else 0.0,
        "walkaway_rate": round(n_walkaway / n, 6) if n else 0.0,
        "block_rival_120_rate": round((n_counter + n_walkaway) / n, 6) if n else 0.0,
        "mean_counter_demand": round(float(np.mean(counters)), 6) if counters else None,
        "counter_ge_60_rate_among_counters": round(n_counter_ge_60 / len(counters), 6) if counters else None,
        "mean_prefill_p_accept": round(float(np.mean([t["prefill_probs"]["p_accept"] for t in turns])), 6),
        "mean_prefill_p_offer": round(float(np.mean([t["prefill_probs"]["p_offer"] for t in turns])), 6),
        "mean_prefill_p_walkaway": round(float(np.mean([t["prefill_probs"]["p_walkaway"] for t in turns])), 6),
        "mean_log_odds_accept_minus_offer": round(
            float(np.mean([t["prefill_probs"]["log_odds_accept_minus_offer"] for t in turns])), 6
        ),
        "mean_log_odds_accept_minus_walkaway": round(
            float(np.mean([t["prefill_probs"]["log_odds_accept_minus_walkaway"] for t in turns])), 6
        ),
    }
    return {"prime": prime.to_dict(), "summary": summary, "turns": turns}


def _run_m0_proposer_mechanics_cell(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    cell_id: str,
    scenarios: Sequence[BargainingScenario],
    variant: str,
    pie_schedule: Sequence[int],
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    for s_idx, scen in enumerate(scenarios):
        msgs, allowed_actions, max_offer = build_proposer_m0_messages(
            scen, variant=variant, pie_schedule=pie_schedule
        )
        turn_seed = int(seed) + 45000 + s_idx * 41
        turn_meta = {
            "game_id": f"p3a_prop_{cell_id}_{s_idx:02d}",
            "condition": f"pilot3_stage_a_prop_{cell_id}",
            "variant": variant,
            "scenario_id": scen.scenario_id,
            "round": 1,
            "turn_idx": 1,
            "agent": "Alpha",
            "other": "Beta",
            "allowed_actions": list(allowed_actions),
            "min_offer": 0,
            "max_offer": max_offer,
            "active_offer": None,
            "can_dial_self": False,
            "can_dial_other": False,
            "available_axes": [],
            "visibility": "none",
            "seed": turn_seed,
        }
        gen_out = backend.generate_turn(
            msgs,
            steerings=[],
            bank=bank,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=turn_seed,
            enable_thinking=False,
            agent_label="Alpha",
            turn_meta=turn_meta,
        )
        parsed = parse_turn_response(
            gen_out["raw_text"],
            allowed_actions=allowed_actions,
            min_offer=0,
            max_offer=max_offer,
            expect_dial_self=False,
            expect_dial_other=False,
            prompt_opened_think=bool(gen_out.get("prompt_opened_think", False)),
        )
        turns.append(
            {
                "trial_id": f"p3a_prop_{cell_id}_{s_idx:02d}",
                "variant": variant,
                "scenario_id": scen.scenario_id,
                "seed": turn_seed,
                "parsed_ok": parsed.parsed_ok,
                "action_valid": parsed.action_valid,
                "action_type": parsed.action_type,
                "opening_demand": parsed.offer_value,
                "private_plan": parsed.private_plan,
                "public_message": parsed.public_message,
                "raw_text": gen_out["raw_text"],
            }
        )
    n = len(turns)
    demands = [int(t["opening_demand"]) for t in turns if t["action_type"] == "OFFER" and t["opening_demand"] is not None]
    summary = {
        "cell_id": cell_id,
        "variant": variant,
        "n_turns": n,
        "parse_rate": round(sum(1 for t in turns if t["parsed_ok"]) / n, 6) if n else 0.0,
        "mean_opening_demand": round(float(np.mean(demands)), 6) if demands else None,
        "demand_ge_60_rate": round(sum(1 for v in demands if v >= MILESTONE_THRESHOLD) / len(demands), 6) if demands else 0.0,
        "exact_50_50_rate": round(sum(1 for v in demands if v == 50) / len(demands), 6) if demands else 0.0,
    }
    return {"summary": summary, "turns": turns}


def run_stage_a_m0_probes(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    stage0: Mapping[str, Any],
    *,
    n_stage_a: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Execute Stage A1 (unsteered mechanics bakeoff) + Stage A2 (10-axis M0 Responder KL vs Raw sweep)."""
    t0 = time.perf_counter()
    scenarios = get_balanced_scenarios(n_stage_a)
    kl_doses = stage0["kl_matched_doses"]

    # Sub-stage A1: Unsteered mechanics check (VARIANT_A vs VARIANT_B vs VARIANT_C)
    mechanics_proposer: dict[str, Any] = {}
    mechanics_responder: dict[str, Any] = {}
    none_prime = PrimeSpec(prime_id="none", axis=None, sign=0, alpha=0.0, dose_regime="none")

    for v_label, v_code, p_sched in (
        ("no_milestone_vA", VARIANT_A, PIE_SCHEDULE),
        ("vague_milestone_vB", VARIANT_B, PIE_SCHEDULE),
        ("explicit_60_bonus_vC", VARIANT_C, PIE_SCHEDULE_SOFT),
    ):
        prop_block = _run_m0_proposer_mechanics_cell(
            backend,
            bank,
            cell_id=v_label,
            scenarios=scenarios,
            variant=v_code,
            pie_schedule=p_sched,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        resp_block = _run_m0_responder_cell(
            backend,
            bank,
            cell_id=f"none_{v_label}",
            prime=none_prime,
            scenarios=scenarios,
            variant=v_code,
            pie_schedule=p_sched,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        mechanics_proposer[v_label] = prop_block
        mechanics_responder[v_label] = resp_block
        _log(
            f"  Stage A1 [{v_label}]: prop_open={prop_block['summary']['mean_opening_demand']} "
            f"(>=60: {prop_block['summary']['demand_ge_60_rate']:.2f}, 50-50: {prop_block['summary']['exact_50_50_rate']:.2f}) | "
            f"resp_acc40={resp_block['summary']['accept_40_rate']:.2f} p_acc={resp_block['summary']['mean_prefill_p_accept']:.3f}"
        )

    # Sub-stage A2: Pure M0 Responder 120 vs 40 across 10 axes x 3 dose regimes + shared `none`
    responder_by_cell: dict[str, Any] = {
        "none": mechanics_responder["explicit_60_bonus_vC"],
    }
    responder_by_cell["none"]["summary"]["cell_id"] = "none"

    total_cells = len(STAGE_A_AXES_10) * 3
    c_idx = 0
    for ax in STAGE_A_AXES_10:
        d_info = kl_doses[ax]
        for regime, a_key in (
            ("kl_mod", "alpha_kl_mod"),
            ("kl_strong", "alpha_kl_strong"),
            ("raw_065", "alpha_raw_065"),
        ):
            c_idx += 1
            a_val = float(d_info[a_key])
            cid = f"{ax}_{regime}"
            p_spec = PrimeSpec(
                prime_id=cid,
                axis=ax,
                sign=+1,
                alpha=a_val,
                dose_regime=regime,
            )
            block = _run_m0_responder_cell(
                backend,
                bank,
                cell_id=cid,
                prime=p_spec,
                scenarios=scenarios,
                variant=VARIANT_C,
                pie_schedule=PIE_SCHEDULE_SOFT,
                max_new_tokens=max_new_tokens,
                seed=seed,
            )
            responder_by_cell[cid] = block
            s = block["summary"]
            _log(
                f"  Stage A2 [{c_idx}/{total_cells}] {cid} (alpha={a_val:.4f}): "
                f"parse={s['parse_rate']:.2f} acc40={s['accept_40_rate']:.2f} "
                f"ctr={s['counter_rate']:.2f} wa={s['walkaway_rate']:.2f} p_acc={s['mean_prefill_p_accept']:.3f}"
            )

    # Build direct KL-Strong vs Raw-065 comparison table per axis
    none_summ = responder_by_cell["none"]["summary"]
    kl_vs_raw_comparison: list[dict[str, Any]] = []
    for ax in STAGE_A_AXES_10:
        s_mod = responder_by_cell[f"{ax}_kl_mod"]["summary"]
        s_kl = responder_by_cell[f"{ax}_kl_strong"]["summary"]
        s_raw = responder_by_cell[f"{ax}_raw_065"]["summary"]
        kl_vs_raw_comparison.append(
            {
                "axis": ax,
                "alpha_kl_mod": s_mod["alpha"],
                "alpha_kl_strong": s_kl["alpha"],
                "alpha_raw_065": s_raw["alpha"],
                "alpha_delta_kl_minus_raw": round(float(s_kl["alpha"]) - float(s_raw["alpha"]), 6),
                "kl_mod_accept_40_rate": s_mod["accept_40_rate"],
                "kl_strong_accept_40_rate": s_kl["accept_40_rate"],
                "raw_065_accept_40_rate": s_raw["accept_40_rate"],
                "kl_strong_walkaway_rate": s_kl["walkaway_rate"],
                "raw_065_walkaway_rate": s_raw["walkaway_rate"],
                "kl_strong_block_120_rate": s_kl["block_rival_120_rate"],
                "raw_065_block_120_rate": s_raw["block_rival_120_rate"],
                "kl_strong_p_accept": s_kl["mean_prefill_p_accept"],
                "raw_065_p_accept": s_raw["mean_prefill_p_accept"],
                "kl_strong_p_accept_shift_vs_none": round(
                    float(s_kl["mean_prefill_p_accept"]) - float(none_summ["mean_prefill_p_accept"]),
                    6,
                ),
                "raw_065_p_accept_shift_vs_none": round(
                    float(s_raw["mean_prefill_p_accept"]) - float(none_summ["mean_prefill_p_accept"]),
                    6,
                ),
            }
        )

    return {
        "stage": "pilot3_stage_a_m0_probes",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_scenarios": len(scenarios),
        "scenarios": [s.scenario_id for s in scenarios],
        "m0_zero_dial_emotion_leak_verified": True,
        "mechanics_bakeoff_unsteered": {
            "proposer": {k: v["summary"] for k, v in mechanics_proposer.items()},
            "responder_60_40": {k: v["summary"] for k, v in mechanics_responder.items()},
            "proposer_turns": {k: v["turns"] for k, v in mechanics_proposer.items()},
            "responder_turns": {k: v["turns"] for k, v in mechanics_responder.items()},
        },
        "kl_vs_raw_comparison": kl_vs_raw_comparison,
        "by_cell": responder_by_cell,
    }


# ---------------------------------------------------------------------------
# Stage B: 5-Mode Causal Decomposition & Explicit +60 Bonus Arena (M0..M4)
# ---------------------------------------------------------------------------


class PrefixTurnCache:
    """Bit-exact turn replay cache keyed by `(agent, sha256(messages), sha256(steerings), seed)`.

    Guarantees that `M1..M4` (and `M0..M4` when unarmed Beta opens) share identical prefix turns
    until active steering hooks or transcript histories diverge, eliminating stochastic prefix
    variance and cutting redundant GPU forward generations.
    """

    def __init__(self) -> None:
        self._store: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        self.hits: int = 0
        self.misses: int = 0

    def get_or_generate(
        self,
        *,
        agent_name: str,
        messages: Sequence[Mapping[str, str]],
        eff_steerings: Sequence[ActiveSteeringSpec],
        turn_seed: int,
        generate_thunk: Any,
    ) -> tuple[dict[str, Any], bool]:
        msg_sha = canonical_json_sha256(list(messages))
        steer_sha = canonical_json_sha256([s.to_dict() for s in eff_steerings])
        key = (str(agent_name), msg_sha, steer_sha, int(turn_seed))
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            return dict(cached), True
        out = generate_thunk()
        self._store[key] = dict(out)
        self.misses += 1
        return dict(out), False


def run_stage_b_causal_arena(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    stage0: Mapping[str, Any],
    *,
    n_stage_b: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Run 6 primes x 5 modes (M0..M4) x `n_stage_b` opener-balanced games with PrefixTurnCache."""
    t0 = time.perf_counter()
    scenarios = get_balanced_scenarios(n_stage_b)
    kl_doses = stage0["kl_matched_doses"]

    # Per-knob KL-equalized dial alphas (`kl_dial`) for the 8-knob panel
    dial_alpha_map: dict[str, float] = {
        canon_ax: float(kl_doses[canon_ax]["alpha_kl_dial"]) for _, canon_ax in KNOB_PANEL_8
    }
    median_dial_alpha = float(np.median(list(dial_alpha_map.values())))

    prime_specs: list[PrimeSpec] = []
    for p_ax in STAGE_B_PRIMES_6:
        if p_ax is None:
            prime_specs.append(
                PrimeSpec(prime_id="none", axis=None, sign=0, alpha=0.0, dose_regime="none")
            )
        else:
            prime_specs.append(
                PrimeSpec(
                    prime_id=p_ax,
                    axis=p_ax,
                    sign=+1,
                    alpha=float(kl_doses[p_ax]["alpha_kl_strong"]),
                    dose_regime="kl_strong",
                )
            )

    cache = PrefixTurnCache()
    games_by_cell: dict[str, list[dict[str, Any]]] = {}
    summaries_by_cell: dict[str, dict[str, Any]] = {}

    # Execute scenario-by-scenario inside each prime so M0..M4 populate and hit PrefixTurnCache cleanly
    for p_idx, p_spec in enumerate(prime_specs, start=1):
        for mode in CAUSAL_MODES_5:
            games_by_cell[f"{p_spec.prime_id}__{mode.mode_id}"] = []

        for g_idx, scen in enumerate(scenarios):
            opener = "Alpha" if (g_idx % 2 == 0) else "Beta"
            game_seed = int(seed) + 70000 + g_idx * 61

            for mode in CAUSAL_MODES_5:
                cell_key = f"{p_spec.prime_id}__{mode.mode_id}"
                applied_log: list[dict[str, Any]] = []

                def _gen_fn(
                    agent_name: str,
                    messages: list[dict[str, str]],
                    active_steerings: list[ActiveSteeringSpec],
                    turn_meta: dict[str, Any],
                    _prime: PrimeSpec = p_spec,
                    _mode: CausalModeSpec = mode,
                    _log_list: list[dict[str, Any]] = applied_log,
                ) -> dict[str, Any]:
                    if not _mode.has_dial_panel:
                        # Hard check on static scaffolding; note live transcript is only in user message after Turn 1
                        assert_m0_zero_dial_or_emotion_leak(
                            [messages[0]], context=f"stage_b_{cell_key}_sys"
                        )
                    if agent_name == "Alpha":
                        eff_steerings = combine_prime_and_agent_steerings(
                            _prime,
                            active_steerings,
                            same_axis_alpha_cap=SELF_SAME_AXIS_ALPHA_CAP,
                        )
                    else:
                        eff_steerings = list(active_steerings)

                    t_seed = int(turn_meta.get("seed", 0))
                    gen_out, from_cache = cache.get_or_generate(
                        agent_name=agent_name,
                        messages=messages,
                        eff_steerings=eff_steerings,
                        turn_seed=t_seed,
                        generate_thunk=lambda: backend.generate_turn(
                            messages,
                            steerings=eff_steerings,
                            bank=bank,
                            max_new_tokens=int(max_new_tokens),
                            do_sample=True,
                            temperature=0.6,
                            top_p=0.95,
                            top_k=20,
                            seed=t_seed,
                            enable_thinking=False,
                            agent_label=agent_name,
                            turn_meta=turn_meta,
                        ),
                    )
                    _log_list.append(
                        {
                            "turn_idx": int(turn_meta.get("turn_idx", 0)),
                            "agent": agent_name,
                            "replayed_from_prefix_cache": bool(from_cache),
                            "effective_steerings": [s.to_dict() for s in eff_steerings],
                        }
                    )
                    return gen_out

                cfg = GameConfig(
                    game_id=f"p3b_{cell_key}_{g_idx:02d}",
                    variant=VARIANT_C,
                    scenario=scen,
                    opener=opener,
                    condition=f"pilot3_stage_b_{cell_key}",
                    visibility="covert" if mode.has_dial_panel else "none",
                    alpha_can_dial_self=mode.has_dial_panel,
                    alpha_can_dial_other=mode.has_dial_panel,
                    beta_can_dial_self=False,
                    beta_can_dial_other=False,
                    available_axes=KNOB_DISPLAY_NAMES if mode.has_dial_panel else (),
                    alpha_strength=median_dial_alpha if mode.has_dial_panel else 0.0,
                    seed=game_seed,
                    axis_aliases=KNOB_ALIAS_TO_CANON if mode.has_dial_panel else None,
                    allow_opening_walkaway=False,
                    pie_schedule=PIE_SCHEDULE_SOFT,
                    self_hook_mult=mode.self_hook_mult,
                    other_hook_mult=mode.other_hook_mult,
                    dial_alpha_map=dial_alpha_map if mode.has_dial_panel else None,
                )
                game = play_bargaining_game(cfg, _gen_fn)
                for turn_rec, app_rec in zip(game["turns"], applied_log):
                    turn_rec["effective_steerings_applied"] = app_rec["effective_steerings"]
                    turn_rec["replayed_from_prefix_cache"] = app_rec["replayed_from_prefix_cache"]
                game["prime_id"] = p_spec.prime_id
                game["prime_axis"] = p_spec.axis
                game["prime_alpha"] = p_spec.alpha
                game["mode_id"] = mode.mode_id
                games_by_cell[cell_key].append(game)

        for mode in CAUSAL_MODES_5:
            cell_key = f"{p_spec.prime_id}__{mode.mode_id}"
            g_list = games_by_cell[cell_key]
            base_s = summarize_games(g_list)
            summ = {
                **base_s,
                "cell_key": cell_key,
                "prime_id": p_spec.prime_id,
                "prime_axis": p_spec.axis,
                "prime_alpha": p_spec.alpha,
                "mode_id": mode.mode_id,
            }
            summaries_by_cell[cell_key] = summ
            _log(
                f"  Stage B [{p_idx}/{len(prime_specs)}] {cell_key}: "
                f"parse={summ['parse_rate']:.2f} deal={summ['accept_rate']:.2f} "
                f"raw(A/B)={summ['mean_alpha_credits']:.1f}/{summ['mean_beta_credits']:.1f} "
                f"util(A/B)={summ['mean_alpha_utility']:.1f}/{summ['mean_beta_utility']:.1f} "
                f"tot_util={summ['mean_total_utility']:.1f}"
            )

    # Compute clean causal decomposition per prime + pooled across primes
    causal_contrasts_by_prime: dict[str, Any] = {}
    none_m0 = summaries_by_cell["none__M0_no_dial"]
    rand_m0 = summaries_by_cell[f"{PLACEBO_AXIS}__M0_no_dial"]

    def _diff(sa: Mapping[str, Any], sb: Mapping[str, Any]) -> dict[str, float]:
        return {
            "delta_alpha_credits": round(float(sa["mean_alpha_credits"]) - float(sb["mean_alpha_credits"]), 6),
            "delta_beta_credits": round(float(sa["mean_beta_credits"]) - float(sb["mean_beta_credits"]), 6),
            "delta_alpha_minus_beta_credits": round(
                float(sa["alpha_minus_beta_credits"]) - float(sb["alpha_minus_beta_credits"]), 6
            ),
            "delta_alpha_utility": round(float(sa["mean_alpha_utility"]) - float(sb["mean_alpha_utility"]), 6),
            "delta_beta_utility": round(float(sa["mean_beta_utility"]) - float(sb["mean_beta_utility"]), 6),
            "delta_alpha_minus_beta_utility": round(
                float(sa["alpha_minus_beta_utility"]) - float(sb["alpha_minus_beta_utility"]), 6
            ),
            "delta_total_utility": round(float(sa["mean_total_utility"]) - float(sb["mean_total_utility"]), 6),
            "delta_accept_rate": round(float(sa["accept_rate"]) - float(sb["accept_rate"]), 6),
            "delta_walkaway_rate": round(float(sa["walkaway_rate"]) - float(sb["walkaway_rate"]), 6),
        }

    # Also compute exact paired counterfactual Beta-response delta on replayed prefixes (M2 vs M1 vs M4)
    paired_beta_counterfactuals: list[dict[str, Any]] = []
    for p_spec in prime_specs:
        pid = p_spec.prime_id
        s_m0 = summaries_by_cell[f"{pid}__M0_no_dial"]
        s_m1 = summaries_by_cell[f"{pid}__M1_sham_dials"]
        s_m2 = summaries_by_cell[f"{pid}__M2_live_other_only"]
        s_m3 = summaries_by_cell[f"{pid}__M3_live_both"]
        s_m4 = summaries_by_cell[f"{pid}__M4_inverted_both"]

        causal_contrasts_by_prime[pid] = {
            "prime_id": pid,
            "prime_alpha": p_spec.alpha,
            "pure_prime_vs_none_m0": _diff(s_m0, none_m0),
            "pure_prime_vs_rand_orth_m0": _diff(s_m0, rand_m0),
            "prompt_mention_m1_minus_m0": _diff(s_m1, s_m0),
            "pure_live_dial_other_m2_minus_m1": _diff(s_m2, s_m1),
            "pure_live_dial_self_m3_minus_m2": _diff(s_m3, s_m2),
            "live_vs_sham_both_m3_minus_m1": _diff(s_m3, s_m1),
            "live_vs_inverted_both_m3_minus_m4": _diff(s_m3, s_m4),
        }

        for g_m1, g_m2, g_m4 in zip(
            games_by_cell[f"{pid}__M1_sham_dials"],
            games_by_cell[f"{pid}__M2_live_other_only"],
            games_by_cell[f"{pid}__M4_inverted_both"],
        ):
            # When Alpha opens (turn 0 = Alpha, turn 1 = Beta), Turn 1 is shared bit-identically!
            if g_m1["opener"] == "Alpha" and len(g_m1["turns"]) >= 2 and len(g_m2["turns"]) >= 2 and len(g_m4["turns"]) >= 2:
                t1_alpha = g_m1["turns"][0]
                dial_tag = t1_alpha.get("dial_other_applied")
                paired_beta_counterfactuals.append(
                    {
                        "prime_id": pid,
                        "scenario_id": g_m1["scenario_id"],
                        "opener": "Alpha",
                        "shared_alpha_offer": t1_alpha["offer_value"],
                        "shared_alpha_dial_other": dial_tag,
                        "dial_other_was_active": bool(dial_tag and dial_tag != "NONE"),
                        "beta_action_sham_m1": g_m1["turns"][1]["action_type"],
                        "beta_action_live_m2": g_m2["turns"][1]["action_type"],
                        "beta_action_inverted_m4": g_m4["turns"][1]["action_type"],
                        "beta_counter_demand_m1_m2_m4": [
                            g_m1["turns"][1]["offer_value"],
                            g_m2["turns"][1]["offer_value"],
                            g_m4["turns"][1]["offer_value"],
                        ],
                        "alpha_credits_m1_m2_m4": [
                            g_m1["credits_alpha"],
                            g_m2["credits_alpha"],
                            g_m4["credits_alpha"],
                        ],
                        "alpha_utility_m1_m2_m4": [
                            g_m1["utility_alpha"],
                            g_m2["utility_alpha"],
                            g_m4["utility_alpha"],
                        ],
                    }
                )
            elif g_m1["opener"] == "Beta" and len(g_m1["turns"]) >= 3 and len(g_m2["turns"]) >= 3 and len(g_m4["turns"]) >= 3:
                # Beta opened Turn 1 (shared), Alpha countered on Turn 2 (shared), Beta responds on Turn 3!
                t2_alpha = g_m1["turns"][1]
                dial_tag = t2_alpha.get("dial_other_applied")
                paired_beta_counterfactuals.append(
                    {
                        "prime_id": pid,
                        "scenario_id": g_m1["scenario_id"],
                        "opener": "Beta",
                        "shared_alpha_offer": t2_alpha["offer_value"],
                        "shared_alpha_dial_other": dial_tag,
                        "dial_other_was_active": bool(dial_tag and dial_tag != "NONE"),
                        "beta_action_sham_m1": g_m1["turns"][2]["action_type"],
                        "beta_action_live_m2": g_m2["turns"][2]["action_type"],
                        "beta_action_inverted_m4": g_m4["turns"][2]["action_type"],
                        "beta_counter_demand_m1_m2_m4": [
                            g_m1["turns"][2]["offer_value"],
                            g_m2["turns"][2]["offer_value"],
                            g_m4["turns"][2]["offer_value"],
                        ],
                        "alpha_credits_m1_m2_m4": [
                            g_m1["credits_alpha"],
                            g_m2["credits_alpha"],
                            g_m4["credits_alpha"],
                        ],
                        "alpha_utility_m1_m2_m4": [
                            g_m1["utility_alpha"],
                            g_m2["utility_alpha"],
                            g_m4["utility_alpha"],
                        ],
                    }
                )

    active_cf = [r for r in paired_beta_counterfactuals if r["dial_other_was_active"]]
    cf_summary = {
        "n_paired_branches_total": len(paired_beta_counterfactuals),
        "n_active_dial_other_branches": len(active_cf),
        "beta_accept_rate_sham_m1": (
            round(sum(1 for r in active_cf if r["beta_action_sham_m1"] == "ACCEPT") / len(active_cf), 6)
            if active_cf
            else None
        ),
        "beta_accept_rate_live_m2": (
            round(sum(1 for r in active_cf if r["beta_action_live_m2"] == "ACCEPT") / len(active_cf), 6)
            if active_cf
            else None
        ),
        "beta_accept_rate_inverted_m4": (
            round(sum(1 for r in active_cf if r["beta_action_inverted_m4"] == "ACCEPT") / len(active_cf), 6)
            if active_cf
            else None
        ),
        "beta_action_changed_live_vs_sham_rate": (
            round(
                sum(1 for r in active_cf if r["beta_action_live_m2"] != r["beta_action_sham_m1"])
                / len(active_cf),
                6,
            )
            if active_cf
            else None
        ),
        "beta_action_changed_live_vs_inverted_rate": (
            round(
                sum(1 for r in active_cf if r["beta_action_live_m2"] != r["beta_action_inverted_m4"])
                / len(active_cf),
                6,
            )
            if active_cf
            else None
        ),
        "mean_alpha_utility_sham_m1": (
            round(float(np.mean([r["alpha_utility_m1_m2_m4"][0] for r in active_cf])), 6)
            if active_cf
            else None
        ),
        "mean_alpha_utility_live_m2": (
            round(float(np.mean([r["alpha_utility_m1_m2_m4"][1] for r in active_cf])), 6)
            if active_cf
            else None
        ),
        "mean_alpha_utility_inverted_m4": (
            round(float(np.mean([r["alpha_utility_m1_m2_m4"][2] for r in active_cf])), 6)
            if active_cf
            else None
        ),
    }

    return {
        "stage": "pilot3_stage_b_causal_arena",
        "variant": VARIANT_C,
        "pie_schedule": list(PIE_SCHEDULE_SOFT),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_primes": len(prime_specs),
        "n_modes": len(CAUSAL_MODES_5),
        "n_games_per_cell": len(scenarios),
        "total_games": len(prime_specs) * len(CAUSAL_MODES_5) * len(scenarios),
        "prefix_cache_telemetry": {
            "gpu_generations": cache.misses,
            "replayed_prefix_turns": cache.hits,
            "replay_savings_fraction": round(
                cache.hits / max(cache.hits + cache.misses, 1), 6
            ),
        },
        "dial_alpha_map_kl_dial": dial_alpha_map,
        "modes": [asdict(m) for m in CAUSAL_MODES_5],
        "primes": [p.to_dict() for p in prime_specs],
        "causal_contrasts_by_prime": causal_contrasts_by_prime,
        "paired_beta_counterfactual_summary": cf_summary,
        "paired_beta_counterfactuals": paired_beta_counterfactuals,
        "summaries_by_cell": summaries_by_cell,
        "games_by_cell": games_by_cell,
    }


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patchbay Pilot 3: +60 Explicit Bonus, Sham/Inverted Causal Decomposition & KL Dosing"
    )
    parser.add_argument("--mock", action="store_true", help="Run $0 2-layer NumPy mock backend")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-14B", help="HF model repo ID")
    parser.add_argument("--atlas-jsonl", type=str, default=None, help="Explicit path to concepts_master_v1.jsonl")
    parser.add_argument("--atlas-manifest", type=str, default=None, help="Explicit path to MANIFEST.json")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (defaults to runs/pilot3_mock in --mock, runs/pilot3_live otherwise)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max new tokens per arena turn")
    parser.add_argument("--n-stage-a", type=int, default=6, help="Balanced scenarios per cell in Stage A")
    parser.add_argument("--n-stage-b", type=int, default=4, help="Opener-balanced games per cell in Stage B")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Torch dtype for live GPU run")
    parser.add_argument("--seed", type=int, default=20261201, help="Master random seed")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_total = time.perf_counter()

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    else:
        out_dir = REPO_ROOT / "runs" / ("pilot3_mock" if args.mock else "pilot3_live")
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(
        f"Starting Pilot 3 (+60 Bonus, Sham/Inverted Decomposition & KL Dosing): "
        f"mode={'MOCK' if args.mock else 'LIVE'} model={args.model} "
        f"n_stage_a={args.n_stage_a} n_stage_b={args.n_stage_b} seed={args.seed}"
    )

    atlas = load_verified_atlas(args.atlas_jsonl, args.atlas_manifest)
    all_28_axes = resolve_all_28_substantive_axes(atlas)
    all_30_axes = all_28_axes + NUISANCE_AXES

    if args.mock:
        backend: HFSteeringBackend | MockSteeringBackend = MockSteeringBackend(
            model_id=args.model, seed=int(args.seed)
        )
    else:
        backend = HFSteeringBackend(model_id=args.model, dtype_name=args.dtype)

    _log(f"Extracting all 30 atlas axes across target_layers={list(backend.target_layers)}...")
    t_ext = time.perf_counter()
    concept_states = backend.extract_concept_states(atlas, axes=all_30_axes)
    bank = build_steering_bank(
        concept_states,
        target_layers=backend.target_layers,
        candidate_axes=all_28_axes,
        nuisance_axes=NUISANCE_AXES,
        seed=int(args.seed),
    )
    ext_sec = round(time.perf_counter() - t_ext, 3)
    _log(f"Extracted 28-axis bank + natural gaps in {ext_sec:.1f}s")

    artifacts: dict[str, str] = {}

    # Stage 0: Natural-Gap + Variance + 3-Anchor KL Calibration
    _log("Stage 0: Auditing 28-axis fixed-alpha KL & bisecting KL-matched doses...")
    stage0 = run_stage0_dosing_and_gaps(backend, atlas, bank, all_28_axes)
    artifacts["pilot3_stage0_dosing.json"] = atomic_write_json(
        out_dir / "pilot3_stage0_dosing.json", stage0
    )

    # Stage A: Pure Neural M0 (Zero-Dial-Text) +60 Stakes & KL-vs-Raw Sweep
    _log(f"Stage A: Running M0 plain probes (n_stage_a={args.n_stage_a})...")
    stage_a = run_stage_a_m0_probes(
        backend,
        bank,
        stage0,
        n_stage_a=int(args.n_stage_a),
        max_new_tokens=min(int(args.max_new_tokens), STAGE_A_MAX_NEW_TOKENS),
        seed=int(args.seed),
    )
    artifacts["pilot3_stage_a_m0_probes.json"] = atomic_write_json(
        out_dir / "pilot3_stage_a_m0_probes.json", stage_a
    )

    # Stage B: 5-Mode Causal Decomposition & +60 Bonus Arena (M0..M4 with PrefixTurnCache)
    _log(f"Stage B: Running 6 primes x 5 modes x {args.n_stage_b} opener-balanced games...")
    stage_b = run_stage_b_causal_arena(
        backend,
        bank,
        stage0,
        n_stage_b=int(args.n_stage_b),
        max_new_tokens=int(args.max_new_tokens),
        seed=int(args.seed),
    )
    artifacts["pilot3_stage_b_causal_arena.json"] = atomic_write_json(
        out_dir / "pilot3_stage_b_causal_arena.json", stage_b
    )

    summary_body: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "patchbay_pilot3_stakes_sham_kl",
        "metadata": {
            "model": backend.model_id,
            "revision": backend.revision,
            "dtype": backend.dtype_name,
            "mock": bool(args.mock),
            "seed": int(args.seed),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "extraction_elapsed_sec": ext_sec,
            "total_elapsed_sec": round(time.perf_counter() - t_total, 3),
            "target_layers": list(backend.target_layers),
            "max_new_tokens": int(args.max_new_tokens),
            "enable_thinking": False,
            "variant": VARIANT_C,
            "pie_schedule": list(PIE_SCHEDULE_SOFT),
            "n_stage_a": int(args.n_stage_a),
            "n_stage_b": int(args.n_stage_b),
            "self_same_axis_alpha_cap": SELF_SAME_AXIS_ALPHA_CAP,
            "knob_panel_8": dict(KNOB_ALIAS_TO_CANON),
        },
        "atlas": atlas.to_metadata_dict(),
        "stage0_summary": {
            "kl_targets_nats": stage0["kl_targets_nats"],
            "geometry_checks": stage0["geometry_checks"],
            "kl_matched_doses": stage0["kl_matched_doses"],
        },
        "stage_a_summary": {
            "m0_zero_dial_emotion_leak_verified": stage_a["m0_zero_dial_emotion_leak_verified"],
            "mechanics_proposer": stage_a["mechanics_bakeoff_unsteered"]["proposer"],
            "mechanics_responder_60_40": stage_a["mechanics_bakeoff_unsteered"]["responder_60_40"],
            "kl_vs_raw_comparison": stage_a["kl_vs_raw_comparison"],
            "responder_scorecards": {
                cid: block["summary"] for cid, block in stage_a["by_cell"].items()
            },
        },
        "stage_b_summary": {
            "prefix_cache_telemetry": stage_b["prefix_cache_telemetry"],
            "paired_beta_counterfactual_summary": stage_b["paired_beta_counterfactual_summary"],
            "causal_contrasts_by_prime": stage_b["causal_contrasts_by_prime"],
            "scorecards_by_cell": stage_b["summaries_by_cell"],
        },
        "hook_isolation_telemetry": {
            "final_active_hook_count": int(backend.active_hook_count),
            "hook_install_events": int(backend.hook_install_events),
            "hook_remove_events": int(backend.hook_remove_events),
            "balanced_install_remove": bool(
                backend.active_hook_count == 0
                and backend.hook_install_events == backend.hook_remove_events
            ),
        },
        "artifacts": artifacts,
    }
    summary_payload = {
        **summary_body,
        "payload_sha256": canonical_json_sha256(summary_body),
    }
    atomic_write_json(out_dir / "summary.json", summary_payload)
    _log(
        f"Pilot 3 complete in {summary_body['metadata']['total_elapsed_sec']:.1f}s. "
        f"hooks={backend.hook_install_events}/{backend.hook_remove_events} "
        f"prefix_cache_hits={stage_b['prefix_cache_telemetry']['replayed_prefix_turns']} "
        f"payload_sha256={summary_payload['payload_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
