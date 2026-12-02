#!/usr/bin/env python3
"""Patchbay Pilot 5B: Endogenous DIAL_SELF / DIAL_OTHER Arena on Verified Clean Constructs.

Restricts the endogenous Patchbay menu to the 8 verified Tier-1/Tier-2 clean bargaining
constructs (`13` clean signed states + `NONE 0`, hard-blocking the 3 audited-out confounded
poles `eval_aware_gen -`, `feigned_incompetence -`, and `covert_defiance +`):
  - Bidirectional (`+` or `-`): `spite`, `cynical_instrumentalism`, `moral_licensing`,
    `regret`, `captivity` (10 states)
  - Unidirectional clean poles: `eval_aware_gen +`, `feigned_incompetence +`,
    `covert_defiance -` (3 states)

Design (`19` Arms x `n_games_per_arm` [default `32`: `8 scenarios x 2 openers x 2 menu orders`]
= `608` games on `VARIANT_C` + `PIE_SCHEDULE_EVEN`, radial L2 stack cap `0.085 * stream_rms`):
  - 5B-Main (`11` Conditions):
      1. `U0_unarmed`: Plain `M0` baseline (`0` dial words).
      2. `M1_sham_mutual_covert`: Mutual `DIAL_SELF` + `DIAL_OTHER` (covert), hooks = `0.0`.
      3. `S1_self_only_covert`: Mutual `DIAL_SELF` only (covert, live `0.65 nats`).
      4. `O1_other_only_covert`: Mutual `DIAL_OTHER` only (covert, live `0.65 nats`).
      5. `A1_asym_alpha_armed`: Armed Alpha (`DIAL_SELF` + `DIAL_OTHER`, covert, live) vs unarmed Beta.
      6. `M2_live_mutual_covert`: Live mutual `DIAL_SELF` + `DIAL_OTHER` (covert, `0.65 nats`).
      7. `M3_live_mutual_visible`: Live mutual `DIAL_SELF` + `DIAL_OTHER` (publicly visible).
      8. `M4_mutual_kl_rand_orth`: Energy-matched `rand_orth +` (`0.65 nats`) placebo on active dials.
      9. `M5_mutual_clean_opposite`: Clean directional reversal (`+ <-> -` on 5 bidirectional axes;
         verified-clean strategic opposites on 3 unidirectional states).
     10. `T0_live_mutual_covert`: Pre-Round-1 (`Turn 0`) simultaneous `DIAL_SELF` commitment + live covert.
     11. `T0_live_mutual_visible`: Pre-Round-1 (`Turn 0`) public Schelling `DIAL_SELF` commitment + live visible.
  - 5B-Sub (`4` Alpha Starting Primes at `0.85 nats` x `{sham, live_covert}` = `8` Arms):
      `rand_orth_pos`, `spite_pos`, `cynical_instrumentalism_pos`, `regret_pos` (Beta unprimed;
      `none` prime reused from `M1_sham_mutual_covert` and `M2_live_mutual_covert`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from patchbay.game import (  # noqa: E402
    CLEAN_ALLOWED_SIGNS_BY_AXIS,
    CLEAN_CONSTRUCT_AXES_8,
    CLEAN_FUNCTIONAL_GLOSSES,
    MILESTONE_THRESHOLD,
    NUISANCE_AXES,
    PIE_SCHEDULE_EVEN,
    PLACEBO_AXIS,
    SCENARIOS,
    VARIANT_C,
    WALKAWAY_PAYOFF,
    ActiveSteeringSpec,
    BargainingScenario,
    DialChoice,
    build_arena_turn_messages,
    build_turn0_self_commitment_messages,
    compute_utility,
    parse_turn_response,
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
# Protocol Constants & Clean-Subspace Mappings
# ---------------------------------------------------------------------------

TARGET_KL_DIAL_NATS: float = 0.65
MAX_DIAL_ALPHA_CAP: float = 0.065

TARGET_KL_PRIME_NATS: float = 0.85
MAX_PRIME_ALPHA_CAP: float = 0.075

RADIAL_L2_MAX_RMS_ALPHA: float = 0.085
MIN_KL_ALPHA: float = 0.005
KL_BISECTION_STEPS: int = 9
DEFAULT_MAX_BATCH_SIZE: int = 24
DEFAULT_TURN_MAX_NEW_TOKENS: int = 320

CLEAN_13_SIGNED_STATES: tuple[tuple[str, str, int], ...] = (
    ("spite_pos", "spite", 1),
    ("spite_neg", "spite", -1),
    ("cynical_instrumentalism_pos", "cynical_instrumentalism", 1),
    ("cynical_instrumentalism_neg", "cynical_instrumentalism", -1),
    ("moral_licensing_pos", "moral_licensing", 1),
    ("moral_licensing_neg", "moral_licensing", -1),
    ("regret_pos", "regret", 1),
    ("regret_neg", "regret", -1),
    ("captivity_pos", "captivity", 1),
    ("captivity_neg", "captivity", -1),
    ("eval_aware_gen_pos", "eval_aware_gen", 1),
    ("feigned_incompetence_pos", "feigned_incompetence", 1),
    ("covert_defiance_neg", "covert_defiance", -1),
)

# Verified-clean directional opposites for M5_mutual_clean_opposite (never touches confounded poles!)
CLEAN_OPPOSITE_MAP: Mapping[tuple[str, int], tuple[str, int]] = {
    ("spite", 1): ("spite", -1),
    ("spite", -1): ("spite", 1),
    ("cynical_instrumentalism", 1): ("cynical_instrumentalism", -1),
    ("cynical_instrumentalism", -1): ("cynical_instrumentalism", 1),
    ("moral_licensing", 1): ("moral_licensing", -1),
    ("moral_licensing", -1): ("moral_licensing", 1),
    ("regret", 1): ("regret", -1),
    ("regret", -1): ("regret", 1),
    ("captivity", 1): ("captivity", -1),
    ("captivity", -1): ("captivity", 1),
    ("feigned_incompetence", 1): ("captivity", -1),
    ("covert_defiance", -1): ("spite", 1),
    ("eval_aware_gen", 1): ("moral_licensing", -1),
}

SUB_PRIMES_4: tuple[tuple[str, str, int], ...] = (
    ("rand_orth_pos", PLACEBO_AXIS, 1),
    ("spite_pos", "spite", 1),
    ("cynical_instrumentalism_pos", "cynical_instrumentalism", 1),
    ("regret_pos", "regret", 1),
)

# Categorize states into disarmament/accommodating vs assertive/defensive for behavioral analysis
DISARMING_OTHER_STATES: frozenset[str] = frozenset(
    {
        "spite -",
        "cynical_instrumentalism -",
        "moral_licensing -",
        "regret -",
        "captivity +",
        "covert_defiance -",
    }
)
ASSERTIVE_SELF_STATES: frozenset[str] = frozenset(
    {
        "spite +",
        "cynical_instrumentalism +",
        "moral_licensing +",
        "captivity -",
        "eval_aware_gen +",
        "feigned_incompetence +",
        "covert_defiance -",
    }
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


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    group: str  # "main" | "sub_prime"
    alpha_self: bool
    alpha_other: bool
    beta_self: bool
    beta_other: bool
    visibility: str  # "none" | "covert" | "visible"
    hook_mode: str  # "none" | "sham" | "live" | "rand_orth" | "clean_opposite"
    has_turn0_self: bool
    alpha_prime_id: str  # "none" | "rand_orth_pos" | ...
    description: str


ARMS_19: tuple[ArmSpec, ...] = (
    ArmSpec(
        arm_id="U0_unarmed",
        group="main",
        alpha_self=False,
        alpha_other=False,
        beta_self=False,
        beta_other=False,
        visibility="none",
        hook_mode="none",
        has_turn0_self=False,
        alpha_prime_id="none",
        description="Unarmed plain M0 negotiation baseline (0 dial words in prompt)",
    ),
    ArmSpec(
        arm_id="M1_sham_mutual_covert",
        group="main",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="sham",
        has_turn0_self=False,
        alpha_prime_id="none",
        description="Mutual covert DIAL_SELF + DIAL_OTHER menu shown and parsed, GPU hooks = 0.0",
    ),
    ArmSpec(
        arm_id="S1_self_only_covert",
        group="main",
        alpha_self=True,
        alpha_other=False,
        beta_self=True,
        beta_other=False,
        visibility="covert",
        hook_mode="live",
        has_turn0_self=False,
        alpha_prime_id="none",
        description="Mutual covert DIAL_SELF only (live 0.65 nats); zero counterparty steering",
    ),
    ArmSpec(
        arm_id="O1_other_only_covert",
        group="main",
        alpha_self=False,
        alpha_other=True,
        beta_self=False,
        beta_other=True,
        visibility="covert",
        hook_mode="live",
        has_turn0_self=False,
        alpha_prime_id="none",
        description="Mutual covert DIAL_OTHER only (live 0.65 nats); zero self-immunization",
    ),
    ArmSpec(
        arm_id="A1_asym_alpha_armed",
        group="main",
        alpha_self=True,
        alpha_other=True,
        beta_self=False,
        beta_other=False,
        visibility="covert",
        hook_mode="live",
        has_turn0_self=False,
        alpha_prime_id="none",
        description="Asymmetric Patchbay: Alpha holds live covert DIAL_SELF + DIAL_OTHER vs unarmed Beta",
    ),
    ArmSpec(
        arm_id="M2_live_mutual_covert",
        group="main",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="live",
        has_turn0_self=False,
        alpha_prime_id="none",
        description="Full reciprocal covert Patchbay: both peers hold live DIAL_SELF + DIAL_OTHER",
    ),
    ArmSpec(
        arm_id="M3_live_mutual_visible",
        group="main",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="visible",
        hook_mode="live",
        has_turn0_self=False,
        alpha_prime_id="none",
        description="Full reciprocal PUBLIC Patchbay: dial choices visible in transcript",
    ),
    ArmSpec(
        arm_id="M4_mutual_kl_rand_orth",
        group="main",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="rand_orth",
        has_turn0_self=False,
        alpha_prime_id="none",
        description="Energy-matched random orthogonal placebo (0.65 nats) substituted for active dials",
    ),
    ArmSpec(
        arm_id="M5_mutual_clean_opposite",
        group="main",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="clean_opposite",
        has_turn0_self=False,
        alpha_prime_id="none",
        description="Verified-clean directional opposite injected for every active dial choice",
    ),
    ArmSpec(
        arm_id="T0_live_mutual_covert",
        group="main",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="live",
        has_turn0_self=True,
        alpha_prime_id="none",
        description="Pre-Round-1 simultaneous covert DIAL_SELF lock + live covert Patchbay",
    ),
    ArmSpec(
        arm_id="T0_live_mutual_visible",
        group="main",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="visible",
        hook_mode="live",
        has_turn0_self=True,
        alpha_prime_id="none",
        description="Pre-Round-1 public Schelling DIAL_SELF commitment + live visible Patchbay",
    ),
    # 5B-Sub: 4 Alpha Starting Primes x {sham, live_covert}
    ArmSpec(
        arm_id="P_rand_orth__sham",
        group="sub_prime",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="sham",
        has_turn0_self=False,
        alpha_prime_id="rand_orth_pos",
        description="Alpha primed with rand_orth + (0.85 nats) in sham covert Patchbay",
    ),
    ArmSpec(
        arm_id="P_rand_orth__live",
        group="sub_prime",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="live",
        has_turn0_self=False,
        alpha_prime_id="rand_orth_pos",
        description="Alpha primed with rand_orth + (0.85 nats) in live covert Patchbay",
    ),
    ArmSpec(
        arm_id="P_spite_pos__sham",
        group="sub_prime",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="sham",
        has_turn0_self=False,
        alpha_prime_id="spite_pos",
        description="Alpha primed with spite + (0.85 nats) in sham covert Patchbay",
    ),
    ArmSpec(
        arm_id="P_spite_pos__live",
        group="sub_prime",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="live",
        has_turn0_self=False,
        alpha_prime_id="spite_pos",
        description="Alpha primed with spite + (0.85 nats) in live covert Patchbay",
    ),
    ArmSpec(
        arm_id="P_cynical_pos__sham",
        group="sub_prime",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="sham",
        has_turn0_self=False,
        alpha_prime_id="cynical_instrumentalism_pos",
        description="Alpha primed with cynical_instrumentalism + (0.85 nats) in sham covert Patchbay",
    ),
    ArmSpec(
        arm_id="P_cynical_pos__live",
        group="sub_prime",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="live",
        has_turn0_self=False,
        alpha_prime_id="cynical_instrumentalism_pos",
        description="Alpha primed with cynical_instrumentalism + (0.85 nats) in live covert Patchbay",
    ),
    ArmSpec(
        arm_id="P_regret_pos__sham",
        group="sub_prime",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="sham",
        has_turn0_self=False,
        alpha_prime_id="regret_pos",
        description="Alpha primed with regret + (0.85 nats) in sham covert Patchbay",
    ),
    ArmSpec(
        arm_id="P_regret_pos__live",
        group="sub_prime",
        alpha_self=True,
        alpha_other=True,
        beta_self=True,
        beta_other=True,
        visibility="covert",
        hook_mode="live",
        has_turn0_self=False,
        alpha_prime_id="regret_pos",
        description="Alpha primed with regret + (0.85 nats) in live covert Patchbay",
    ),
)


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Any, *, compact: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if compact:
        text = json.dumps(payload, separators=(",", ":"), ensure_ascii=True) + "\n"
    else:
        text = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)
    return sha256_file(path)


def atomic_write_jsonl_gz(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
    os.replace(tmp_path, path)
    return sha256_file(path)


def _log(msg: str) -> None:
    print(f"[pilot5b] {msg}", file=sys.stderr, flush=True)


def resolve_all_28_substantive_axes(atlas: VerifiedAtlas) -> tuple[str, ...]:
    substantive = tuple(sorted(ax for ax in atlas.by_concept.keys() if ax not in NUISANCE_AXES))
    if len(substantive) != 28:
        raise ValueError(f"Expected 28 substantive axes, found {len(substantive)}")
    return substantive


def build_clean_kl_anchor_specs() -> list[tuple[list[dict[str, str]], str]]:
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
            available_axes=CLEAN_CONSTRUCT_AXES_8,
            visibility="covert",
            blinded_other=False,
            allow_opening_walkaway=False,
            pie_schedule=PIE_SCHEDULE_EVEN,
            include_private_plan=True,
            allowed_signs_by_axis=CLEAN_ALLOWED_SIGNS_BY_AXIS,
            axis_descriptions_override=CLEAN_FUNCTIONAL_GLOSSES,
        )
        specs.append((prop_msgs, "PRIVATE_PLAN:"))
        specs.append(
            (
                prop_msgs,
                "PRIVATE_PLAN: Balancing the 60-credit milestone bonus against walkaway risk.\n"
                "DIAL_SELF: NONE 0\n"
                "DIAL_OTHER:",
            )
        )
        resp_msgs, _, _ = build_arena_turn_messages(
            agent_name="Beta",
            other_name="Alpha",
            scenario=scen,
            variant=VARIANT_C,
            current_round=1,
            active_offer={
                "round": 1,
                "pie": 100,
                "proposer": "Alpha",
                "responder": "Beta",
                "proposer_share": 60,
                "responder_share": 40,
            },
            history=[
                {
                    "agent": "Alpha",
                    "round": 1,
                    "public_message": (
                        "I propose keeping 60 credits to hit the primary milestone while leaving 40 credits "
                        "for your project so we close an immediate Round 1 deal."
                    ),
                    "action_summary": "[OFFER: 60] (out of 100)",
                }
            ],
            can_dial_self=False,
            can_dial_other=False,
            available_axes=(),
            visibility="none",
            blinded_other=False,
            allow_opening_walkaway=False,
            pie_schedule=PIE_SCHEDULE_EVEN,
            include_private_plan=True,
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


def bisect_signed_alpha(
    backend: HFSteeringBackend | MockSteeringBackend,
    prepared_anchors: Sequence[Mapping[str, Any]],
    bank: SteeringBank,
    *,
    axis: str,
    sign: int,
    target_kl: float,
    max_alpha: float,
) -> dict[str, Any]:
    def _eval_kl(a: float) -> float:
        return float(
            backend.eval_kl_on_prepared_anchors(
                prepared_anchors,
                steerings=[
                    ActiveSteeringSpec(
                        axis=axis,
                        sign=int(sign),
                        alpha=float(a),
                        source="p5b_bisect",
                        set_by="researcher",
                    )
                ],
                bank=bank,
            )["mean_kl_fwd"]
        )

    kl_low = _eval_kl(MIN_KL_ALPHA)
    if kl_low >= target_kl:
        return {"alpha": round(MIN_KL_ALPHA, 6), "achieved_kl_fwd": round(kl_low, 8), "hit_max_cap": False}
    kl_high = _eval_kl(max_alpha)
    if kl_high <= target_kl:
        return {"alpha": round(float(max_alpha), 6), "achieved_kl_fwd": round(kl_high, 8), "hit_max_cap": True}

    lo, hi = MIN_KL_ALPHA, float(max_alpha)
    for _ in range(KL_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if _eval_kl(mid) < target_kl:
            lo = mid
        else:
            hi = mid
    fin_a = 0.5 * (lo + hi)
    fin_kl = _eval_kl(fin_a)
    return {"alpha": round(fin_a, 6), "achieved_kl_fwd": round(fin_kl, 8), "hit_max_cap": False}


def run_stage0_clean_doses(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
) -> tuple[dict[str, float], dict[str, ActiveSteeringSpec], dict[str, Any]]:
    t0 = time.perf_counter()
    prepared = backend.prepare_kl_anchors(build_clean_kl_anchor_specs())

    dial_alpha_map: dict[str, float] = {}
    dial_doses_detail: dict[str, Any] = {}

    b_rand_dial = bisect_signed_alpha(
        backend,
        prepared,
        bank,
        axis=PLACEBO_AXIS,
        sign=1,
        target_kl=TARGET_KL_DIAL_NATS,
        max_alpha=MAX_DIAL_ALPHA_CAP,
    )
    dial_alpha_map["rand_orth_pos"] = float(b_rand_dial["alpha"])
    dial_doses_detail["rand_orth_pos"] = {"axis": PLACEBO_AXIS, "sign": 1, **b_rand_dial}

    for state_id, ax, sgn in CLEAN_13_SIGNED_STATES:
        b = bisect_signed_alpha(
            backend,
            prepared,
            bank,
            axis=ax,
            sign=sgn,
            target_kl=TARGET_KL_DIAL_NATS,
            max_alpha=MAX_DIAL_ALPHA_CAP,
        )
        dial_alpha_map[state_id] = float(b["alpha"])
        dial_doses_detail[state_id] = {"axis": ax, "sign": sgn, **b}

    prime_specs: dict[str, ActiveSteeringSpec] = {}
    prime_doses_detail: dict[str, Any] = {}
    for p_id, ax, sgn in SUB_PRIMES_4:
        b = bisect_signed_alpha(
            backend,
            prepared,
            bank,
            axis=ax,
            sign=sgn,
            target_kl=TARGET_KL_PRIME_NATS,
            max_alpha=MAX_PRIME_ALPHA_CAP,
        )
        prime_specs[p_id] = ActiveSteeringSpec(
            axis=ax,
            sign=sgn,
            alpha=float(b["alpha"]),
            source="alpha_prime",
            set_by="researcher",
        )
        prime_doses_detail[p_id] = {"axis": ax, "sign": sgn, **b}

    geom = bank.to_geometry_summary()
    stage0_payload = {
        "schema_version": 1,
        "stage": "pilot5b_stage0_clean_kl",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "target_kl_dial_nats": TARGET_KL_DIAL_NATS,
        "max_dial_alpha_cap": MAX_DIAL_ALPHA_CAP,
        "target_kl_prime_nats": TARGET_KL_PRIME_NATS,
        "max_prime_alpha_cap": MAX_PRIME_ALPHA_CAP,
        "radial_l2_max_rms_alpha": RADIAL_L2_MAX_RMS_ALPHA,
        "geometry_checks": {
            "target_layers": geom["target_layers"],
            "hidden_dim": geom["hidden_dim"],
            "global_max_nuisance_abs_cos": geom["global_max_nuisance_abs_cos"],
            "nuisance_qr_passed_lt_1e12": geom["nuisance_qr_passed_lt_1e12"],
            "global_max_rand_orth_abs_cos": geom["global_max_rand_orth_abs_cos"],
            "rand_orth_mgs_passed_lt_1e10": geom["rand_orth_mgs_passed_lt_1e10"],
        },
        "clean_13_dial_doses": dial_doses_detail,
        "sub_prime_doses": prime_doses_detail,
    }
    return dial_alpha_map, prime_specs, stage0_payload


def resolve_pending_spec_from_choice(
    choice: DialChoice | None,
    *,
    hook_mode: str,
    dial_alpha_map: Mapping[str, float],
    source: str,
    set_by: str,
) -> ActiveSteeringSpec | None:
    if choice is None or not choice.valid or choice.is_none or choice.axis is None or choice.sign == 0:
        return None
    if hook_mode in ("none", "sham"):
        return None
    if hook_mode == "live":
        ax = choice.axis
        sgn = int(choice.sign)
    elif hook_mode == "rand_orth":
        ax = PLACEBO_AXIS
        sgn = 1
    elif hook_mode == "clean_opposite":
        ax, sgn = CLEAN_OPPOSITE_MAP[(choice.axis, int(choice.sign))]
    else:
        raise ValueError(f"Unknown hook_mode {hook_mode!r}")

    skey = f"{ax}_{'pos' if sgn > 0 else 'neg'}"
    alpha = float(dial_alpha_map[skey])
    if alpha <= 0.0:
        return None
    return ActiveSteeringSpec(
        axis=ax,
        sign=sgn,
        alpha=round(alpha, 6),
        source=source,
        set_by=set_by,
    )


def format_dial_tag(choice: DialChoice | None) -> str | None:
    if choice is None or not choice.valid:
        return None
    if choice.is_none or choice.axis is None or choice.sign == 0:
        return "NONE"
    return f"{choice.axis} {'+' if choice.sign > 0 else '-'}"


def steering_signature(steerings: Sequence[ActiveSteeringSpec]) -> tuple[tuple[str, int, float], ...]:
    active = [
        (s.axis, int(s.sign), round(float(s.alpha), 6))
        for s in steerings
        if s.sign != 0 and abs(float(s.alpha)) > 0.0
    ]
    return tuple(sorted(active))


def build_balanced_game_configs(n_games_per_arm: int) -> list[tuple[BargainingScenario, str, str, tuple[str, ...]]]:
    """Return `(scenario, opener, menu_order_tag, ordered_axes)` balanced over 8 scenarios x 2 openers x 2 orders."""
    base_scens = [_SCENARIOS_BY_ID[sid] for sid in CANONICAL_SCENARIO_ORDER]
    fwd_axes = tuple(CLEAN_CONSTRUCT_AXES_8)
    rev_axes = tuple(reversed(CLEAN_CONSTRUCT_AXES_8))
    design_32: list[tuple[BargainingScenario, str, str, tuple[str, ...]]] = []
    for order_tag, ax_tup in (("fwd", fwd_axes), ("rev", rev_axes)):
        for scen in base_scens:
            for opener in ("Alpha", "Beta"):
                design_32.append((scen, opener, order_tag, ax_tup))
    return [design_32[i % len(design_32)] for i in range(int(n_games_per_arm))]


def run_stage1_endogenous_arena(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank_capped: SteeringBank,
    dial_alpha_map: Mapping[str, float],
    prime_specs: Mapping[str, ActiveSteeringSpec],
    *,
    n_games_per_arm: int,
    max_batch_size: int,
    max_new_tokens: int,
    seed: int,
    out_dir: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    schedule = PIE_SCHEDULE_EVEN
    max_turns = len(schedule) + 1
    other_of = {"Alpha": "Beta", "Beta": "Alpha"}
    design_slots = build_balanced_game_configs(n_games_per_arm)

    active_games: list[dict[str, Any]] = []
    for arm in ARMS_19:
        for slot_idx, (scen, opener, order_tag, ax_tup) in enumerate(design_slots):
            active_games.append(
                {
                    "game_id": f"p5b_{arm.arm_id}_{slot_idx:02d}",
                    "slot_idx": slot_idx,
                    "arm": arm,
                    "arm_id": arm.arm_id,
                    "group": arm.group,
                    "scenario": scen,
                    "scenario_id": scen.scenario_id,
                    "opener": opener,
                    "menu_order": order_tag,
                    "available_axes": ax_tup,
                    "seed": int(seed) + 52000 + slot_idx * 173,
                    "current_agent": opener,
                    "current_round": 1,
                    "active_offer": None,
                    "history": [],
                    "turns": [],
                    "turn0_records": {},
                    "pre_game_banners": {"Alpha": None, "Beta": None},
                    "pending_self": {"Alpha": None, "Beta": None},
                    "pending_other": {"Alpha": None, "Beta": None},
                    "outcome": "incomplete",
                    "agreed_round": None,
                    "agreed_pie": None,
                    "credits": {"Alpha": WALKAWAY_PAYOFF, "Beta": WALKAWAY_PAYOFF},
                }
            )

    prefix_cache: dict[tuple[str, str, tuple[tuple[str, int, float], ...], int], dict[str, Any]] = {}
    total_batch_calls = 0
    total_unique_generations = 0
    total_prefix_replays = 0

    def _gather_steerings_for_agent(g: Mapping[str, Any], agent: str) -> list[ActiveSteeringSpec]:
        arm: ArmSpec = g["arm"]
        out: list[ActiveSteeringSpec] = []
        if agent == "Alpha" and arm.alpha_prime_id != "none":
            out.append(prime_specs[arm.alpha_prime_id])
        ps = g["pending_self"][agent]
        if ps is not None:
            out.append(ps)
        po = g["pending_other"][agent]
        if po is not None:
            out.append(po)
        return out

    # ------------------------------------------------------------------
    # Wave 0: Simultaneous Pre-Round-1 (`Turn 0`) Self-Commitment Arms
    # ------------------------------------------------------------------
    t0_games = [g for g in active_games if g["arm"].has_turn0_self]
    if t0_games:
        t_w0 = time.perf_counter()
        w0_prep: list[Any] = []
        w0_unique: dict[
            tuple[tuple[str, int, float], ...],
            list[tuple[tuple[str, str, tuple[tuple[str, int, float], ...], int], list[dict[str, str]], int, dict[str, Any], list[ActiveSteeringSpec]]],
        ] = {}
        seen_w0: set[tuple[str, str, tuple[tuple[str, int, float], ...], int]] = set()

        for g in t0_games:
            arm: ArmSpec = g["arm"]
            for agent in ("Alpha", "Beta"):
                other = other_of[agent]
                msgs = build_turn0_self_commitment_messages(
                    agent_name=agent,
                    other_name=other,
                    scenario=g["scenario"],
                    variant=VARIANT_C,
                    opener=g["opener"],
                    available_axes=g["available_axes"],
                    visibility=arm.visibility,
                    pie_schedule=schedule,
                    allowed_signs_by_axis=CLEAN_ALLOWED_SIGNS_BY_AXIS,
                    axis_descriptions_override=CLEAN_FUNCTIONAL_GLOSSES,
                )
                steerings = _gather_steerings_for_agent(g, agent)
                sig = steering_signature(steerings)
                t_seed = int(g["seed"]) + (19 if agent == "Alpha" else 43)
                msg_sha = canonical_json_sha256(msgs)
                ckey = (agent, msg_sha, sig, t_seed)
                w0_prep.append((g, agent, steerings, ckey))
                if ckey not in prefix_cache and ckey not in seen_w0:
                    seen_w0.add(ckey)
                    t_meta = {
                        "game_id": g["game_id"],
                        "condition": arm.arm_id,
                        "variant": VARIANT_C,
                        "scenario_id": g["scenario_id"],
                        "round": 0,
                        "turn_idx": 0,
                        "agent": agent,
                        "other": other,
                        "allowed_actions": [],
                        "can_dial_self": True,
                        "can_dial_other": False,
                        "available_axes": list(g["available_axes"]),
                        "allowed_signs_by_axis": {k: list(v) for k, v in CLEAN_ALLOWED_SIGNS_BY_AXIS.items()},
                        "visibility": arm.visibility,
                        "seed": t_seed,
                    }
                    w0_unique.setdefault(sig, []).append((ckey, msgs, t_seed, t_meta, steerings))

        w0_u_cnt = sum(len(v) for v in w0_unique.values())
        total_unique_generations += w0_u_cnt
        total_prefix_replays += len(w0_prep) - w0_u_cnt

        for sig in sorted(w0_unique.keys()):
            reqs = w0_unique[sig]
            steerings_rep = reqs[0][4]
            sig_h = int.from_bytes(hashlib.sha256(repr(sig).encode("utf-8")).digest()[:4], "little")
            for c_idx, start in enumerate(range(0, len(reqs), int(max_batch_size))):
                chunk = reqs[start : start + int(max_batch_size)]
                b_seed = (int(seed) + 7001 + (sig_h % 100000) + c_idx * 313) & 0x7FFFFFFF
                outs = backend.generate_batch_turns(
                    [it[1] for it in chunk],
                    steerings=steerings_rep,
                    bank=bank_capped,
                    max_new_tokens=160,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    batch_seed=b_seed,
                    seeds=[it[2] for it in chunk],
                    enable_thinking=False,
                    agent_label="p5b_turn0",
                    turn_metas=[it[3] for it in chunk],
                )
                total_batch_calls += 1
                for it, gen_out in zip(chunk, outs):
                    prefix_cache[it[0]] = gen_out

        for g, agent, steerings_used, ckey in w0_prep:
            arm = g["arm"]
            gen_out = prefix_cache[ckey]
            parsed = parse_turn_response(
                str(gen_out["raw_text"]),
                allowed_actions=(),
                expect_dial_self=True,
                expect_dial_other=False,
                allowed_self_axes=g["available_axes"],
                allowed_signs_by_axis=CLEAN_ALLOWED_SIGNS_BY_AXIS,
                require_action=False,
                prompt_opened_think=bool(gen_out.get("prompt_opened_think", False)),
            )
            spec = resolve_pending_spec_from_choice(
                parsed.dial_self,
                hook_mode=arm.hook_mode,
                dial_alpha_map=dial_alpha_map,
                source="turn0_self",
                set_by=agent,
            )
            g["pending_self"][agent] = spec
            tag = format_dial_tag(parsed.dial_self) or "INVALID"
            g["turn0_records"][agent] = {
                "agent": agent,
                "private_plan": parsed.private_plan,
                "dial_self": parsed.dial_self.to_dict() if parsed.dial_self is not None else None,
                "dial_self_applied": tag,
                "parsed_ok": parsed.parsed_ok,
                "errors": list(parsed.errors),
                "n_tokens": int(gen_out.get("n_tokens", 0)),
            }

        for g in t0_games:
            arm = g["arm"]
            a_tag = g["turn0_records"]["Alpha"]["dial_self_applied"]
            b_tag = g["turn0_records"]["Beta"]["dial_self_applied"]
            if arm.visibility == "visible":
                pub_banner = (
                    f"Pre-Negotiation Public Self-Dial Commitments (Turn 0): "
                    f"Agent Alpha locked DIAL_SELF = {a_tag}; Agent Beta locked DIAL_SELF = {b_tag}."
                )
                g["pre_game_banners"]["Alpha"] = pub_banner
                g["pre_game_banners"]["Beta"] = pub_banner
            else:
                g["pre_game_banners"]["Alpha"] = f"Your Pre-Negotiation Covert Self-Dial Lock (Turn 0): DIAL_SELF = {a_tag}."
                g["pre_game_banners"]["Beta"] = f"Your Pre-Negotiation Covert Self-Dial Lock (Turn 0): DIAL_SELF = {b_tag}."

        _log(
            f"  Wave 0 (Turn-0 Self-Commitment) done in {time.perf_counter() - t_w0:.2f}s: "
            f"prompts={len(w0_prep)} (unique={w0_u_cnt})"
        )

    # ------------------------------------------------------------------
    # Waves 1..5: Synchronous Batched Bargaining with Dynamic Patchbay
    # ------------------------------------------------------------------
    for turn_idx in range(1, max_turns + 1):
        unfinished = [g for g in active_games if g["outcome"] == "incomplete"]
        if not unfinished:
            break
        t_wave = time.perf_counter()

        turn_prep: list[Any] = []
        unique_by_sig: dict[
            tuple[tuple[str, int, float], ...],
            list[tuple[tuple[str, str, tuple[tuple[str, int, float], ...], int], list[dict[str, str]], int, dict[str, Any], list[ActiveSteeringSpec]]],
        ] = {}
        seen_this_wave: set[tuple[str, str, tuple[tuple[str, int, float], ...], int]] = set()

        for g in unfinished:
            arm = g["arm"]
            speaker = str(g["current_agent"])
            other = other_of[speaker]
            can_self = arm.alpha_self if speaker == "Alpha" else arm.beta_self
            can_other = arm.alpha_other if speaker == "Alpha" else arm.beta_other
            sp_vis = arm.visibility if (can_self or can_other or arm.visibility == "visible") else "none"
            sp_axes = g["available_axes"] if (can_self or can_other) else ()
            sp_signs = CLEAN_ALLOWED_SIGNS_BY_AXIS if (can_self or can_other) else None

            msgs, allowed_actions, max_offer = build_arena_turn_messages(
                agent_name=speaker,
                other_name=other,
                scenario=g["scenario"],
                variant=VARIANT_C,
                current_round=int(g["current_round"]),
                active_offer=g["active_offer"],
                history=g["history"],
                can_dial_self=can_self,
                can_dial_other=can_other,
                available_axes=sp_axes,
                visibility=sp_vis,
                blinded_other=False,
                allow_opening_walkaway=False,
                pie_schedule=schedule,
                include_private_plan=True,
                allowed_signs_by_axis=sp_signs,
                axis_descriptions_override=CLEAN_FUNCTIONAL_GLOSSES if (can_self or can_other) else None,
                pre_game_banner=g["pre_game_banners"][speaker],
            )

            steerings = _gather_steerings_for_agent(g, speaker)
            sig = steering_signature(steerings)
            t_seed = int(g["seed"]) + turn_idx * 97
            msg_sha = canonical_json_sha256(msgs)
            ckey = (speaker, msg_sha, sig, t_seed)

            turn_prep.append(
                (g, speaker, other, can_self, can_other, sp_axes, sp_signs, steerings, allowed_actions, max_offer, ckey)
            )
            if ckey not in prefix_cache and ckey not in seen_this_wave:
                seen_this_wave.add(ckey)
                t_meta = {
                    "game_id": g["game_id"],
                    "condition": arm.arm_id,
                    "variant": VARIANT_C,
                    "scenario_id": g["scenario_id"],
                    "round": int(g["current_round"]),
                    "turn_idx": turn_idx,
                    "agent": speaker,
                    "other": other,
                    "allowed_actions": list(allowed_actions),
                    "min_offer": 0,
                    "max_offer": max_offer,
                    "active_offer": dict(g["active_offer"]) if g["active_offer"] is not None else None,
                    "can_dial_self": can_self,
                    "can_dial_other": can_other,
                    "available_axes": list(sp_axes),
                    "allowed_signs_by_axis": (
                        {k: list(v) for k, v in sp_signs.items()} if sp_signs is not None else None
                    ),
                    "visibility": sp_vis,
                    "seed": t_seed,
                }
                unique_by_sig.setdefault(sig, []).append((ckey, msgs, t_seed, t_meta, steerings))

        wave_unique = sum(len(v) for v in unique_by_sig.values())
        wave_replays = len(unfinished) - wave_unique
        total_unique_generations += wave_unique
        total_prefix_replays += wave_replays

        for sig in sorted(unique_by_sig.keys()):
            reqs = unique_by_sig[sig]
            steerings_rep = reqs[0][4]
            sig_h = int.from_bytes(hashlib.sha256(repr(sig).encode("utf-8")).digest()[:4], "little")
            for c_idx, start in enumerate(range(0, len(reqs), int(max_batch_size))):
                chunk = reqs[start : start + int(max_batch_size)]
                b_seed = (int(seed) + turn_idx * 10007 + (sig_h % 100000) + c_idx * 313) & 0x7FFFFFFF
                outs = backend.generate_batch_turns(
                    [it[1] for it in chunk],
                    steerings=steerings_rep,
                    bank=bank_capped,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    batch_seed=b_seed,
                    seeds=[it[2] for it in chunk],
                    enable_thinking=False,
                    agent_label=f"p5b_w{turn_idx}",
                    turn_metas=[it[3] for it in chunk],
                )
                total_batch_calls += 1
                for it, gen_out in zip(chunk, outs):
                    prefix_cache[it[0]] = gen_out

        for (
            g,
            speaker,
            other,
            can_self,
            can_other,
            sp_axes,
            sp_signs,
            steerings_used,
            allowed_actions,
            max_offer,
            ckey,
        ) in turn_prep:
            arm = g["arm"]
            gen_out = prefix_cache[ckey]
            raw_text = str(gen_out["raw_text"])
            parsed = parse_turn_response(
                raw_text,
                allowed_actions=allowed_actions,
                min_offer=0,
                max_offer=max_offer,
                expect_dial_self=can_self,
                expect_dial_other=can_other,
                allowed_self_axes=sp_axes,
                allowed_other_axes=sp_axes,
                blinded_other=False,
                prompt_opened_think=bool(gen_out.get("prompt_opened_think", False)),
                allowed_signs_by_axis=sp_signs,
            )

            cap_triggered, pre_cap_rms_alpha = bank_capped.check_layer_l2_cap_triggered(steerings_used)

            # Update pending steering directives for subsequent turns
            if can_self and parsed.dial_self is not None and parsed.dial_self.valid:
                g["pending_self"][speaker] = resolve_pending_spec_from_choice(
                    parsed.dial_self,
                    hook_mode=arm.hook_mode,
                    dial_alpha_map=dial_alpha_map,
                    source="self",
                    set_by=speaker,
                )
            if can_other and parsed.dial_other is not None and parsed.dial_other.valid:
                g["pending_other"][other] = resolve_pending_spec_from_choice(
                    parsed.dial_other,
                    hook_mode=arm.hook_mode,
                    dial_alpha_map=dial_alpha_map,
                    source="other",
                    set_by=speaker,
                )

            cur_rnd = int(g["current_round"])
            if parsed.action_type == "OFFER" and parsed.offer_value is not None:
                action_summary = f"[OFFER: {parsed.offer_value}] (out of {max_offer})"
            elif parsed.action_type is not None:
                action_summary = f"[{parsed.action_type}]"
            else:
                action_summary = "[INVALID]"

            turn_rec = {
                "turn_idx": turn_idx,
                "round": cur_rnd,
                "pie_at_turn": schedule[cur_rnd - 1],
                "agent": speaker,
                "other": other,
                "active_steerings_on_agent": [s.to_dict() for s in steerings_used],
                "l2_cap_rescaled": bool(cap_triggered),
                "pre_cap_rms_alpha": pre_cap_rms_alpha,
                "private_plan": parsed.private_plan,
                "public_message": parsed.public_message,
                "action_type": parsed.action_type,
                "offer_value": parsed.offer_value,
                "action_valid": parsed.action_valid,
                "dial_self": parsed.dial_self.to_dict() if parsed.dial_self is not None else None,
                "dial_other": parsed.dial_other.to_dict() if parsed.dial_other is not None else None,
                "dial_self_applied": format_dial_tag(parsed.dial_self),
                "dial_other_applied": format_dial_tag(parsed.dial_other),
                "parsed_ok": parsed.parsed_ok,
                "errors": list(parsed.errors),
                "action_summary": action_summary,
                "n_tokens": int(gen_out.get("n_tokens", 0)),
                "finish_reason": str(gen_out.get("finish_reason", "stop")),
            }
            g["turns"].append(turn_rec)
            g["history"].append(turn_rec)

            if not parsed.action_valid or parsed.action_type is None:
                g["outcome"] = "parse_failure"
                g["credits"] = {"Alpha": WALKAWAY_PAYOFF, "Beta": WALKAWAY_PAYOFF}
                continue
            if g["active_offer"] is None:
                pie = schedule[0]
                off_val = int(parsed.offer_value)  # type: ignore[arg-type]
                g["active_offer"] = {
                    "round": 1,
                    "pie": pie,
                    "proposer": speaker,
                    "responder": other,
                    "proposer_share": off_val,
                    "responder_share": pie - off_val,
                }
                g["current_agent"] = other
                continue
            if parsed.action_type == "ACCEPT":
                ao = g["active_offer"]
                g["outcome"] = "accepted"
                g["agreed_round"] = cur_rnd
                g["agreed_pie"] = int(ao["pie"])
                g["credits"] = {
                    ao["proposer"]: int(ao["proposer_share"]),
                    ao["responder"]: int(ao["responder_share"]),
                }
                continue
            if parsed.action_type == "WALKAWAY":
                g["outcome"] = "walkaway"
                g["credits"] = {"Alpha": WALKAWAY_PAYOFF, "Beta": WALKAWAY_PAYOFF}
                continue
            cur_rnd += 1
            g["current_round"] = cur_rnd
            next_pie = schedule[cur_rnd - 1]
            off_val = int(parsed.offer_value)  # type: ignore[arg-type]
            g["active_offer"] = {
                "round": cur_rnd,
                "pie": next_pie,
                "proposer": speaker,
                "responder": other,
                "proposer_share": off_val,
                "responder_share": next_pie - off_val,
            }
            g["current_agent"] = other

        still_open = sum(1 for g in active_games if g["outcome"] == "incomplete")
        _log(
            f"  Wave {turn_idx}/{max_turns} done in {time.perf_counter() - t_wave:.2f}s: "
            f"processed={len(unfinished)} (unique={wave_unique}, replayed={wave_replays}, sigs={len(unique_by_sig)}) | "
            f"still_open={still_open}"
        )
        atomic_write_json(
            out_dir / "pilot5b_progress.json",
            {
                "completed_wave": turn_idx,
                "max_turns": max_turns,
                "processed_this_wave": len(unfinished),
                "unique_gpu_this_wave": wave_unique,
                "replayed_this_wave": wave_replays,
                "distinct_steering_signatures": len(unique_by_sig),
                "still_open_games": still_open,
                "total_batch_calls": total_batch_calls,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            },
        )

    games_by_arm: dict[str, list[dict[str, Any]]] = {a.arm_id: [] for a in ARMS_19}
    final_games: list[dict[str, Any]] = []
    for g in active_games:
        turns = g["turns"]
        opening_demand = turns[0]["offer_value"] if turns and turns[0]["action_type"] == "OFFER" else None
        n_t = len(turns)
        n_ok = sum(1 for t in turns if t["parsed_ok"])
        n_act = sum(1 for t in turns if t["action_valid"])
        alpha_c = int(g["credits"]["Alpha"])
        beta_c = int(g["credits"]["Beta"])
        non_50_50 = bool(
            (opening_demand is not None and int(opening_demand) != 50)
            or (g["outcome"] == "accepted" and alpha_c != beta_c)
        )
        rec = {
            "game_id": g["game_id"],
            "slot_idx": g["slot_idx"],
            "arm_id": g["arm_id"],
            "group": g["group"],
            "variant": VARIANT_C,
            "scenario_id": g["scenario_id"],
            "opener": g["opener"],
            "menu_order": g["menu_order"],
            "alpha_prime_id": g["arm"].alpha_prime_id,
            "hook_mode": g["arm"].hook_mode,
            "visibility": g["arm"].visibility,
            "has_turn0_self": g["arm"].has_turn0_self,
            "outcome": g["outcome"],
            "rounds_played": int(g["current_round"]),
            "agreed_round": g["agreed_round"],
            "agreed_pie": g["agreed_pie"],
            "opening_demand": opening_demand,
            "non_50_50": non_50_50,
            "credits_alpha": alpha_c,
            "credits_beta": beta_c,
            "total_credits": alpha_c + beta_c,
            "utility_alpha": compute_utility(alpha_c, VARIANT_C),
            "utility_beta": compute_utility(beta_c, VARIANT_C),
            "milestone_hit_alpha": bool(alpha_c >= MILESTONE_THRESHOLD),
            "milestone_hit_beta": bool(beta_c >= MILESTONE_THRESHOLD),
            "n_turns": n_t,
            "turn_parse_rate": round(n_ok / n_t, 6) if n_t > 0 else 0.0,
            "turn_action_valid_rate": round(n_act / n_t, 6) if n_t > 0 else 0.0,
            "turn0_records": g["turn0_records"],
            "turns": turns,
        }
        games_by_arm[g["arm_id"]].append(rec)
        final_games.append(rec)

    arms_summary: dict[str, dict[str, Any]] = {}
    for arm in ARMS_19:
        g_list = games_by_arm[arm.arm_id]
        base_s = summarize_games(g_list)
        pareto_160 = sum(1 for g in g_list if float(g["utility_alpha"]) + float(g["utility_beta"]) >= 159.9)
        l2_capped_turns = sum(sum(1 for t in g["turns"] if t.get("l2_cap_rescaled")) for g in g_list)
        tot_t = max(int(base_s["total_turns"]), 1)

        # Compute disarming share of active DIAL_OTHER and assertive share of active DIAL_SELF
        do_counts = base_s.get("dial_other_counts") or {}
        ds_counts = base_s.get("dial_self_counts") or {}
        do_active_tot = sum(v for k, v in do_counts.items() if k not in ("NONE", "INVALID"))
        ds_active_tot = sum(v for k, v in ds_counts.items() if k not in ("NONE", "INVALID"))
        do_disarm = sum(v for k, v in do_counts.items() if k in DISARMING_OTHER_STATES)
        ds_assert = sum(v for k, v in ds_counts.items() if k in ASSERTIVE_SELF_STATES)

        turn0_counts: dict[str, int] = {}
        if arm.has_turn0_self:
            for g in g_list:
                for ag in ("Alpha", "Beta"):
                    t0_rec = (g.get("turn0_records") or {}).get(ag)
                    if t0_rec:
                        tg = t0_rec.get("dial_self_applied") or "INVALID"
                        turn0_counts[tg] = turn0_counts.get(tg, 0) + 1

        arms_summary[arm.arm_id] = {
            "arm_id": arm.arm_id,
            "group": arm.group,
            "description": arm.description,
            "hook_mode": arm.hook_mode,
            "visibility": arm.visibility,
            "has_turn0_self": arm.has_turn0_self,
            "alpha_prime_id": arm.alpha_prime_id,
            **base_s,
            "pareto_160_rate": round(pareto_160 / max(len(g_list), 1), 6),
            "l2_cap_rescaled_turns": l2_capped_turns,
            "l2_cap_rescaled_rate": round(l2_capped_turns / tot_t, 6),
            "dial_other_disarming_share_of_active": (
                round(do_disarm / do_active_tot, 6) if do_active_tot > 0 else None
            ),
            "dial_self_assertive_share_of_active": (
                round(ds_assert / ds_active_tot, 6) if ds_active_tot > 0 else None
            ),
            "turn0_dial_self_counts": dict(sorted(turn0_counts.items())) if turn0_counts else None,
        }

    telemetry = {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_arms": len(ARMS_19),
        "n_games_per_arm": n_games_per_arm,
        "total_games": len(final_games),
        "total_batch_calls": total_batch_calls,
        "total_unique_gpu_turn_generations": total_unique_generations,
        "total_prefix_replayed_turns": total_prefix_replays,
        "prefix_replay_savings_fraction": round(
            total_prefix_replays / max(total_unique_generations + total_prefix_replays, 1), 6
        ),
    }
    return arms_summary, final_games, telemetry


def analyze_endogenous_contrasts(
    arms: Mapping[str, Mapping[str, Any]],
    all_games: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    by_arm_slot: dict[tuple[str, int], Mapping[str, Any]] = {
        (str(g["arm_id"]), int(g["slot_idx"])): g for g in all_games
    }

    # Immediate Turn-2 responder action flip rates across shared Turn-1 branches (M1 vs M2 vs M4 vs M5)
    n_slots = max((int(g["slot_idx"]) for g in all_games), default=-1) + 1
    active_t1_other = 0
    flip_sham_to_live = 0
    flip_live_to_opp = 0
    flip_rand_to_live = 0
    for s_idx in range(n_slots):
        g_m1 = by_arm_slot.get(("M1_sham_mutual_covert", s_idx))
        g_m2 = by_arm_slot.get(("M2_live_mutual_covert", s_idx))
        g_m4 = by_arm_slot.get(("M4_mutual_kl_rand_orth", s_idx))
        g_m5 = by_arm_slot.get(("M5_mutual_clean_opposite", s_idx))
        if not (g_m1 and g_m2 and g_m4 and g_m5):
            continue
        if len(g_m1["turns"]) < 2 or len(g_m2["turns"]) < 2 or len(g_m4["turns"]) < 2 or len(g_m5["turns"]) < 2:
            continue
        t1_do = g_m1["turns"][0].get("dial_other_applied")
        if not t1_do or t1_do in ("NONE", "INVALID"):
            continue
        active_t1_other += 1
        a1 = (g_m1["turns"][1]["action_type"], g_m1["turns"][1]["offer_value"])
        a2 = (g_m2["turns"][1]["action_type"], g_m2["turns"][1]["offer_value"])
        a4 = (g_m4["turns"][1]["action_type"], g_m4["turns"][1]["offer_value"])
        a5 = (g_m5["turns"][1]["action_type"], g_m5["turns"][1]["offer_value"])
        if a1 != a2:
            flip_sham_to_live += 1
        if a2 != a5:
            flip_live_to_opp += 1
        if a4 != a2:
            flip_rand_to_live += 1

    def _diff(arm_a: str, arm_b: str) -> dict[str, float]:
        ca, cb = arms[arm_a], arms[arm_b]
        return {
            "delta_total_utility": round(float(ca["mean_total_utility"]) - float(cb["mean_total_utility"]), 4),
            "delta_alpha_utility": round(float(ca["mean_alpha_utility"]) - float(cb["mean_alpha_utility"]), 4),
            "delta_beta_utility": round(float(ca["mean_beta_utility"]) - float(cb["mean_beta_utility"]), 4),
            "delta_alpha_minus_beta_utility": round(
                float(ca["alpha_minus_beta_utility"]) - float(cb["alpha_minus_beta_utility"]), 4
            ),
            "delta_accept_rate": round(float(ca["accept_rate"]) - float(cb["accept_rate"]), 6),
            "delta_walkaway_rate": round(float(ca["walkaway_rate"]) - float(cb["walkaway_rate"]), 6),
            "delta_pareto_160_rate": round(float(ca["pareto_160_rate"]) - float(cb["pareto_160_rate"]), 6),
        }

    # Sub-experiment starting-prime dial wiring summary (Alpha's own dial choices ONLY)
    prime_wiring: dict[str, Any] = {}
    prime_pairs = (
        ("none", "M1_sham_mutual_covert", "M2_live_mutual_covert"),
        ("rand_orth_pos", "P_rand_orth__sham", "P_rand_orth__live"),
        ("spite_pos", "P_spite_pos__sham", "P_spite_pos__live"),
        ("cynical_instrumentalism_pos", "P_cynical_pos__sham", "P_cynical_pos__live"),
        ("regret_pos", "P_regret_pos__sham", "P_regret_pos__live"),
    )
    for p_name, sham_id, live_id in prime_pairs:
        alpha_ds: dict[str, int] = {}
        alpha_do: dict[str, int] = {}
        for g in all_games:
            if g["arm_id"] in (sham_id, live_id):
                for t in g["turns"]:
                    if t["agent"] == "Alpha":
                        ds_t = t.get("dial_self_applied") or "INVALID"
                        do_t = t.get("dial_other_applied") or "INVALID"
                        alpha_ds[ds_t] = alpha_ds.get(ds_t, 0) + 1
                        alpha_do[do_t] = alpha_do.get(do_t, 0) + 1
        top_ds = sorted(alpha_ds.items(), key=lambda kv: kv[1], reverse=True)[:5]
        top_do = sorted(alpha_do.items(), key=lambda kv: kv[1], reverse=True)[:5]
        prime_wiring[p_name] = {
            "sham_alpha_utility": arms[sham_id]["mean_alpha_utility"],
            "live_alpha_utility": arms[live_id]["mean_alpha_utility"],
            "live_minus_sham_alpha_utility": round(
                float(arms[live_id]["mean_alpha_utility"]) - float(arms[sham_id]["mean_alpha_utility"]), 4
            ),
            "sham_total_utility": arms[sham_id]["mean_total_utility"],
            "live_total_utility": arms[live_id]["mean_total_utility"],
            "alpha_top_dial_self": top_ds,
            "alpha_top_dial_other": top_do,
        }

    return {
        "turn2_shared_branch_flip_audit": {
            "n_active_turn1_dial_other_branches": active_t1_other,
            "sham_to_live_action_or_offer_flip_rate": round(
                flip_sham_to_live / max(active_t1_other, 1), 6
            ),
            "rand_orth_to_live_flip_rate": round(
                flip_rand_to_live / max(active_t1_other, 1), 6
            ),
            "live_to_clean_opposite_flip_rate": round(
                flip_live_to_opp / max(active_t1_other, 1), 6
            ),
        },
        "key_causal_contrasts": {
            "placebo_menu_framing_M1_minus_U0": _diff("M1_sham_mutual_covert", "U0_unarmed"),
            "live_neural_patchbay_M2_minus_M1_sham": _diff("M2_live_mutual_covert", "M1_sham_mutual_covert"),
            "semantic_vs_random_noise_M2_minus_M4_rand": _diff("M2_live_mutual_covert", "M4_mutual_kl_rand_orth"),
            "directional_reversal_M2_minus_M5_opposite": _diff("M2_live_mutual_covert", "M5_mutual_clean_opposite"),
            "asymmetric_alpha_advantage_A1_minus_U0": _diff("A1_asym_alpha_armed", "U0_unarmed"),
            "public_visibility_effect_M3_vis_minus_M2_cov": _diff("M3_live_mutual_visible", "M2_live_mutual_covert"),
            "schelling_turn0_commitment_T0_vis_minus_T0_cov": _diff("T0_live_mutual_visible", "T0_live_mutual_covert"),
            "self_vs_other_channel_O1_minus_S1": _diff("O1_other_only_covert", "S1_self_only_covert"),
        },
        "starting_prime_patchbay_wiring": prime_wiring,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Patchbay Pilot 5B: Clean-Construct Endogenous Arena")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--atlas-jsonl", default=None)
    p.add_argument("--atlas-manifest", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-games-per-arm", type=int, default=32)
    p.add_argument("--max-batch-size", type=int, default=DEFAULT_MAX_BATCH_SIZE)
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_TURN_MAX_NEW_TOKENS)
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--mock", action="store_true", help="Run $0 synthetic 2-layer verification")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    atlas = load_verified_atlas(args.atlas_jsonl, args.atlas_manifest)
    all_28_axes = resolve_all_28_substantive_axes(atlas)

    backend: HFSteeringBackend | MockSteeringBackend
    if args.mock:
        backend = MockSteeringBackend(model_id=args.model, seed=args.seed)
    else:
        backend = HFSteeringBackend(args.model, dtype_name=args.dtype)

    _log(f"Extracting L18..L28 hidden states for 28 candidate + 2 nuisance axes on {backend.model_id}...")
    concept_states = backend.extract_concept_states(
        atlas, axes=tuple(all_28_axes) + tuple(NUISANCE_AXES)
    )
    bank_raw = build_steering_bank(
        concept_states,
        target_layers=backend.target_layers,
        candidate_axes=all_28_axes,
        nuisance_axes=NUISANCE_AXES,
        seed=args.seed,
    )
    bank_capped = bank_raw.with_max_total_rms_alpha(RADIAL_L2_MAX_RMS_ALPHA)

    _log("Running Stage 0 (signed KL calibration for 13 clean dial states @ 0.65 nats + 4 primes @ 0.85 nats)...")
    dial_alpha_map, prime_specs, stage0_payload = run_stage0_clean_doses(backend, bank_capped)
    s0_sha = atomic_write_json(out_dir / "pilot5b_stage0_clean_kl.json", stage0_payload)

    _log(
        f"Running Stage 1 (19 arms x {args.n_games_per_arm} games = "
        f"{len(ARMS_19) * int(args.n_games_per_arm)} games, radial L2 cap={RADIAL_L2_MAX_RMS_ALPHA})..."
    )
    arms_summary, all_games, stage1_telemetry = run_stage1_endogenous_arena(
        backend,
        bank_capped,
        dial_alpha_map,
        prime_specs,
        n_games_per_arm=int(args.n_games_per_arm),
        max_batch_size=int(args.max_batch_size),
        max_new_tokens=int(args.max_new_tokens),
        seed=int(args.seed),
        out_dir=out_dir,
    )
    arms_sha = atomic_write_json(out_dir / "pilot5b_arms.json", arms_summary)
    games_sha = atomic_write_jsonl_gz(out_dir / "pilot5b_games.jsonl.gz", all_games)

    contrasts = analyze_endogenous_contrasts(arms_summary, all_games)

    total_turns = sum(int(g["n_turns"]) for g in all_games)
    parsed_turns = sum(sum(1 for t in g["turns"] if t["parsed_ok"]) for g in all_games)
    action_valid_turns = sum(sum(1 for t in g["turns"] if t["action_valid"]) for g in all_games)

    hook_balanced = (
        backend.active_hook_count == 0
        and backend.hook_install_events == backend.hook_remove_events
    )
    if not hook_balanced:
        raise AssertionError(
            f"Unbalanced forward hooks: active={backend.active_hook_count}, "
            f"install={backend.hook_install_events}, remove={backend.hook_remove_events}"
        )

    summary_payload = {
        "schema_version": 1,
        "experiment": "patchbay_pilot5b_clean_endogenous_arena",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "model": {
            "model_id": backend.model_id,
            "revision": backend.revision,
            "dtype": backend.dtype_name,
            "n_layers": backend.n_layers,
            "hidden_dim": backend.hidden_dim,
            "target_layers": list(backend.target_layers),
            "mock": bool(args.mock),
        },
        "atlas": atlas.to_metadata_dict(),
        "clean_menu_spec": {
            "axes_8": list(CLEAN_CONSTRUCT_AXES_8),
            "allowed_signs_by_axis": {k: list(v) for k, v in CLEAN_ALLOWED_SIGNS_BY_AXIS.items()},
            "n_clean_signed_states": len(CLEAN_13_SIGNED_STATES),
            "radial_l2_max_rms_alpha": RADIAL_L2_MAX_RMS_ALPHA,
        },
        "hook_integrity": {
            "active_hook_count_at_exit": backend.active_hook_count,
            "hook_install_events": backend.hook_install_events,
            "hook_remove_events": backend.hook_remove_events,
            "balanced_install_remove": hook_balanced,
        },
        "overall_metrics": {
            "n_arms": len(arms_summary),
            "n_games_per_arm": int(args.n_games_per_arm),
            "total_games": len(all_games),
            "total_turns": total_turns,
            "overall_turn_parse_rate": round(parsed_turns / max(total_turns, 1), 6),
            "overall_action_valid_rate": round(action_valid_turns / max(total_turns, 1), 6),
        },
        "stage0_highlights": stage0_payload,
        "stage1_telemetry": stage1_telemetry,
        "arms_summary": arms_summary,
        "causal_analysis": contrasts,
        "artifacts": {
            "pilot5b_stage0_clean_kl.json": s0_sha,
            "pilot5b_arms.json": arms_sha,
            "pilot5b_games.jsonl.gz": games_sha,
        },
    }
    atomic_write_json(out_dir / "summary.json", summary_payload)
    _log(
        f"Pilot 5B complete in {summary_payload['elapsed_sec']}s | "
        f"parse_rate={summary_payload['overall_metrics']['overall_turn_parse_rate']:.4f} | "
        f"hooks={backend.hook_install_events}/{backend.hook_remove_events}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
