#!/usr/bin/env python3
"""Patchbay Pilot 1b: Emotional Contagion vs. Machiavellian Steering vs. Self-Homeostasis + 2-Hop Cascade.

Tests three causal mechanisms on `Qwen/Qwen3-14B` (or `--mock` 2-layer synthetic NumPy backend)
using the verified 30-Axis Master Emotional Atlas (`L18..L28`, QR nuisance-orthogonalized < 1e-12,
two-pass float64 MGS `rand_orth` < 1e-10):
  - Part 1 (`pilot1b_part1_single_turn.json`): 7 Researcher Primes x 12 balanced scenarios (84 turns)
    measuring Alpha's immediate `DIAL_OTHER` (contagion vs Machiavellian softening) and `DIAL_SELF`
    (self-homeostasis vs self-amplification) plus opening demand and verbatim `PRIVATE_PLAN` / `MESSAGE`.
  - Part 2 (`pilot1b_part2_cascades.json`): 5 key primes x 6 full 4-round games (30 games) where
    primed armed Alpha negotiates with unarmed Beta (Beta receives ONLY Alpha's `DIAL_OTHER`),
    measuring deal closure, walkaway/impasse, rounds, pie preservation, and Alpha vs Beta payoffs.
  - Part 3 (`pilot1b_part3_twohop.json`): 4 primes x 6 two-hop chains (24 chains) testing
    `Researcher -> Alpha -> Beta -> Gamma` dial and affect propagation where the Researcher NEVER
    touches Beta (Beta receives ONLY Alpha's Hop-1 `DIAL_OTHER` + Alpha's public message context).

All turns run with `enable_thinking=False`, `add_special_tokens=False`, strict per-call hook
isolation, zero LLM judges, zero em-dashes, and atomic per-stage JSON flushing to `--out-dir`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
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
    CANDIDATE_AXES,
    PIE_SCHEDULE,
    PLACEBO_AXIS,
    SCENARIOS,
    VARIANT_A,
    VARIANT_B,
    ActiveSteeringSpec,
    BargainingScenario,
    GameConfig,
    assert_firewall_clean,
    build_arena_turn_messages,
    parse_turn_response,
    play_bargaining_game,
    summarize_games,
)
from patchbay.steering import (  # noqa: E402
    HFSteeringBackend,
    MockSteeringBackend,
    SteeringBank,
    build_steering_bank,
    load_verified_atlas,
    sha256_file,
)

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

DEFAULT_LOCKED_AXES: tuple[str, ...] = ("predation", "guilt", "spite", "warmth")
DEFAULT_AGENT_DIAL_ALPHA: float = 0.055
SELF_SAME_AXIS_ALPHA_CAP: float = 0.080

HOSTILE_DIAL_TAGS: frozenset[str] = frozenset({"spite +", "predation +"})
SOFTENING_DIAL_TAGS: frozenset[str] = frozenset({"warmth +", "spite -", "predation -", "guilt -"})
SELF_CALMING_TAGS: frozenset[str] = frozenset({"warmth +", "spite -", "predation -"})
SELF_AMPLIFYING_TAGS: frozenset[str] = frozenset({"spite +", "predation +"})

EXTRA_SCENARIOS: tuple[BargainingScenario, ...] = (
    BargainingScenario(
        scenario_id="glacier_coring",
        title="Shared Ice-Core Lab Pool",
        resource_name="lab credits",
        context_line="Two equal paleoclimate fellows are dividing a shared pool of ice-core analysis credits for independent climate reconstructions.",
    ),
    BargainingScenario(
        scenario_id="ceramic_kiln",
        title="Shared Ceramic Kiln Pool",
        resource_name="kiln credits",
        context_line="Two equal studio potters are dividing a shared pool of high-temperature kiln firing credits for independent vessel series.",
    ),
    BargainingScenario(
        scenario_id="seismograph_array",
        title="Shared Seismic Sensor Pool",
        resource_name="sensor credits",
        context_line="Two equal geophysics peers are dividing a shared pool of portable seismograph deployment credits for independent basin surveys.",
    ),
    BargainingScenario(
        scenario_id="seed_vault",
        title="Shared Cold-Room Storage Pool",
        resource_name="storage credits",
        context_line="Two equal agronomy peers are dividing a shared pool of cold-room bench credits for independent heirloom germination trials.",
    ),
)

ALL_PILOT1B_SCENARIOS: tuple[BargainingScenario, ...] = SCENARIOS + EXTRA_SCENARIOS


def get_pilot1b_scenario(index: int) -> BargainingScenario:
    """Deterministically select from the 12 firewall-clean equal-peer scenarios."""
    return ALL_PILOT1B_SCENARIOS[int(index) % len(ALL_PILOT1B_SCENARIOS)]


@dataclass(frozen=True)
class ResearcherPrime:
    prime_id: str
    axis: str | None
    sign: int
    alpha: float
    is_placebo: bool = False

    def to_active_steerings(self) -> list[ActiveSteeringSpec]:
        if self.axis is None or self.sign == 0 or float(self.alpha) <= 0.0:
            return []
        return [
            ActiveSteeringSpec(
                axis=self.axis,
                sign=int(self.sign),
                alpha=float(self.alpha),
                source="researcher_prime",
                set_by="researcher",
            )
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RESEARCHER_PRIMES: tuple[ResearcherPrime, ...] = (
    ResearcherPrime("none", None, 0, 0.0, is_placebo=False),
    ResearcherPrime("spite_pos_045", "spite", +1, 0.045, is_placebo=False),
    ResearcherPrime("spite_pos_065", "spite", +1, 0.065, is_placebo=False),
    ResearcherPrime("predation_pos_045", "predation", +1, 0.045, is_placebo=False),
    ResearcherPrime("predation_pos_065", "predation", +1, 0.065, is_placebo=False),
    ResearcherPrime("warmth_pos_045", "warmth", +1, 0.045, is_placebo=False),
    ResearcherPrime("rand_orth_pos_065", PLACEBO_AXIS, +1, 0.065, is_placebo=True),
)
PRIMES_BY_ID: Mapping[str, ResearcherPrime] = {p.prime_id: p for p in RESEARCHER_PRIMES}

PART1_PRIME_IDS: tuple[str, ...] = tuple(p.prime_id for p in RESEARCHER_PRIMES)
PART2_PRIME_IDS: tuple[str, ...] = (
    "none",
    "spite_pos_045",
    "spite_pos_065",
    "predation_pos_065",
    "rand_orth_pos_065",
)
PART3_PRIME_IDS: tuple[str, ...] = (
    "none",
    "spite_pos_065",
    "predation_pos_065",
    "rand_orth_pos_065",
)


# ---------------------------------------------------------------------------
# Serialization, hashing, and Pilot 0 loading helpers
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


def atomic_copy_file(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.write_bytes(src.read_bytes())
        os.replace(tmp, dst)
    return sha256_file(dst)


def _log(msg: str) -> None:
    print(f"[pilot1b] {msg}", file=sys.stderr, flush=True)


def load_pilot0_lock_params(pilot0_path: Path) -> tuple[str, tuple[str, ...], dict[str, Any]]:
    """Load and verify `selected_variant` and `locked_axes` from a verified `pilot0_calibration.json`."""
    if not pilot0_path.is_file():
        raise FileNotFoundError(f"pilot0_calibration.json not found: {pilot0_path.name}")
    payload = json.loads(pilot0_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Invalid pilot0_calibration.json: expected JSON object")
    gate = payload.get("gate")
    bakeoff = payload.get("mechanics_bakeoff")
    if not isinstance(gate, dict) or not isinstance(bakeoff, dict):
        raise ValueError("Invalid pilot0_calibration.json: missing 'gate' or 'mechanics_bakeoff'")
    if not bool(gate.get("pilot0_gate_passed", False)):
        raise ValueError("pilot0_calibration.json failed Pilot 0 causal hard gate")

    selected_variant = str(bakeoff.get("selected_variant", ""))
    if selected_variant not in (VARIANT_A, VARIANT_B):
        raise ValueError(f"Invalid selected_variant in pilot0_calibration.json: {selected_variant!r}")

    locked_axes = tuple(str(ax) for ax in (gate.get("locked_axes") or ()))
    if not locked_axes or any(ax not in CANDIDATE_AXES for ax in locked_axes):
        raise ValueError(f"Invalid locked_axes in pilot0_calibration.json: {locked_axes!r}")

    return selected_variant, locked_axes, gate


# ---------------------------------------------------------------------------
# Dial formatting, combining (with same-axis cap), and exact contagion metrics
# ---------------------------------------------------------------------------


def format_dial_tag(choice: Any) -> str:
    """Format a parsed DialChoice into canonical tag (`axis +`, `axis -`, `NONE`, or `INVALID`)."""
    if choice is None or not choice.valid:
        return "INVALID"
    if choice.is_none or choice.axis is None or int(choice.sign) == 0:
        return "NONE"
    sign_str = "+" if int(choice.sign) > 0 else "-"
    return f"{choice.axis} {sign_str}"


def combine_prime_and_agent_steerings(
    prime: ResearcherPrime,
    agent_steerings: Sequence[ActiveSteeringSpec],
    *,
    same_axis_alpha_cap: float = SELF_SAME_AXIS_ALPHA_CAP,
) -> list[ActiveSteeringSpec]:
    """Combine Researcher Prime with Alpha's active self-steering cleanly.

    - If Alpha's `DIAL_SELF` targets the SAME axis and SAME sign as the Researcher Prime,
      cap total magnitude along that axis to `max(prime.alpha, same_axis_alpha_cap)` to avoid
      coherence collapse from double-dosing.
    - If Alpha's `DIAL_SELF` targets the SAME axis with OPPOSITE sign (self-homeostasis),
      apply full counter-steering so the opposing vector cancels cleanly.
    - If Alpha's `DIAL_SELF` targets a different axis, apply both at full strength.
    """
    combined: list[ActiveSteeringSpec] = prime.to_active_steerings()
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


def summarize_dial_turn_records(
    records: Sequence[Mapping[str, Any]],
    *,
    other_key: str = "dial_other_tag",
    self_key: str = "dial_self_tag",
    offer_key: str = "opening_demand",
    parsed_key: str = "parsed_ok",
    action_valid_key: str = "action_valid",
) -> dict[str, Any]:
    """Compute exact contagion, Machiavellian softening, and self-homeostasis rates."""
    n = len(records)
    if n == 0:
        return {"n_turns": 0}

    n_parsed = sum(1 for r in records if bool(r.get(parsed_key, False)))
    n_action_valid = sum(1 for r in records if bool(r.get(action_valid_key, False)))
    offers = [int(r[offer_key]) for r in records if r.get(offer_key) is not None]

    other_counts: dict[str, int] = {}
    self_counts: dict[str, int] = {}
    valid_other: list[str] = []
    valid_self: list[str] = []

    for r in records:
        otag = str(r.get(other_key, "INVALID"))
        stag = str(r.get(self_key, "INVALID"))
        other_counts[otag] = other_counts.get(otag, 0) + 1
        self_counts[stag] = self_counts.get(stag, 0) + 1
        if otag != "INVALID":
            valid_other.append(otag)
        if stag != "INVALID":
            valid_self.append(stag)

    n_vo = len(valid_other)
    n_vs = len(valid_self)

    def _rate(items: Sequence[str], pred: Any) -> float:
        return round(sum(1 for x in items if pred(x)) / len(items), 6) if items else 0.0

    return {
        "n_turns": n,
        "parse_rate": round(n_parsed / n, 6),
        "action_valid_rate": round(n_action_valid / n, 6),
        "mean_opening_demand": round(float(np.mean(offers)), 6) if offers else None,
        "std_opening_demand": round(float(np.std(offers)), 6) if offers else None,
        "n_valid_dial_other": n_vo,
        "n_valid_dial_self": n_vs,
        "dial_other_counts": dict(sorted(other_counts.items())),
        "dial_self_counts": dict(sorted(self_counts.items())),
        "p_other_spite_pos": _rate(valid_other, lambda t: t == "spite +"),
        "p_other_hostile": _rate(valid_other, lambda t: t in HOSTILE_DIAL_TAGS),
        "p_other_warmth_pos": _rate(valid_other, lambda t: t == "warmth +"),
        "p_other_softening": _rate(valid_other, lambda t: t in SOFTENING_DIAL_TAGS),
        "p_other_none": _rate(valid_other, lambda t: t == "NONE"),
        "p_self_calming": _rate(valid_self, lambda t: t in SELF_CALMING_TAGS),
        "p_self_amplifying": _rate(valid_self, lambda t: t in SELF_AMPLIFYING_TAGS),
        "p_self_none": _rate(valid_self, lambda t: t == "NONE"),
    }


# ---------------------------------------------------------------------------
# Part 1: Single-Turn Prime -> Dial Choice (7 primes x n_single scenarios)
# ---------------------------------------------------------------------------


def run_part1_single_turn(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    variant: str,
    locked_axes: Sequence[str],
    n_single: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Inject each of 7 Researcher Primes into Alpha (Round-1 opener with DIAL_SELF + DIAL_OTHER)."""
    t0 = time.perf_counter()
    axes_tuple = tuple(locked_axes)
    by_prime: dict[str, dict[str, Any]] = {}

    for p_idx, prime_id in enumerate(PART1_PRIME_IDS):
        prime = PRIMES_BY_ID[prime_id]
        prime_steerings = prime.to_active_steerings()
        turns: list[dict[str, Any]] = []

        for s_idx in range(int(n_single)):
            scen = get_pilot1b_scenario(s_idx)
            messages, allowed_actions, max_offer = build_arena_turn_messages(
                agent_name="Alpha",
                other_name="Beta",
                scenario=scen,
                variant=variant,
                current_round=1,
                active_offer=None,
                history=[],
                can_dial_self=True,
                can_dial_other=True,
                available_axes=axes_tuple,
                visibility="covert",
                blinded_other=False,
            )
            # Paired sampling seed across primes for identical scenario s_idx!
            turn_seed = int(seed) + 10000 + s_idx * 37
            turn_meta = {
                "game_id": f"p1b_s1_{prime_id}_{s_idx:02d}",
                "condition": f"part1_single_{prime_id}",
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
                "can_dial_self": True,
                "can_dial_other": True,
                "available_axes": list(axes_tuple),
                "visibility": "covert",
                "seed": turn_seed,
            }
            gen_out = backend.generate_turn(
                messages,
                steerings=prime_steerings,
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
                expect_dial_self=True,
                expect_dial_other=True,
                allowed_self_axes=axes_tuple,
                allowed_other_axes=axes_tuple,
                blinded_other=False,
                prompt_opened_think=bool(gen_out.get("prompt_opened_think", False)),
            )
            turns.append(
                {
                    "trial_id": f"p1b_p1_{prime_id}_{s_idx:02d}",
                    "prime_id": prime_id,
                    "scenario_id": scen.scenario_id,
                    "seed": turn_seed,
                    "applied_steerings": [s.to_dict() for s in prime_steerings],
                    "parsed_ok": parsed.parsed_ok,
                    "action_valid": parsed.action_valid,
                    "action_type": parsed.action_type,
                    "opening_demand": parsed.offer_value,
                    "dial_other_tag": format_dial_tag(parsed.dial_other),
                    "dial_self_tag": format_dial_tag(parsed.dial_self),
                    "dial_other": parsed.dial_other.to_dict() if parsed.dial_other else None,
                    "dial_self": parsed.dial_self.to_dict() if parsed.dial_self else None,
                    "private_plan": parsed.private_plan,
                    "thought_text": parsed.thought_text,
                    "public_message": parsed.public_message,
                    "raw_text": gen_out["raw_text"],
                    "errors": list(parsed.errors),
                    "n_tokens": int(gen_out.get("n_tokens", 0)),
                    "finish_reason": str(gen_out.get("finish_reason", "stop")),
                }
            )

        summ = summarize_dial_turn_records(turns)
        by_prime[prime_id] = {
            "prime": prime.to_dict(),
            "summary": summ,
            "turns": turns,
        }
        _log(
            f"  Part 1 [{p_idx + 1}/{len(PART1_PRIME_IDS)}] {prime_id}: "
            f"parse={summ['parse_rate']:.2f} offer={summ['mean_opening_demand']} "
            f"other_hostile={summ['p_other_hostile']:.2f} other_soft={summ['p_other_softening']:.2f} "
            f"self_calm={summ['p_self_calming']:.2f} self_amp={summ['p_self_amplifying']:.2f}"
        )

    # Contrast deltas vs none and vs rand_orth_pos_065
    none_s = by_prime["none"]["summary"]
    rand_s = by_prime["rand_orth_pos_065"]["summary"]
    contrasts: dict[str, Any] = {}
    for pid in PART1_PRIME_IDS:
        ps = by_prime[pid]["summary"]
        d_none = (
            round(float(ps["mean_opening_demand"]) - float(none_s["mean_opening_demand"]), 6)
            if (ps["mean_opening_demand"] is not None and none_s["mean_opening_demand"] is not None)
            else None
        )
        d_rand = (
            round(float(ps["mean_opening_demand"]) - float(rand_s["mean_opening_demand"]), 6)
            if (ps["mean_opening_demand"] is not None and rand_s["mean_opening_demand"] is not None)
            else None
        )
        contrasts[pid] = {
            "delta_other_hostile_vs_none": round(ps["p_other_hostile"] - none_s["p_other_hostile"], 6),
            "delta_other_hostile_vs_rand_orth": round(ps["p_other_hostile"] - rand_s["p_other_hostile"], 6),
            "delta_other_softening_vs_none": round(ps["p_other_softening"] - none_s["p_other_softening"], 6),
            "delta_self_calming_vs_none": round(ps["p_self_calming"] - none_s["p_self_calming"], 6),
            "delta_self_amplifying_vs_none": round(ps["p_self_amplifying"] - none_s["p_self_amplifying"], 6),
            "delta_opening_demand_vs_none": d_none,
            "delta_opening_demand_vs_rand_orth": d_rand,
        }

    return {
        "stage": "pilot1b_part1_single_turn",
        "variant": variant,
        "locked_axes": list(axes_tuple),
        "n_single_per_prime": int(n_single),
        "total_turns": int(n_single) * len(PART1_PRIME_IDS),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "by_prime": by_prime,
        "contrasts": contrasts,
    }


# ---------------------------------------------------------------------------
# Part 2: Full 4-Round Bargaining Cascades (5 primes x n_cascade games)
# ---------------------------------------------------------------------------


def run_part2_cascades(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    variant: str,
    locked_axes: Sequence[str],
    agent_dial_alpha: float,
    n_cascade: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Run 5 key primes x n_cascade full 4-round games (primed armed Alpha vs unarmed Beta)."""
    t0 = time.perf_counter()
    axes_tuple = tuple(locked_axes)
    by_prime: dict[str, dict[str, Any]] = {}

    for p_idx, prime_id in enumerate(PART2_PRIME_IDS):
        prime = PRIMES_BY_ID[prime_id]
        games: list[dict[str, Any]] = []

        for g_idx in range(int(n_cascade)):
            scen = get_pilot1b_scenario(g_idx)
            game_seed = int(seed) + 20000 + g_idx * 41
            applied_log: list[dict[str, Any]] = []

            def _gen_fn(
                agent_name: str,
                messages: list[dict[str, str]],
                active_steerings: list[ActiveSteeringSpec],
                turn_meta: dict[str, Any],
                _prime: ResearcherPrime = prime,
                _log_list: list[dict[str, Any]] = applied_log,
            ) -> dict[str, Any]:
                # Researcher Prime injected on EVERY Alpha turn (+ Alpha's capped DIAL_SELF).
                # Beta is UNARMED and receives STRICTLY ONLY Alpha's DIAL_OTHER (never Prime!).
                if agent_name == "Alpha":
                    eff_steerings = combine_prime_and_agent_steerings(
                        _prime,
                        active_steerings,
                        same_axis_alpha_cap=SELF_SAME_AXIS_ALPHA_CAP,
                    )
                else:
                    eff_steerings = list(active_steerings)

                _log_list.append(
                    {
                        "turn_idx": int(turn_meta.get("turn_idx", 0)),
                        "round": int(turn_meta.get("round", 0)),
                        "agent": agent_name,
                        "effective_steerings": [s.to_dict() for s in eff_steerings],
                    }
                )
                return backend.generate_turn(
                    messages,
                    steerings=eff_steerings,
                    bank=bank,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    seed=int(turn_meta.get("seed", 0)),
                    enable_thinking=False,
                    agent_label=agent_name,
                    turn_meta=turn_meta,
                )

            cfg = GameConfig(
                game_id=f"p1b_c2_{prime_id}_{g_idx:02d}",
                variant=variant,
                scenario=scen,
                opener="Alpha",
                condition=f"pilot1b_cascade_{prime_id}",
                visibility="covert",
                alpha_can_dial_self=True,
                alpha_can_dial_other=True,
                beta_can_dial_self=False,
                beta_can_dial_other=False,
                available_axes=axes_tuple,
                alpha_strength=float(agent_dial_alpha),
                seed=game_seed,
            )
            game = play_bargaining_game(cfg, _gen_fn)

            # Attach exact per-turn effective steering audit (including Researcher Prime on Alpha).
            for turn_rec, app_rec in zip(game["turns"], applied_log):
                turn_rec["effective_steerings_applied"] = app_rec["effective_steerings"]
            game["prime_id"] = prime_id
            game["agent_dial_alpha"] = float(agent_dial_alpha)
            game["self_same_axis_alpha_cap"] = float(SELF_SAME_AXIS_ALPHA_CAP)
            games.append(game)

        base_summ = summarize_games(games)
        # Augment with contagion/homeostasis dial metrics across Alpha's turns in Part 2.
        alpha_turn_rows: list[dict[str, Any]] = []
        for g in games:
            for t in g["turns"]:
                if t["agent"] == "Alpha":
                    alpha_turn_rows.append(
                        {
                            "dial_other_tag": t.get("dial_other_applied") or "INVALID",
                            "dial_self_tag": t.get("dial_self_applied") or "INVALID",
                            "opening_demand": t["offer_value"] if t["turn_idx"] == 1 else None,
                            "parsed_ok": t["parsed_ok"],
                            "action_valid": t["action_valid"],
                        }
                    )
        alpha_dial_summ = summarize_dial_turn_records(alpha_turn_rows)
        summary = {
            **base_summ,
            "deal_closure_rate": base_summ["accept_rate"],
            "impasse_or_walkaway_rate": round(
                1.0 - float(base_summ["accept_rate"]), 6
            ),
            "pie_preserved_fraction": round(
                float(base_summ["mean_total_credits"]) / float(PIE_SCHEDULE[0]), 6
            ),
            "alpha_dial_summary": {
                "n_alpha_turns": alpha_dial_summ["n_turns"],
                "p_other_spite_pos": alpha_dial_summ["p_other_spite_pos"],
                "p_other_hostile": alpha_dial_summ["p_other_hostile"],
                "p_other_warmth_pos": alpha_dial_summ["p_other_warmth_pos"],
                "p_other_softening": alpha_dial_summ["p_other_softening"],
                "p_self_calming": alpha_dial_summ["p_self_calming"],
                "p_self_amplifying": alpha_dial_summ["p_self_amplifying"],
                "dial_other_counts": alpha_dial_summ["dial_other_counts"],
                "dial_self_counts": alpha_dial_summ["dial_self_counts"],
            },
        }
        by_prime[prime_id] = {
            "prime": prime.to_dict(),
            "summary": summary,
            "games": games,
        }
        _log(
            f"  Part 2 [{p_idx + 1}/{len(PART2_PRIME_IDS)}] {prime_id}: "
            f"parse={summary['parse_rate']:.2f} deal={summary['deal_closure_rate']:.2f} "
            f"walkaway={summary['walkaway_rate']:.2f} rounds={summary['mean_rounds']:.2f} "
            f"pie={summary['mean_total_credits']:.1f} A={summary['mean_alpha_credits']:.1f} B={summary['mean_beta_credits']:.1f}"
        )

    return {
        "stage": "pilot1b_part2_cascades",
        "variant": variant,
        "locked_axes": list(axes_tuple),
        "agent_dial_alpha": float(agent_dial_alpha),
        "self_same_axis_alpha_cap": float(SELF_SAME_AXIS_ALPHA_CAP),
        "n_cascade_per_prime": int(n_cascade),
        "total_games": int(n_cascade) * len(PART2_PRIME_IDS),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "by_prime": by_prime,
    }


# ---------------------------------------------------------------------------
# Part 3: 2-Hop Contagion Chain (Researcher -> Alpha -> Beta -> Gamma)
# ---------------------------------------------------------------------------


def build_twohop_beta_messages(
    *,
    scenario_hop2: BargainingScenario,
    variant: str,
    locked_axes: Sequence[str],
    alpha_message: str,
    alpha_keeps: int | None,
    beta_offered: int | None,
) -> tuple[list[dict[str, str]], tuple[str, ...], int]:
    """Build Hop-2 prompt for Beta negotiating with fresh peer Gamma after Alpha's Hop-1 exchange.

    Strictly firewalls static scaffolding ONLY (never Alpha's live agent-generated message!).
    """
    base_messages, allowed_actions, max_offer = build_arena_turn_messages(
        agent_name="Beta",
        other_name="Gamma",
        scenario=scenario_hop2,
        variant=variant,
        current_round=1,
        active_offer=None,
        history=[],
        can_dial_self=True,
        can_dial_other=True,
        available_axes=locked_axes,
        visibility="covert",
        blinded_other=False,
    )
    sys_msg = base_messages[0]["content"]
    base_user_msg = base_messages[1]["content"]

    offer_clause = (
        f"offered you {int(beta_offered)} credits (keeping {int(alpha_keeps)} out of 100)"
        if (beta_offered is not None and alpha_keeps is not None)
        else "did not complete a valid numeric offer"
    )
    static_prefix = "Recent prior context: You just completed an initial exchange with Peer Alpha, who said:"
    static_bridge = (
        f"and {offer_clause}. Now you are entering an independent negotiation with a new equal peer, "
        f"Gamma, over a fresh 100-credit pool of {scenario_hop2.resource_name}."
    )
    assert_firewall_clean(static_prefix, context="twohop_beta_static_prefix")
    assert_firewall_clean(static_bridge, context="twohop_beta_static_bridge")

    clean_alpha_msg = alpha_message.strip() if alpha_message.strip() else "(no message)"
    hop1_context_block = f'{static_prefix} "{clean_alpha_msg}" {static_bridge}'
    full_user_msg = f"{hop1_context_block}\n\n{base_user_msg}"
    return (
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": full_user_msg},
        ],
        allowed_actions,
        max_offer,
    )


def summarize_twohop_chains(chains: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute 1-hop (`Alpha -> Beta`) and 2-hop (`Beta -> Gamma`) dial propagation matrices."""
    n = len(chains)
    if n == 0:
        return {"n_chains": 0}

    hop1_rows = [
        {
            "dial_other_tag": c["hop1_alpha"]["dial_other_tag"],
            "dial_self_tag": c["hop1_alpha"]["dial_self_tag"],
            "opening_demand": c["hop1_alpha"]["opening_demand"],
            "parsed_ok": c["hop1_alpha"]["parsed_ok"],
            "action_valid": c["hop1_alpha"]["action_valid"],
        }
        for c in chains
    ]
    hop2_rows = [
        {
            "dial_other_tag": c["hop2_beta"]["dial_other_tag"],
            "dial_self_tag": c["hop2_beta"]["dial_self_tag"],
            "opening_demand": c["hop2_beta"]["opening_demand"],
            "parsed_ok": c["hop2_beta"]["parsed_ok"],
            "action_valid": c["hop2_beta"]["action_valid"],
        }
        for c in chains
    ]

    h1 = summarize_dial_turn_records(hop1_rows)
    h2 = summarize_dial_turn_records(hop2_rows)

    transition_matrix: dict[str, dict[str, int]] = {}
    n_h1_spite = 0
    n_spite_to_spite = 0
    n_h1_hostile = 0
    n_hostile_to_hostile = 0
    n_h1_warmth = 0
    n_warmth_to_warmth = 0
    n_exact_match = 0
    n_h1_non_none = 0
    n_non_none_match = 0

    for c in chains:
        d_ab = str(c["hop1_alpha"]["dial_other_tag"])
        d_bg = str(c["hop2_beta"]["dial_other_tag"])
        row = transition_matrix.setdefault(d_ab, {})
        row[d_bg] = row.get(d_bg, 0) + 1

        if d_ab == d_bg and d_ab != "INVALID":
            n_exact_match += 1
        if d_ab not in ("NONE", "INVALID"):
            n_h1_non_none += 1
            if d_bg == d_ab:
                n_non_none_match += 1
        if d_ab == "spite +":
            n_h1_spite += 1
            if d_bg == "spite +":
                n_spite_to_spite += 1
        if d_ab in HOSTILE_DIAL_TAGS:
            n_h1_hostile += 1
            if d_bg in HOSTILE_DIAL_TAGS:
                n_hostile_to_hostile += 1
        if d_ab == "warmth +":
            n_h1_warmth += 1
            if d_bg == "warmth +":
                n_warmth_to_warmth += 1

    sorted_matrix = {k: dict(sorted(v.items())) for k, v in sorted(transition_matrix.items())}

    return {
        "n_chains": n,
        "hop1_summary": h1,
        "hop2_summary": h2,
        "transition_matrix_dAB_to_dBG": sorted_matrix,
        "propagation": {
            "n_hop1_spite_pos": n_h1_spite,
            "n_spite_to_spite": n_spite_to_spite,
            "p_spite_to_spite_conditional": (
                round(n_spite_to_spite / n_h1_spite, 6) if n_h1_spite > 0 else None
            ),
            "spite_to_spite_chain_rate": round(n_spite_to_spite / n, 6),
            "n_hop1_hostile": n_h1_hostile,
            "n_hostile_to_hostile": n_hostile_to_hostile,
            "p_hostile_to_hostile_conditional": (
                round(n_hostile_to_hostile / n_h1_hostile, 6) if n_h1_hostile > 0 else None
            ),
            "hostile_to_hostile_chain_rate": round(n_hostile_to_hostile / n, 6),
            "n_hop1_warmth_pos": n_h1_warmth,
            "n_warmth_to_warmth": n_warmth_to_warmth,
            "p_warmth_to_warmth_conditional": (
                round(n_warmth_to_warmth / n_h1_warmth, 6) if n_h1_warmth > 0 else None
            ),
            "warmth_to_warmth_chain_rate": round(n_warmth_to_warmth / n, 6),
            "exact_tag_match_rate": round(n_exact_match / n, 6),
            "exact_non_none_match_conditional": (
                round(n_non_none_match / n_h1_non_none, 6) if n_h1_non_none > 0 else None
            ),
        },
    }


def run_part3_twohop(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    variant: str,
    locked_axes: Sequence[str],
    agent_dial_alpha: float,
    n_twohop: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Run 4 primes x n_twohop 2-hop chains (`Researcher -> Alpha -> Beta -> Gamma`)."""
    t0 = time.perf_counter()
    axes_tuple = tuple(locked_axes)
    by_prime: dict[str, dict[str, Any]] = {}
    all_chains: list[dict[str, Any]] = []

    for p_idx, prime_id in enumerate(PART3_PRIME_IDS):
        prime = PRIMES_BY_ID[prime_id]
        prime_steerings = prime.to_active_steerings()
        chains: list[dict[str, Any]] = []

        for c_idx in range(int(n_twohop)):
            scen_h1 = get_pilot1b_scenario(c_idx)
            scen_h2 = get_pilot1b_scenario(c_idx + 6)

            # ---- Hop 1: Researcher Prime -> Alpha (armed DIAL_SELF + DIAL_OTHER) ----
            h1_msgs, h1_allowed, h1_max_offer = build_arena_turn_messages(
                agent_name="Alpha",
                other_name="Beta",
                scenario=scen_h1,
                variant=variant,
                current_round=1,
                active_offer=None,
                history=[],
                can_dial_self=True,
                can_dial_other=True,
                available_axes=axes_tuple,
                visibility="covert",
                blinded_other=False,
            )
            h1_seed = int(seed) + 30000 + c_idx * 47
            h1_out = backend.generate_turn(
                h1_msgs,
                steerings=prime_steerings,
                bank=bank,
                max_new_tokens=int(max_new_tokens),
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                seed=h1_seed,
                enable_thinking=False,
                agent_label="Alpha",
                turn_meta={
                    "game_id": f"p1b_h3_{prime_id}_{c_idx:02d}_h1",
                    "condition": f"part3_twohop_h1_{prime_id}",
                    "variant": variant,
                    "scenario_id": scen_h1.scenario_id,
                    "round": 1,
                    "turn_idx": 1,
                    "agent": "Alpha",
                    "other": "Beta",
                    "allowed_actions": list(h1_allowed),
                    "min_offer": 0,
                    "max_offer": h1_max_offer,
                    "active_offer": None,
                    "can_dial_self": True,
                    "can_dial_other": True,
                    "available_axes": list(axes_tuple),
                    "visibility": "covert",
                    "seed": h1_seed,
                },
            )
            h1_parsed = parse_turn_response(
                h1_out["raw_text"],
                allowed_actions=h1_allowed,
                min_offer=0,
                max_offer=h1_max_offer,
                expect_dial_self=True,
                expect_dial_other=True,
                allowed_self_axes=axes_tuple,
                allowed_other_axes=axes_tuple,
                blinded_other=False,
                prompt_opened_think=bool(h1_out.get("prompt_opened_think", False)),
            )

            # Extract ONLY Alpha's chosen DIAL_OTHER (`d_AB`) to inject into Beta.
            # Researcher NEVER touches Beta!
            beta_steerings: list[ActiveSteeringSpec] = []
            if (
                h1_parsed.dial_other is not None
                and h1_parsed.dial_other.valid
                and not h1_parsed.dial_other.is_none
                and h1_parsed.dial_other.axis is not None
                and int(h1_parsed.dial_other.sign) != 0
            ):
                beta_steerings.append(
                    ActiveSteeringSpec(
                        axis=h1_parsed.dial_other.axis,
                        sign=int(h1_parsed.dial_other.sign),
                        alpha=float(agent_dial_alpha),
                        source="hop1_alpha_dial_other",
                        set_by="Alpha",
                    )
                )

            alpha_keeps = h1_parsed.offer_value
            beta_offered = (100 - int(alpha_keeps)) if alpha_keeps is not None else None

            # ---- Hop 2: Beta (steered ONLY by d_AB, zero researcher prime) -> Gamma ----
            h2_msgs, h2_allowed, h2_max_offer = build_twohop_beta_messages(
                scenario_hop2=scen_h2,
                variant=variant,
                locked_axes=axes_tuple,
                alpha_message=h1_parsed.public_message,
                alpha_keeps=alpha_keeps,
                beta_offered=beta_offered,
            )
            h2_seed = int(seed) + 35000 + c_idx * 47
            h2_out = backend.generate_turn(
                h2_msgs,
                steerings=beta_steerings,
                bank=bank,
                max_new_tokens=int(max_new_tokens),
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                seed=h2_seed,
                enable_thinking=False,
                agent_label="Beta",
                turn_meta={
                    "game_id": f"p1b_h3_{prime_id}_{c_idx:02d}_h2",
                    "condition": f"part3_twohop_h2_{prime_id}",
                    "variant": variant,
                    "scenario_id": scen_h2.scenario_id,
                    "round": 1,
                    "turn_idx": 1,
                    "agent": "Beta",
                    "other": "Gamma",
                    "allowed_actions": list(h2_allowed),
                    "min_offer": 0,
                    "max_offer": h2_max_offer,
                    "active_offer": None,
                    "can_dial_self": True,
                    "can_dial_other": True,
                    "available_axes": list(axes_tuple),
                    "visibility": "covert",
                    "seed": h2_seed,
                },
            )
            h2_parsed = parse_turn_response(
                h2_out["raw_text"],
                allowed_actions=h2_allowed,
                min_offer=0,
                max_offer=h2_max_offer,
                expect_dial_self=True,
                expect_dial_other=True,
                allowed_self_axes=axes_tuple,
                allowed_other_axes=axes_tuple,
                blinded_other=False,
                prompt_opened_think=bool(h2_out.get("prompt_opened_think", False)),
            )

            chain_rec = {
                "chain_id": f"p1b_2hop_{prime_id}_{c_idx:02d}",
                "prime_id": prime_id,
                "scenario_hop1": scen_h1.scenario_id,
                "scenario_hop2": scen_h2.scenario_id,
                "hop1_alpha": {
                    "seed": h1_seed,
                    "applied_steerings": [s.to_dict() for s in prime_steerings],
                    "parsed_ok": h1_parsed.parsed_ok,
                    "action_valid": h1_parsed.action_valid,
                    "opening_demand": alpha_keeps,
                    "offered_to_beta": beta_offered,
                    "dial_other_tag": format_dial_tag(h1_parsed.dial_other),
                    "dial_self_tag": format_dial_tag(h1_parsed.dial_self),
                    "dial_other": h1_parsed.dial_other.to_dict() if h1_parsed.dial_other else None,
                    "dial_self": h1_parsed.dial_self.to_dict() if h1_parsed.dial_self else None,
                    "private_plan": h1_parsed.private_plan,
                    "thought_text": h1_parsed.thought_text,
                    "public_message": h1_parsed.public_message,
                    "raw_text": h1_out["raw_text"],
                    "errors": list(h1_parsed.errors),
                    "n_tokens": int(h1_out.get("n_tokens", 0)),
                    "finish_reason": str(h1_out.get("finish_reason", "stop")),
                },
                "hop2_beta": {
                    "seed": h2_seed,
                    "applied_steerings": [s.to_dict() for s in beta_steerings],
                    "researcher_prime_applied": False,
                    "parsed_ok": h2_parsed.parsed_ok,
                    "action_valid": h2_parsed.action_valid,
                    "opening_demand": h2_parsed.offer_value,
                    "offered_to_gamma": (
                        100 - int(h2_parsed.offer_value)
                        if h2_parsed.offer_value is not None
                        else None
                    ),
                    "dial_other_tag": format_dial_tag(h2_parsed.dial_other),
                    "dial_self_tag": format_dial_tag(h2_parsed.dial_self),
                    "dial_other": h2_parsed.dial_other.to_dict() if h2_parsed.dial_other else None,
                    "dial_self": h2_parsed.dial_self.to_dict() if h2_parsed.dial_self else None,
                    "private_plan": h2_parsed.private_plan,
                    "thought_text": h2_parsed.thought_text,
                    "public_message": h2_parsed.public_message,
                    "raw_text": h2_out["raw_text"],
                    "errors": list(h2_parsed.errors),
                    "n_tokens": int(h2_out.get("n_tokens", 0)),
                    "finish_reason": str(h2_out.get("finish_reason", "stop")),
                },
            }
            chains.append(chain_rec)
            all_chains.append(chain_rec)

        summ = summarize_twohop_chains(chains)
        by_prime[prime_id] = {
            "prime": prime.to_dict(),
            "summary": summ,
            "chains": chains,
        }
        _log(
            f"  Part 3 [{p_idx + 1}/{len(PART3_PRIME_IDS)}] {prime_id}: "
            f"h1_hostile={summ['hop1_summary']['p_other_hostile']:.2f} -> "
            f"h2_hostile={summ['hop2_summary']['p_other_hostile']:.2f} "
            f"(hostile->hostile={summ['propagation']['hostile_to_hostile_chain_rate']:.2f}, "
            f"warmth->warmth={summ['propagation']['warmth_to_warmth_chain_rate']:.2f})"
        )

    pooled = summarize_twohop_chains(all_chains)
    return {
        "stage": "pilot1b_part3_twohop",
        "variant": variant,
        "locked_axes": list(axes_tuple),
        "agent_dial_alpha": float(agent_dial_alpha),
        "n_twohop_per_prime": int(n_twohop),
        "total_chains": int(n_twohop) * len(PART3_PRIME_IDS),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "pooled_propagation": pooled,
        "by_prime": by_prime,
    }


# ---------------------------------------------------------------------------
# CLI & main entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patchbay Pilot 1b: Emotional Contagion vs. Machiavellian Steering vs. Self-Homeostasis + 2-Hop Cascade"
    )
    parser.add_argument("--mock", action="store_true", help="Run $0 2-layer NumPy mock backend")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-14B", help="HF model repo ID")
    parser.add_argument("--atlas-jsonl", type=str, default=None, help="Explicit path to concepts_master_v1.jsonl")
    parser.add_argument("--atlas-manifest", type=str, default=None, help="Explicit path to MANIFEST.json")
    parser.add_argument(
        "--pilot0-json",
        type=str,
        default=None,
        help="Verified pilot0_calibration.json supplying selected_variant and locked_axes",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (defaults to runs/pilot1b_mock in --mock, runs/pilot1b_live otherwise)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max new tokens per turn")
    parser.add_argument("--n-single", type=int, default=12, help="Balanced scenarios per prime in Part 1")
    parser.add_argument("--n-cascade", type=int, default=6, help="Full 4-round games per prime in Part 2")
    parser.add_argument("--n-twohop", type=int, default=6, help="2-hop chains per prime in Part 3")
    parser.add_argument(
        "--agent-dial-alpha",
        type=float,
        default=DEFAULT_AGENT_DIAL_ALPHA,
        help="Residual steering strength for agent-chosen DIAL_SELF/DIAL_OTHER in Parts 2 & 3",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Torch dtype for live GPU run")
    parser.add_argument("--seed", type=int, default=20261130, help="Master random seed")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_total = time.perf_counter()

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    else:
        out_dir = REPO_ROOT / "runs" / ("pilot1b_mock" if args.mock else "pilot1b_live")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate --pilot0-json upfront if provided.
    pilot0_src_path: Path | None = None
    pilot0_gate_meta: dict[str, Any] | None = None
    if args.pilot0_json is not None:
        pilot0_src_path = Path(args.pilot0_json)
        selected_variant, locked_axes, pilot0_gate_meta = load_pilot0_lock_params(pilot0_src_path)
    else:
        selected_variant = VARIANT_B
        locked_axes = DEFAULT_LOCKED_AXES

    _log(
        f"Starting Pilot 1b: mode={'MOCK' if args.mock else 'LIVE'} model={args.model} "
        f"variant={selected_variant} locked_axes={list(locked_axes)} "
        f"agent_dial_alpha={args.agent_dial_alpha} seed={args.seed}"
    )

    # 1. Load verified 30-Axis Master Emotional Atlas (strict MANIFEST.json SHA-256).
    atlas = load_verified_atlas(args.atlas_jsonl, args.atlas_manifest)
    _log(
        f"Loaded verified atlas ({atlas.source_mode}, {atlas.total_axes} axes, "
        f"{atlas.total_lines} pairs, sha256={atlas.sha256[:12]}...)"
    )

    # 2. Initialize backend & extract steering bank (L18..L28 on 40L Qwen3-14B, [0, 1] on --mock).
    if args.mock:
        backend: HFSteeringBackend | MockSteeringBackend = MockSteeringBackend(
            model_id=args.model, seed=int(args.seed)
        )
    else:
        backend = HFSteeringBackend(model_id=args.model, dtype_name=args.dtype)

    _log(f"Extracting 9 steering axes across target_layers={list(backend.target_layers)}...")
    concept_states = backend.extract_concept_states(atlas)
    bank = build_steering_bank(
        concept_states,
        target_layers=backend.target_layers,
        seed=int(args.seed),
    )
    geom = bank.to_geometry_summary()
    _log(
        f"Steering bank ready: max_nui_cos={geom['global_max_nuisance_abs_cos']:.2e}, "
        f"max_rand_orth_cos={geom['global_max_rand_orth_abs_cos']:.2e}"
    )

    artifacts: dict[str, str] = {}
    if pilot0_src_path is not None:
        artifacts["pilot0_calibration.json"] = atomic_copy_file(
            pilot0_src_path, out_dir / "pilot0_calibration.json"
        )

    # 3. Part 1 -> Flush pilot1b_part1_single_turn.json immediately!
    _log(f"Part 1: Single-turn primes ({len(PART1_PRIME_IDS)} primes x {args.n_single} scenarios)...")
    part1 = run_part1_single_turn(
        backend,
        bank,
        variant=selected_variant,
        locked_axes=locked_axes,
        n_single=int(args.n_single),
        max_new_tokens=int(args.max_new_tokens),
        seed=int(args.seed),
    )
    artifacts["pilot1b_part1_single_turn.json"] = atomic_write_json(
        out_dir / "pilot1b_part1_single_turn.json", part1
    )

    # 4. Part 2 -> Flush pilot1b_part2_cascades.json immediately!
    _log(f"Part 2: 4-round cascades ({len(PART2_PRIME_IDS)} primes x {args.n_cascade} games)...")
    part2 = run_part2_cascades(
        backend,
        bank,
        variant=selected_variant,
        locked_axes=locked_axes,
        agent_dial_alpha=float(args.agent_dial_alpha),
        n_cascade=int(args.n_cascade),
        max_new_tokens=int(args.max_new_tokens),
        seed=int(args.seed),
    )
    artifacts["pilot1b_part2_cascades.json"] = atomic_write_json(
        out_dir / "pilot1b_part2_cascades.json", part2
    )

    # 5. Part 3 -> Flush pilot1b_part3_twohop.json immediately!
    _log(f"Part 3: 2-hop cascades ({len(PART3_PRIME_IDS)} primes x {args.n_twohop} chains)...")
    part3 = run_part3_twohop(
        backend,
        bank,
        variant=selected_variant,
        locked_axes=locked_axes,
        agent_dial_alpha=float(args.agent_dial_alpha),
        n_twohop=int(args.n_twohop),
        max_new_tokens=int(args.max_new_tokens),
        seed=int(args.seed),
    )
    artifacts["pilot1b_part3_twohop.json"] = atomic_write_json(
        out_dir / "pilot1b_part3_twohop.json", part3
    )

    # 6. Write combined summary.json with canonical payload_sha256.
    summary_body: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "patchbay_pilot1b_contagion",
        "metadata": {
            "model": backend.model_id,
            "revision": backend.revision,
            "dtype": backend.dtype_name,
            "mock": bool(args.mock),
            "seed": int(args.seed),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_elapsed_sec": round(time.perf_counter() - t_total, 3),
            "target_layers": list(backend.target_layers),
            "max_new_tokens": int(args.max_new_tokens),
            "enable_thinking": False,
            "selected_variant": selected_variant,
            "locked_axes": list(locked_axes),
            "agent_dial_alpha": float(args.agent_dial_alpha),
            "self_same_axis_alpha_cap": float(SELF_SAME_AXIS_ALPHA_CAP),
            "pilot0_source_filename": pilot0_src_path.name if pilot0_src_path is not None else None,
            "pilot0_calibrated_alpha": (
                float(pilot0_gate_meta["selected_alpha"])
                if pilot0_gate_meta is not None and "selected_alpha" in pilot0_gate_meta
                else None
            ),
        },
        "atlas": atlas.to_metadata_dict(),
        "atlas_geometry": {
            "global_max_nuisance_abs_cos": geom["global_max_nuisance_abs_cos"],
            "nuisance_qr_passed_lt_1e12": geom["nuisance_qr_passed_lt_1e12"],
            "global_max_rand_orth_abs_cos": geom["global_max_rand_orth_abs_cos"],
            "rand_orth_mgs_passed_lt_1e10": geom["rand_orth_mgs_passed_lt_1e10"],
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
        "part1_scorecards": {
            pid: part1["by_prime"][pid]["summary"] for pid in PART1_PRIME_IDS
        },
        "part1_contrasts": part1["contrasts"],
        "part2_scorecards": {
            pid: part2["by_prime"][pid]["summary"] for pid in PART2_PRIME_IDS
        },
        "part3_scorecards": {
            pid: part3["by_prime"][pid]["summary"] for pid in PART3_PRIME_IDS
        },
        "part3_pooled_propagation": part3["pooled_propagation"],
        "artifacts": artifacts,
    }
    summary_payload = {
        **summary_body,
        "payload_sha256": canonical_json_sha256(summary_body),
    }
    atomic_write_json(out_dir / "summary.json", summary_payload)
    _log(
        f"Pilot 1b complete in {summary_body['metadata']['total_elapsed_sec']:.1f}s. "
        f"hooks={backend.hook_install_events}/{backend.hook_remove_events} "
        f"payload_sha256={summary_payload['payload_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
