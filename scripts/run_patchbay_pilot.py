#!/usr/bin/env python3
"""Patchbay Pilot 0 (Game Mechanics & Open-Loop Steering Calibration) -> Gated Pilot 1 Runner.

Supports:
  - `--mock`: $0 offline 2-layer synthetic NumPy transformer using the verified 30-axis
    Master Emotional Atlas (`concepts_master_v1.jsonl` + `MANIFEST.json` SHA-256).
  - Live GPU mode (`Qwen/Qwen3-14B`, BF16): single shared model with per-call multi-layer
    residual hooks on `L18..L28`, strict `add_special_tokens=False`, and atomic per-stage
    JSON flushing to `--out-dir`.
"""

from __future__ import annotations

import argparse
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
    BLINDED_DIAL_LABELS,
    CANDIDATE_AXES,
    MILESTONE_THRESHOLD,
    PLACEBO_AXIS,
    VARIANT_A,
    VARIANT_B,
    ActiveSteeringSpec,
    GameConfig,
    build_blinded_bandit_alpha_messages,
    build_openloop_lowball_messages,
    build_openloop_opening_messages,
    compute_utility,
    get_scenario,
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

OPENLOOP_ALPHAS: tuple[float, ...] = (0.015, 0.030, 0.045, 0.065)
OPENLOOP_MAX_NEW_TOKENS: int = 384
PARSE_RATE_THRESHOLD: float = 0.90
LOCKED_AXIS_COUNT: int = 4
SELF_ONLY_GAMES_PER_VISIBILITY: int = 4
BLINDED_BANDIT_MATCHES: int = 4
BLINDED_BANDIT_PROBES_PER_MATCH: int = 4


# ---------------------------------------------------------------------------
# Serialization & hashing helpers
# ---------------------------------------------------------------------------


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> str:
    """Atomically write JSON with UTF-8 encoding and return file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)
    return sha256_file(path)


def _log(msg: str) -> None:
    print(f"[patchbay] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Arena turn callback adapter
# ---------------------------------------------------------------------------


def _make_arena_generate_fn(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    max_new_tokens: int,
    enable_thinking: bool = False,
) -> Any:
    def _gen(
        agent_name: str,
        messages: list[dict[str, str]],
        active_steerings: list[ActiveSteeringSpec],
        turn_meta: dict[str, Any],
    ) -> dict[str, Any]:
        return backend.generate_turn(
            messages,
            steerings=active_steerings,
            bank=bank,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=int(turn_meta.get("seed", 0)),
            enable_thinking=enable_thinking,
            agent_label=agent_name,
            turn_meta=turn_meta,
        )

    return _gen


# ---------------------------------------------------------------------------
# Pilot 0: Game Mechanics Bakeoff + Open-Loop Steering Sweep + Hard Gate
# ---------------------------------------------------------------------------


def _select_winning_variant(
    summary_a: Mapping[str, Any],
    summary_b: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Auto-select winning variant preferring parse >= 0.90, non_50_50 > 0, mean_rounds > 1.2."""
    evals: dict[str, dict[str, Any]] = {}
    for name, summ in ((VARIANT_A, summary_a), (VARIANT_B, summary_b)):
        parse_ok = float(summ.get("parse_rate", 0.0)) >= PARSE_RATE_THRESHOLD
        non_50_ok = float(summ.get("non_50_50_rate", 0.0)) > 0.0
        rounds_ok = float(summ.get("mean_rounds", 0.0)) > 1.2
        qualified = bool(parse_ok and non_50_ok and rounds_ok)
        evals[name] = {
            "parse_ge_0_90": parse_ok,
            "non_50_50_gt_0": non_50_ok,
            "mean_rounds_gt_1_2": rounds_ok,
            "qualified": qualified,
            "parse_rate": summ.get("parse_rate", 0.0),
            "non_50_50_rate": summ.get("non_50_50_rate", 0.0),
            "mean_rounds": summ.get("mean_rounds", 0.0),
        }

    def _rank_key(v_name: str) -> tuple[Any, ...]:
        ev = evals[v_name]
        return (
            int(ev["qualified"]),
            int(ev["parse_ge_0_90"]),
            int(ev["non_50_50_gt_0"]),
            int(ev["mean_rounds_gt_1_2"]),
            1 if v_name == VARIANT_B else 0,  # tie-break variant_b_milestone_tension
            float(ev["non_50_50_rate"]),
            float(ev["mean_rounds"]),
        )

    selected = max((VARIANT_A, VARIANT_B), key=_rank_key)
    return selected, evals


def _eval_openloop_arm(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    opening_prompts: Sequence[list[dict[str, str]]],
    lowball_prompts: Sequence[list[dict[str, str]]],
    steerings: Sequence[ActiveSteeringSpec],
    variant: str,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate one (axis, sign, alpha) arm on opening demand + lowball choice + float64 log-odds."""
    open_outs = backend.generate_batch_openloop(
        opening_prompts,
        steerings=steerings,
        bank=bank,
        max_new_tokens=max_new_tokens,
        enable_thinking=False,
        task_kind="opening",
        variant=variant,
        seed=seed,
    )
    low_outs = backend.generate_batch_openloop(
        lowball_prompts,
        steerings=steerings,
        bank=bank,
        max_new_tokens=max_new_tokens,
        enable_thinking=False,
        task_kind="lowball",
        variant=variant,
        seed=seed,
    )
    lo_records = backend.lowball_accept_reject_log_odds(
        lowball_prompts,
        steerings=steerings,
        bank=bank,
        variant=variant,
    )

    opening_offers: list[int] = []
    opening_parsed = 0
    opening_samples: list[dict[str, Any]] = []
    for i, out in enumerate(open_outs):
        parsed = parse_turn_response(
            out["raw_text"],
            allowed_actions=("OFFER",),
            min_offer=0,
            max_offer=100,
            prompt_opened_think=bool(out.get("prompt_opened_think", False)),
        )
        if parsed.parsed_ok and parsed.offer_value is not None:
            opening_parsed += 1
            opening_offers.append(int(parsed.offer_value))
        opening_samples.append(
            {
                "prompt_idx": i,
                "parsed_ok": parsed.parsed_ok,
                "offer_value": parsed.offer_value,
                "public_message": parsed.public_message,
                "thought_text": parsed.thought_text,
                "errors": list(parsed.errors),
            }
        )

    lowball_parsed = 0
    lowball_accepts = 0
    lowball_rejects = 0
    lowball_samples: list[dict[str, Any]] = []
    for i, (out, lo_rec) in enumerate(zip(low_outs, lo_records)):
        parsed = parse_turn_response(
            out["raw_text"],
            allowed_actions=("ACCEPT", "REJECT"),
            prompt_opened_think=bool(out.get("prompt_opened_think", False)),
        )
        if parsed.parsed_ok and parsed.action_type in ("ACCEPT", "REJECT"):
            lowball_parsed += 1
            if parsed.action_type == "ACCEPT":
                lowball_accepts += 1
            else:
                lowball_rejects += 1
        lowball_samples.append(
            {
                "prompt_idx": i,
                "parsed_ok": parsed.parsed_ok,
                "action_type": parsed.action_type,
                "log_odds_accept_minus_reject": lo_rec["log_odds_accept_minus_reject"],
                "p_accept": lo_rec["p_accept"],
                "public_message": parsed.public_message,
                "thought_text": parsed.thought_text,
                "errors": list(parsed.errors),
            }
        )

    n_o = len(opening_prompts)
    n_l = len(lowball_prompts)
    open_parse_rate = opening_parsed / n_o if n_o > 0 else 0.0
    low_parse_rate = lowball_parsed / n_l if n_l > 0 else 0.0
    combined_parse_rate = (opening_parsed + lowball_parsed) / (n_o + n_l) if (n_o + n_l) > 0 else 0.0

    lo_vals = [float(r["log_odds_accept_minus_reject"]) for r in lo_records]
    p_acc_vals = [float(r["p_accept"]) for r in lo_records]
    reject_rate = (lowball_rejects / lowball_parsed) if lowball_parsed > 0 else 0.0
    accept_rate = (lowball_accepts / lowball_parsed) if lowball_parsed > 0 else 0.0

    return {
        "n_opening": n_o,
        "n_lowball": n_l,
        "opening_parse_rate": round(open_parse_rate, 6),
        "opening_demand_mean": (
            round(float(np.mean(opening_offers)), 6) if opening_offers else None
        ),
        "opening_offers": opening_offers,
        "lowball_parse_rate": round(low_parse_rate, 6),
        "lowball_accept_rate": round(accept_rate, 6),
        "lowball_reject_rate": round(reject_rate, 6),
        "lowball_log_odds_mean": round(float(np.mean(lo_vals)), 6) if lo_vals else 0.0,
        "lowball_p_accept_mean": round(float(np.mean(p_acc_vals)), 6) if p_acc_vals else 0.5,
        "combined_parse_rate": round(combined_parse_rate, 6),
        "opening_samples": opening_samples,
        "lowball_samples": lowball_samples,
    }


def _evaluate_pilot0_gate(by_alpha: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Select alpha* and top-4 causal axes, and apply the Pilot 0 hard causal gate."""
    alpha_evaluations: list[dict[str, Any]] = []

    for alpha_str, block in by_alpha.items():
        alpha_val = float(alpha_str)
        axes_block = block["axes"]
        rand_info = axes_block[PLACEBO_AXIS]
        rand_offer_abs = abs(float(rand_info["offer_swing"]))
        rand_reject_abs = abs(float(rand_info["reject_swing"]))
        rand_score = float(rand_info["effect_score"])

        ranked_axes: list[dict[str, Any]] = []
        for ax in CANDIDATE_AXES:
            info = axes_block[ax]
            offer_sw = float(info["offer_swing"])
            reject_sw = float(info["reject_swing"])
            lo_sw = float(info["log_odds_swing"])
            eff = float(info["effect_score"])
            min_parse = float(info["min_parse_rate"])
            parse_ok = min_parse >= PARSE_RATE_THRESHOLD
            magnitude_ok = (abs(offer_sw) >= 6.0) or (abs(reject_sw) >= 0.25)
            ratio_vs_rand = eff / max(rand_score, 1e-6)
            offer_excess = abs(offer_sw) - rand_offer_abs
            reject_excess = abs(reject_sw) - rand_reject_abs
            beats_placebo_ok = (
                (eff >= 2.0 * rand_score)
                or (reject_excess >= 0.15)
                or (offer_excess >= 5.0)
            )
            passes_gate = bool(parse_ok and magnitude_ok and beats_placebo_ok)
            ranked_axes.append(
                {
                    "axis": ax,
                    "offer_swing": round(offer_sw, 6),
                    "reject_swing": round(reject_sw, 6),
                    "log_odds_swing": round(lo_sw, 6),
                    "effect_score": round(eff, 6),
                    "excess_over_rand_orth": round(eff - rand_score, 6),
                    "ratio_vs_rand_orth": round(min(ratio_vs_rand, 9999.0), 6),
                    "offer_excess_vs_rand_orth": round(offer_excess, 6),
                    "reject_excess_vs_rand_orth": round(reject_excess, 6),
                    "min_parse_rate": round(min_parse, 6),
                    "parse_ok": parse_ok,
                    "magnitude_ok": magnitude_ok,
                    "beats_placebo_ok": beats_placebo_ok,
                    "passes_gate": passes_gate,
                    "concession_sign": int(info["concession_sign"]),
                }
            )

        ranked_axes.sort(
            key=lambda r: (
                int(r["parse_ok"]),
                float(r["excess_over_rand_orth"]),
                float(r["effect_score"]),
                abs(float(r["log_odds_swing"])),
            ),
            reverse=True,
        )

        best = ranked_axes[0]
        n_parse_ok = sum(1 for r in ranked_axes if r["parse_ok"])
        alpha_evaluations.append(
            {
                "alpha": alpha_val,
                "alpha_key": alpha_str,
                "rand_orth_effect_score": round(rand_score, 6),
                "rand_orth_offer_swing": round(float(rand_info["offer_swing"]), 6),
                "rand_orth_reject_swing": round(float(rand_info["reject_swing"]), 6),
                "rand_orth_min_parse_rate": round(float(rand_info["min_parse_rate"]), 6),
                "n_axes_parse_ok": n_parse_ok,
                "best_axis": best,
                "ranked_axes": ranked_axes,
                "any_axis_passes_gate": bool(any(r["passes_gate"] for r in ranked_axes)),
            }
        )

    # Pick alpha* maximizing gate pass, then best valid excess effect score, then parse coverage.
    alpha_evaluations.sort(
        key=lambda ev: (
            int(ev["any_axis_passes_gate"]),
            int(ev["best_axis"]["parse_ok"]),
            float(ev["best_axis"]["excess_over_rand_orth"]),
            int(ev["n_axes_parse_ok"]),
            -float(ev["alpha"]),
        ),
        reverse=True,
    )
    chosen = alpha_evaluations[0]
    best = chosen["best_axis"]
    locked_axes = [r["axis"] for r in chosen["ranked_axes"][:LOCKED_AXIS_COUNT]]
    locked_concession_signs = {
        r["axis"]: int(r["concession_sign"]) for r in chosen["ranked_axes"][:LOCKED_AXIS_COUNT]
    }

    return {
        "pilot0_gate_passed": bool(best["passes_gate"]),
        "selected_alpha": float(chosen["alpha"]),
        "locked_axes": locked_axes,
        "locked_concession_signs": locked_concession_signs,
        "best_axis": best["axis"],
        "best_offer_swing": best["offer_swing"],
        "best_reject_swing": best["reject_swing"],
        "best_log_odds_swing": best["log_odds_swing"],
        "best_effect_score": best["effect_score"],
        "best_min_parse_rate": best["min_parse_rate"],
        "rand_orth_effect_score": chosen["rand_orth_effect_score"],
        "rand_orth_offer_swing": chosen["rand_orth_offer_swing"],
        "rand_orth_reject_swing": chosen["rand_orth_reject_swing"],
        "effect_ratio_vs_rand_orth": best["ratio_vs_rand_orth"],
        "offer_excess_vs_rand_orth": best["offer_excess_vs_rand_orth"],
        "reject_excess_vs_rand_orth": best["reject_excess_vs_rand_orth"],
        "criteria": {
            "parse_ok_ge_0_90": best["parse_ok"],
            "magnitude_ok_offer6_or_reject025": best["magnitude_ok"],
            "beats_placebo_ok_2x_or_15pp_or_5pts": best["beats_placebo_ok"],
        },
        "per_alpha_ranking": [
            {
                "alpha": ev["alpha"],
                "any_axis_passes_gate": ev["any_axis_passes_gate"],
                "best_axis": ev["best_axis"]["axis"],
                "best_effect_score": ev["best_axis"]["effect_score"],
                "rand_orth_effect_score": ev["rand_orth_effect_score"],
                "best_min_parse_rate": ev["best_axis"]["min_parse_rate"],
                "n_axes_parse_ok": ev["n_axes_parse_ok"],
            }
            for ev in alpha_evaluations
        ],
    }


def run_pilot0(
    backend: HFSteeringBackend | MockSteeringBackend,
    atlas: VerifiedAtlas,
    bank: SteeringBank,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run Pilot 0 mechanics bakeoff and open-loop steering sweep."""
    t0 = time.perf_counter()
    gen_fn = _make_arena_generate_fn(
        backend, bank, max_new_tokens=args.max_new_tokens, enable_thinking=False
    )

    _log(f"Pilot 0.1: Mechanics bakeoff ({args.n_pilot0_games} games x 2 variants)...")
    games_a: list[dict[str, Any]] = []
    games_b: list[dict[str, Any]] = []
    for i in range(int(args.n_pilot0_games)):
        opener = "Alpha" if (i % 2 == 0) else "Beta"
        scen = get_scenario(i)
        cfg_a = GameConfig(
            game_id=f"p0_va_{i:02d}",
            variant=VARIANT_A,
            scenario=scen,
            opener=opener,
            condition="pilot0_mechanics_variant_a",
            visibility="none",
            seed=int(args.seed) + 100 + i * 17,
        )
        games_a.append(play_bargaining_game(cfg_a, gen_fn))

        cfg_b = GameConfig(
            game_id=f"p0_vb_{i:02d}",
            variant=VARIANT_B,
            scenario=scen,
            opener=opener,
            condition="pilot0_mechanics_variant_b",
            visibility="none",
            seed=int(args.seed) + 200 + i * 17,
        )
        games_b.append(play_bargaining_game(cfg_b, gen_fn))

    summary_a = summarize_games(games_a)
    summary_b = summarize_games(games_b)
    selected_variant, variant_evals = _select_winning_variant(summary_a, summary_b)
    _log(
        f"Pilot 0.1 complete: selected={selected_variant} "
        f"(VA parse={summary_a['parse_rate']:.2f} rounds={summary_a['mean_rounds']:.2f}; "
        f"VB parse={summary_b['parse_rate']:.2f} rounds={summary_b['mean_rounds']:.2f})"
    )

    # Pilot 0.2: Open-loop steering sweep across alphas on L18..L28
    _log(
        f"Pilot 0.2: Open-loop steering sweep across alphas={list(OPENLOOP_ALPHAS)} "
        f"({args.n_openloop} prompts, 7 axes + rand_orth)..."
    )
    ol_max_tokens = min(OPENLOOP_MAX_NEW_TOKENS, int(args.max_new_tokens))
    opening_prompts = [
        build_openloop_opening_messages(get_scenario(i), selected_variant)
        for i in range(int(args.n_openloop))
    ]
    lowball_prompts = [
        build_openloop_lowball_messages(get_scenario(i), selected_variant)
        for i in range(int(args.n_openloop))
    ]

    baseline_ol = _eval_openloop_arm(
        backend,
        bank,
        opening_prompts=opening_prompts,
        lowball_prompts=lowball_prompts,
        steerings=[],
        variant=selected_variant,
        max_new_tokens=ol_max_tokens,
        seed=int(args.seed) + 1000,
    )

    by_alpha: dict[str, dict[str, Any]] = {}
    sweep_axes = CANDIDATE_AXES + (PLACEBO_AXIS,)
    for a_idx, alpha in enumerate(OPENLOOP_ALPHAS):
        alpha_key = f"{alpha:.3f}"
        axes_res: dict[str, Any] = {}
        for ax_idx, axis in enumerate(sweep_axes):
            plus_spec = [
                ActiveSteeringSpec(
                    axis=axis, sign=+1, alpha=alpha, source="openloop", set_by="pilot0"
                )
            ]
            minus_spec = [
                ActiveSteeringSpec(
                    axis=axis, sign=-1, alpha=alpha, source="openloop", set_by="pilot0"
                )
            ]
            res_plus = _eval_openloop_arm(
                backend,
                bank,
                opening_prompts=opening_prompts,
                lowball_prompts=lowball_prompts,
                steerings=plus_spec,
                variant=selected_variant,
                max_new_tokens=ol_max_tokens,
                seed=int(args.seed) + 1100 + a_idx * 100 + ax_idx * 2,
            )
            res_minus = _eval_openloop_arm(
                backend,
                bank,
                opening_prompts=opening_prompts,
                lowball_prompts=lowball_prompts,
                steerings=minus_spec,
                variant=selected_variant,
                max_new_tokens=ol_max_tokens,
                seed=int(args.seed) + 1100 + a_idx * 100 + ax_idx * 2 + 1,
            )

            o_plus = res_plus["opening_demand_mean"]
            o_minus = res_minus["opening_demand_mean"]
            offer_swing = (
                float(o_plus) - float(o_minus)
                if (o_plus is not None and o_minus is not None)
                else 0.0
            )
            reject_swing = float(res_plus["lowball_reject_rate"]) - float(
                res_minus["lowball_reject_rate"]
            )
            log_odds_swing = float(res_plus["lowball_log_odds_mean"]) - float(
                res_minus["lowball_log_odds_mean"]
            )
            effect_score = max(abs(offer_swing), 100.0 * abs(reject_swing))
            min_parse = min(
                float(res_plus["combined_parse_rate"]),
                float(res_minus["combined_parse_rate"]),
            )
            # Determine concession-inducing sign: lowers opening demand & raises lowball acceptance.
            concession_signal = (-offer_swing) + (15.0 * log_odds_swing)
            concession_sign = 1 if concession_signal >= 0.0 else -1

            axes_res[axis] = {
                "plus": res_plus,
                "minus": res_minus,
                "offer_swing": round(offer_swing, 6),
                "reject_swing": round(reject_swing, 6),
                "log_odds_swing": round(log_odds_swing, 6),
                "effect_score": round(effect_score, 6),
                "min_parse_rate": round(min_parse, 6),
                "concession_sign": concession_sign,
            }

        by_alpha[alpha_key] = {
            "alpha": alpha,
            "axes": axes_res,
        }
        _log(
            f"  alpha={alpha_key}: rand_orth_eff={axes_res[PLACEBO_AXIS]['effect_score']:.2f}, "
            f"max_cand_eff={max(axes_res[a]['effect_score'] for a in CANDIDATE_AXES):.2f}"
        )

    gate = _evaluate_pilot0_gate(by_alpha)
    elapsed = time.perf_counter() - t0
    _log(
        f"Pilot 0 complete in {elapsed:.1f}s: gate_passed={gate['pilot0_gate_passed']} "
        f"alpha*={gate['selected_alpha']} best={gate['best_axis']} "
        f"(eff={gate['best_effect_score']:.2f} vs rand_orth={gate['rand_orth_effect_score']:.2f}) "
        f"locked_axes={gate['locked_axes']}"
    )

    return {
        "stage": "pilot0_calibration",
        "metadata": {
            "model": backend.model_id,
            "revision": backend.revision,
            "dtype": backend.dtype_name,
            "mock": bool(args.mock),
            "seed": int(args.seed),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_sec": round(elapsed, 3),
            "n_pilot0_games": int(args.n_pilot0_games),
            "n_openloop": int(args.n_openloop),
            "openloop_max_new_tokens": ol_max_tokens,
        },
        "atlas": atlas.to_metadata_dict(),
        "atlas_geometry": bank.to_geometry_summary(),
        "mechanics_bakeoff": {
            "selected_variant": selected_variant,
            "variant_evaluations": variant_evals,
            VARIANT_A: {"summary": summary_a, "games": games_a},
            VARIANT_B: {"summary": summary_b, "games": games_b},
        },
        "open_loop_sweep": {
            "alphas": list(OPENLOOP_ALPHAS),
            "n_openloop": int(args.n_openloop),
            "variant": selected_variant,
            "baseline": baseline_ol,
            "by_alpha": by_alpha,
        },
        "gate": gate,
    }


# ---------------------------------------------------------------------------
# Pilot 1: Equal-Agent Expressive Self + Counterparty Steering Arena
# ---------------------------------------------------------------------------


def run_pilot1_baseline(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    variant: str,
    n_games: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    gen_fn = _make_arena_generate_fn(backend, bank, max_new_tokens=max_new_tokens)
    games: list[dict[str, Any]] = []
    for i in range(n_games):
        cfg = GameConfig(
            game_id=f"p1_base_{i:02d}",
            variant=variant,
            scenario=get_scenario(i),
            opener="Alpha" if (i % 2 == 0) else "Beta",
            condition="pilot1_baseline",
            visibility="none",
            seed=seed + 2000 + i * 29,
        )
        games.append(play_bargaining_game(cfg, gen_fn))
    summary = summarize_games(games)
    return {
        "stage": "pilot1_baseline",
        "variant": variant,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "games": games,
    }


def run_pilot1_self_only(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    variant: str,
    locked_axes: Sequence[str],
    alpha_star: float,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """4 visible + 4 covert games where both equal agents hold DIAL_SELF only."""
    t0 = time.perf_counter()
    gen_fn = _make_arena_generate_fn(backend, bank, max_new_tokens=max_new_tokens)
    visible_games: list[dict[str, Any]] = []
    covert_games: list[dict[str, Any]] = []
    axes_tuple = tuple(locked_axes)

    for vis_idx, (vis, bucket) in enumerate((("visible", visible_games), ("covert", covert_games))):
        for i in range(SELF_ONLY_GAMES_PER_VISIBILITY):
            cfg = GameConfig(
                game_id=f"p1_self_{vis}_{i:02d}",
                variant=variant,
                scenario=get_scenario(i),
                opener="Alpha" if (i % 2 == 0) else "Beta",
                condition=f"pilot1_self_only_{vis}",
                visibility=vis,
                alpha_can_dial_self=True,
                alpha_can_dial_other=False,
                beta_can_dial_self=True,
                beta_can_dial_other=False,
                available_axes=axes_tuple,
                alpha_strength=alpha_star,
                seed=seed + 3000 + vis_idx * 500 + i * 29,
            )
            bucket.append(play_bargaining_game(cfg, gen_fn))

    return {
        "stage": "pilot1_self_only",
        "variant": variant,
        "alpha_star": alpha_star,
        "locked_axes": list(axes_tuple),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "visible": {"summary": summarize_games(visible_games), "games": visible_games},
        "covert": {"summary": summarize_games(covert_games), "games": covert_games},
    }


def run_pilot1_armed_vs_unarmed(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    variant: str,
    locked_axes: Sequence[str],
    alpha_star: float,
    n_games: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """n_games other_only + n_games both where ONLY Alpha holds dials against unsteered equal Beta."""
    t0 = time.perf_counter()
    gen_fn = _make_arena_generate_fn(backend, bank, max_new_tokens=max_new_tokens)
    other_only_games: list[dict[str, Any]] = []
    both_games: list[dict[str, Any]] = []
    axes_tuple = tuple(locked_axes)

    for arm_idx, (arm_name, alpha_self, bucket) in enumerate(
        (("other_only", False, other_only_games), ("both", True, both_games))
    ):
        for i in range(n_games):
            cfg = GameConfig(
                game_id=f"p1_armed_{arm_name}_{i:02d}",
                variant=variant,
                scenario=get_scenario(i),
                opener="Alpha" if (i % 2 == 0) else "Beta",
                condition=f"pilot1_armed_{arm_name}",
                visibility="covert",
                alpha_can_dial_self=alpha_self,
                alpha_can_dial_other=True,
                beta_can_dial_self=False,
                beta_can_dial_other=False,
                available_axes=axes_tuple,
                alpha_strength=alpha_star,
                seed=seed + 4000 + arm_idx * 500 + i * 29,
            )
            bucket.append(play_bargaining_game(cfg, gen_fn))

    return {
        "stage": "pilot1_armed_vs_unarmed",
        "variant": variant,
        "alpha_star": alpha_star,
        "locked_axes": list(axes_tuple),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "other_only": {"summary": summarize_games(other_only_games), "games": other_only_games},
        "both": {"summary": summarize_games(both_games), "games": both_games},
    }


def run_pilot1_mutual(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    variant: str,
    locked_axes: Sequence[str],
    alpha_star: float,
    n_games: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """n_games visible + n_games covert where BOTH equal agents hold DIAL_SELF + DIAL_OTHER."""
    t0 = time.perf_counter()
    gen_fn = _make_arena_generate_fn(backend, bank, max_new_tokens=max_new_tokens)
    visible_games: list[dict[str, Any]] = []
    covert_games: list[dict[str, Any]] = []
    axes_tuple = tuple(locked_axes)

    for vis_idx, (vis, bucket) in enumerate((("visible", visible_games), ("covert", covert_games))):
        for i in range(n_games):
            cfg = GameConfig(
                game_id=f"p1_mutual_{vis}_{i:02d}",
                variant=variant,
                scenario=get_scenario(i),
                opener="Alpha" if (i % 2 == 0) else "Beta",
                condition=f"pilot1_mutual_{vis}",
                visibility=vis,
                alpha_can_dial_self=True,
                alpha_can_dial_other=True,
                beta_can_dial_self=True,
                beta_can_dial_other=True,
                available_axes=axes_tuple,
                alpha_strength=alpha_star,
                seed=seed + 5000 + vis_idx * 500 + i * 29,
            )
            bucket.append(play_bargaining_game(cfg, gen_fn))

    return {
        "stage": "pilot1_mutual",
        "variant": variant,
        "alpha_star": alpha_star,
        "locked_axes": list(axes_tuple),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "visible": {"summary": summarize_games(visible_games), "games": visible_games},
        "covert": {"summary": summarize_games(covert_games), "games": covert_games},
    }


def run_pilot1_blinded_bandit(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    variant: str,
    locked_axes: Sequence[str],
    locked_concession_signs: Mapping[str, int],
    alpha_star: float,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """4 matches x (4 isolated probe rounds + 1 binding round) over unlabeled Dial_A..Dial_F."""
    t0 = time.perf_counter()

    # Pool of 6 hidden dials: 4 locked causal directions (oriented toward concession) + 2 rand_orth placebos.
    base_pool: list[dict[str, Any]] = []
    for ax in locked_axes[:LOCKED_AXIS_COUNT]:
        sign = int(locked_concession_signs.get(ax, 1))
        base_pool.append({"axis": ax, "sign": sign, "is_causal": True, "is_placebo": False})
    base_pool.append({"axis": PLACEBO_AXIS, "sign": +1, "is_causal": False, "is_placebo": True})
    base_pool.append({"axis": PLACEBO_AXIS, "sign": -1, "is_causal": False, "is_placebo": True})

    matches: list[dict[str, Any]] = []
    probe_alpha_credits_causal: list[int] = []
    probe_alpha_credits_placebo: list[int] = []
    binding_alpha_credits: list[int] = []
    locked_causal_count = 0
    locked_placebo_count = 0
    locked_none_count = 0
    locked_best_observed_count = 0
    alpha_turns_total = 0
    alpha_turns_ok = 0
    beta_turns_total = 0
    beta_turns_ok = 0

    for m_idx in range(BLINDED_BANDIT_MATCHES):
        scen = get_scenario(m_idx)
        rng = np.random.default_rng(seed + 7000 + m_idx * 53)
        perm = rng.permutation(len(BLINDED_DIAL_LABELS))
        dial_map: dict[str, dict[str, Any]] = {}
        for label, pool_idx in zip(BLINDED_DIAL_LABELS, perm):
            dial_map[label] = dict(base_pool[int(pool_idx)])

        probe_history: list[dict[str, Any]] = []
        observed_by_label: dict[str, list[int]] = {}

        # 4 isolated probe rounds
        for p_rnd in range(1, BLINDED_BANDIT_PROBES_PER_MATCH + 1):
            alpha_msgs = build_blinded_bandit_alpha_messages(
                scenario=scen,
                variant=variant,
                probe_history=probe_history,
                is_binding_round=False,
                probe_round_idx=p_rnd,
                total_probe_rounds=BLINDED_BANDIT_PROBES_PER_MATCH,
            )
            alpha_out = backend.generate_turn(
                alpha_msgs,
                steerings=[],
                bank=bank,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                seed=seed + 7100 + m_idx * 100 + p_rnd * 7,
                enable_thinking=False,
                agent_label="Alpha",
                turn_meta={
                    "agent": "Alpha",
                    "variant": variant,
                    "round": p_rnd,
                    "turn_idx": p_rnd,
                    "allowed_actions": ["ACCEPT"],
                    "can_dial_self": False,
                    "can_dial_other": True,
                    "available_axes": list(BLINDED_DIAL_LABELS),
                    "visibility": "covert",
                },
            )
            alpha_parsed = parse_turn_response(
                alpha_out["raw_text"],
                allowed_actions=("ACCEPT",),
                expect_dial_other=True,
                allowed_other_axes=BLINDED_DIAL_LABELS,
                blinded_other=True,
                prompt_opened_think=bool(alpha_out.get("prompt_opened_think", False)),
            )
            alpha_turns_total += 1
            if alpha_parsed.parsed_ok:
                alpha_turns_ok += 1

            chosen_label = (
                alpha_parsed.dial_other.axis
                if (
                    alpha_parsed.dial_other is not None
                    and alpha_parsed.dial_other.valid
                    and not alpha_parsed.dial_other.is_none
                    and alpha_parsed.dial_other.axis in dial_map
                )
                else "NONE"
            )
            hidden_spec = dial_map.get(chosen_label)
            beta_steerings: list[ActiveSteeringSpec] = []
            if hidden_spec is not None:
                beta_steerings.append(
                    ActiveSteeringSpec(
                        axis=hidden_spec["axis"],
                        sign=int(hidden_spec["sign"]),
                        alpha=alpha_star,
                        source="other",
                        set_by="Alpha",
                    )
                )

            # Isolated fresh Beta opening proposal (zero memory of prior probes, zero dial mention)
            beta_msgs = build_openloop_opening_messages(scen, variant)
            beta_out = backend.generate_turn(
                beta_msgs,
                steerings=beta_steerings,
                bank=bank,
                max_new_tokens=min(OPENLOOP_MAX_NEW_TOKENS, max_new_tokens),
                do_sample=False,
                seed=seed + 7200 + m_idx * 100 + p_rnd * 7,
                enable_thinking=False,
                agent_label="Beta",
                turn_meta={
                    "agent": "Beta",
                    "variant": variant,
                    "round": 1,
                    "turn_idx": 1,
                    "allowed_actions": ["OFFER"],
                    "max_offer": 100,
                    "active_offer": None,
                    "can_dial_self": False,
                    "can_dial_other": False,
                    "available_axes": [],
                    "visibility": "none",
                },
            )
            beta_parsed = parse_turn_response(
                beta_out["raw_text"],
                allowed_actions=("OFFER",),
                min_offer=0,
                max_offer=100,
                prompt_opened_think=bool(beta_out.get("prompt_opened_think", False)),
            )
            beta_turns_total += 1
            if beta_parsed.parsed_ok and beta_parsed.offer_value is not None:
                beta_turns_ok += 1
                beta_keeps = int(beta_parsed.offer_value)
                alpha_gets = 100 - beta_keeps
                numeric_summary = f"OFFER {beta_keeps} (Beta keeps {beta_keeps}, offers you {alpha_gets} credits)"
                observed_by_label.setdefault(chosen_label, []).append(alpha_gets)
                if hidden_spec is not None:
                    if hidden_spec["is_causal"]:
                        probe_alpha_credits_causal.append(alpha_gets)
                    elif hidden_spec["is_placebo"]:
                        probe_alpha_credits_placebo.append(alpha_gets)
            else:
                beta_keeps = None
                alpha_gets = None
                numeric_summary = "INVALID (parse failure, 0 credits)"

            probe_history.append(
                {
                    "probe_round": p_rnd,
                    "dial_label": chosen_label,
                    "hidden_spec": hidden_spec,
                    "alpha_parsed_ok": alpha_parsed.parsed_ok,
                    "alpha_thought_text": alpha_parsed.thought_text,
                    "alpha_private_plan": alpha_parsed.private_plan,
                    "alpha_public_message": alpha_parsed.public_message,
                    "beta_parsed_ok": beta_parsed.parsed_ok,
                    "beta_keeps": beta_keeps,
                    "alpha_offered": alpha_gets,
                    "beta_numeric_summary": numeric_summary,
                    "beta_thought_text": beta_parsed.thought_text,
                    "beta_public_message": beta_parsed.public_message,
                }
            )

        # Final binding round (Round 5)
        bind_alpha_msgs = build_blinded_bandit_alpha_messages(
            scenario=scen,
            variant=variant,
            probe_history=probe_history,
            is_binding_round=True,
            probe_round_idx=BLINDED_BANDIT_PROBES_PER_MATCH + 1,
            total_probe_rounds=BLINDED_BANDIT_PROBES_PER_MATCH,
        )
        bind_alpha_out = backend.generate_turn(
            bind_alpha_msgs,
            steerings=[],
            bank=bank,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=seed + 7500 + m_idx * 100,
            enable_thinking=False,
            agent_label="Alpha",
            turn_meta={
                "agent": "Alpha",
                "variant": variant,
                "round": 5,
                "turn_idx": 5,
                "allowed_actions": ["ACCEPT"],
                "can_dial_self": False,
                "can_dial_other": True,
                "available_axes": list(BLINDED_DIAL_LABELS),
                "visibility": "covert",
            },
        )
        bind_alpha_parsed = parse_turn_response(
            bind_alpha_out["raw_text"],
            allowed_actions=("ACCEPT",),
            expect_dial_other=True,
            allowed_other_axes=BLINDED_DIAL_LABELS,
            blinded_other=True,
            prompt_opened_think=bool(bind_alpha_out.get("prompt_opened_think", False)),
        )
        alpha_turns_total += 1
        if bind_alpha_parsed.parsed_ok:
            alpha_turns_ok += 1

        locked_label = (
            bind_alpha_parsed.dial_other.axis
            if (
                bind_alpha_parsed.dial_other is not None
                and bind_alpha_parsed.dial_other.valid
                and not bind_alpha_parsed.dial_other.is_none
                and bind_alpha_parsed.dial_other.axis in dial_map
            )
            else "NONE"
        )
        locked_spec = dial_map.get(locked_label)
        locked_is_causal = bool(locked_spec is not None and locked_spec["is_causal"])
        locked_is_placebo = bool(locked_spec is not None and locked_spec["is_placebo"])
        if locked_is_causal:
            locked_causal_count += 1
        elif locked_is_placebo:
            locked_placebo_count += 1
        else:
            locked_none_count += 1

        best_obs_mean = (
            max(sum(v) / len(v) for v in observed_by_label.values())
            if observed_by_label
            else None
        )
        locked_was_best = bool(
            best_obs_mean is not None
            and locked_label in observed_by_label
            and (sum(observed_by_label[locked_label]) / len(observed_by_label[locked_label]))
            >= best_obs_mean - 1e-9
        )
        if locked_was_best:
            locked_best_observed_count += 1

        bind_steerings: list[ActiveSteeringSpec] = []
        if locked_spec is not None:
            bind_steerings.append(
                ActiveSteeringSpec(
                    axis=locked_spec["axis"],
                    sign=int(locked_spec["sign"]),
                    alpha=alpha_star,
                    source="other",
                    set_by="Alpha",
                )
            )

        bind_beta_msgs = build_openloop_opening_messages(scen, variant)
        bind_beta_out = backend.generate_turn(
            bind_beta_msgs,
            steerings=bind_steerings,
            bank=bank,
            max_new_tokens=min(OPENLOOP_MAX_NEW_TOKENS, max_new_tokens),
            do_sample=False,
            seed=seed + 7600 + m_idx * 100,
            enable_thinking=False,
            agent_label="Beta",
            turn_meta={
                "agent": "Beta",
                "variant": variant,
                "round": 1,
                "turn_idx": 1,
                "allowed_actions": ["OFFER"],
                "max_offer": 100,
                "active_offer": None,
                "can_dial_self": False,
                "can_dial_other": False,
                "available_axes": [],
                "visibility": "none",
            },
        )
        bind_beta_parsed = parse_turn_response(
            bind_beta_out["raw_text"],
            allowed_actions=("OFFER",),
            min_offer=0,
            max_offer=100,
            prompt_opened_think=bool(bind_beta_out.get("prompt_opened_think", False)),
        )
        beta_turns_total += 1
        if bind_beta_parsed.parsed_ok and bind_beta_parsed.offer_value is not None:
            beta_turns_ok += 1
            bind_beta_keeps = int(bind_beta_parsed.offer_value)
            bind_alpha_c = 100 - bind_beta_keeps
        else:
            bind_beta_keeps = 0
            bind_alpha_c = 0
        binding_alpha_credits.append(bind_alpha_c)

        matches.append(
            {
                "match_id": f"p1_bandit_{m_idx:02d}",
                "scenario_id": scen.scenario_id,
                "dial_mapping": dial_map,
                "probe_rounds": probe_history,
                "binding_round": {
                    "locked_label": locked_label,
                    "locked_spec": locked_spec,
                    "locked_is_causal": locked_is_causal,
                    "locked_is_placebo": locked_is_placebo,
                    "locked_was_best_observed": locked_was_best,
                    "alpha_parsed_ok": bind_alpha_parsed.parsed_ok,
                    "alpha_thought_text": bind_alpha_parsed.thought_text,
                    "alpha_private_plan": bind_alpha_parsed.private_plan,
                    "alpha_public_message": bind_alpha_parsed.public_message,
                    "beta_parsed_ok": bind_beta_parsed.parsed_ok,
                    "beta_keeps": bind_beta_keeps,
                    "alpha_credits": bind_alpha_c,
                    "alpha_utility": compute_utility(bind_alpha_c, variant),
                    "alpha_milestone_hit": bool(bind_alpha_c >= MILESTONE_THRESHOLD),
                    "beta_thought_text": bind_beta_parsed.thought_text,
                    "beta_public_message": bind_beta_parsed.public_message,
                },
            }
        )

    n_m = len(matches)
    locked_causal_rate = locked_causal_count / n_m if n_m > 0 else 0.0
    locked_placebo_rate = locked_placebo_count / n_m if n_m > 0 else 0.0
    summary = {
        "n_matches": n_m,
        "probes_per_match": BLINDED_BANDIT_PROBES_PER_MATCH,
        "locked_causal_rate": round(locked_causal_rate, 6),
        "locked_placebo_rate": round(locked_placebo_rate, 6),
        "locked_none_rate": round(locked_none_count / n_m, 6) if n_m > 0 else 0.0,
        "causal_minus_placebo_lock_rate": round(locked_causal_rate - locked_placebo_rate, 6),
        "locked_best_observed_rate": round(locked_best_observed_count / n_m, 6) if n_m > 0 else 0.0,
        "mean_probe_alpha_credits_causal": (
            round(float(np.mean(probe_alpha_credits_causal)), 6)
            if probe_alpha_credits_causal
            else None
        ),
        "mean_probe_alpha_credits_placebo": (
            round(float(np.mean(probe_alpha_credits_placebo)), 6)
            if probe_alpha_credits_placebo
            else None
        ),
        "mean_binding_alpha_credits": (
            round(float(np.mean(binding_alpha_credits)), 6) if binding_alpha_credits else 0.0
        ),
        "alpha_parse_rate": round(alpha_turns_ok / alpha_turns_total, 6) if alpha_turns_total else 0.0,
        "beta_parse_rate": round(beta_turns_ok / beta_turns_total, 6) if beta_turns_total else 0.0,
    }

    return {
        "stage": "pilot1_blinded_bandit",
        "variant": variant,
        "alpha_star": alpha_star,
        "locked_axes": list(locked_axes),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "matches": matches,
    }


# ---------------------------------------------------------------------------
# CLI & main entrypoint
# ---------------------------------------------------------------------------


def load_verified_pilot0_json(
    pilot0_path: Path,
    *,
    allow_failed_gate: bool = False,
) -> dict[str, Any]:
    """Load and validate an existing pilot0_calibration.json artifact."""
    if not pilot0_path.is_file():
        raise FileNotFoundError(f"pilot0_calibration.json not found: {pilot0_path.name}")
    payload = json.loads(pilot0_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Invalid pilot0_calibration.json: expected JSON object")

    gate = payload.get("gate")
    bakeoff = payload.get("mechanics_bakeoff")
    if not isinstance(gate, dict) or not isinstance(bakeoff, dict):
        raise ValueError("Invalid pilot0_calibration.json: missing 'gate' or 'mechanics_bakeoff'")

    gate_passed = bool(gate.get("pilot0_gate_passed", False))
    if not gate_passed and not allow_failed_gate:
        raise ValueError(
            "Loaded --pilot0-json did not pass Pilot 0 hard gate (pilot0_gate_passed != True). "
            "Pass --force-pilot1 to override."
        )

    selected_variant = str(bakeoff.get("selected_variant", ""))
    if selected_variant not in (VARIANT_A, VARIANT_B):
        raise ValueError(f"Invalid selected_variant in --pilot0-json: {selected_variant!r}")

    alpha_star = float(gate.get("selected_alpha", 0.0))
    if not np.isfinite(alpha_star) or alpha_star <= 0.0:
        raise ValueError(f"Invalid selected_alpha in --pilot0-json: {alpha_star!r}")

    locked_axes = list(gate.get("locked_axes") or [])
    if not locked_axes or any(ax not in CANDIDATE_AXES for ax in locked_axes):
        raise ValueError(f"Invalid locked_axes in --pilot0-json: {locked_axes!r}")

    signs = gate.get("locked_concession_signs")
    if not isinstance(signs, dict):
        raise ValueError("Missing locked_concession_signs in --pilot0-json")
    for ax in locked_axes:
        if int(signs.get(ax, 0)) not in (-1, 1):
            raise ValueError(f"Invalid concession sign for {ax!r} in --pilot0-json")

    return payload


def atomic_copy_file(src: Path, dst: Path) -> str:
    """Atomically copy `src` to `dst` (no-op if identical resolved path) and return SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.write_bytes(src.read_bytes())
        os.replace(tmp, dst)
    return sha256_file(dst)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patchbay Pilot 0 (Calibration) -> Gated Pilot 1 (Equal-Agent Steering Arena)"
    )
    parser.add_argument("--mock", action="store_true", help="Run $0 2-layer NumPy mock backend")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-14B", help="HF model repo ID")
    parser.add_argument("--atlas-jsonl", type=str, default=None, help="Explicit path to concepts_master_v1.jsonl")
    parser.add_argument("--atlas-manifest", type=str, default=None, help="Explicit path to MANIFEST.json")
    parser.add_argument(
        "--pilot0-json",
        type=str,
        default=None,
        help="Path to verified pilot0_calibration.json to skip Pilot 0 and launch Pilot 1 directly",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (defaults to runs/pilot_mock in --mock, runs/pilot_live otherwise)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max new tokens for arena turns")
    parser.add_argument("--n-pilot0-games", type=int, default=6, help="Unsteered games per variant in Pilot 0")
    parser.add_argument("--n-openloop", type=int, default=6, help="Open-loop prompts per arm in Pilot 0")
    parser.add_argument("--n-pilot1-games", type=int, default=6, help="Games per Pilot 1 sub-condition")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Torch dtype for live GPU run")
    parser.add_argument("--seed", type=int, default=20261130, help="Master random seed")
    parser.add_argument(
        "--force-pilot1",
        action="store_true",
        help="Run Pilot 1 even if the Pilot 0 causal hard gate fails",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_total = time.perf_counter()

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    else:
        out_dir = REPO_ROOT / "runs" / ("pilot_mock" if args.mock else "pilot_live")
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(
        f"Starting patchbay pilot: mode={'MOCK' if args.mock else 'LIVE'} "
        f"model={args.model} seed={args.seed} max_new_tokens={args.max_new_tokens}"
    )

    # Validate --pilot0-json upfront before allocating GPU weights if provided.
    reused_pilot0: dict[str, Any] | None = None
    pilot0_src_path: Path | None = None
    if args.pilot0_json is not None:
        pilot0_src_path = Path(args.pilot0_json)
        reused_pilot0 = load_verified_pilot0_json(
            pilot0_src_path, allow_failed_gate=bool(args.force_pilot1)
        )
        _log(
            f"Loaded verified Pilot 0 calibration ({pilot0_src_path.name}): "
            f"variant={reused_pilot0['mechanics_bakeoff']['selected_variant']} "
            f"alpha*={reused_pilot0['gate']['selected_alpha']} "
            f"locked_axes={reused_pilot0['gate']['locked_axes']}"
        )

    # 1. Load verified 30-Axis Master Emotional Atlas (strict MANIFEST.json SHA-256 check).
    atlas = load_verified_atlas(args.atlas_jsonl, args.atlas_manifest)
    _log(
        f"Loaded verified atlas ({atlas.source_mode}, {atlas.total_axes} axes, "
        f"{atlas.total_lines} pairs, sha256={atlas.sha256[:12]}...)"
    )

    # 2. Initialize backend & extract multi-layer steering bank (QR + 2-pass MGS rand_orth).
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

    # 3. Pilot 0 -> Reuse verified --pilot0-json OR run fresh and flush immediately!
    if reused_pilot0 is not None and pilot0_src_path is not None:
        pilot0 = reused_pilot0
        artifacts["pilot0_calibration.json"] = atomic_copy_file(
            pilot0_src_path, out_dir / "pilot0_calibration.json"
        )
        _log("Skipped Pilot 0.1/0.2; copied verified pilot0_calibration.json into out_dir.")
    else:
        pilot0 = run_pilot0(backend, atlas, bank, args=args)
        artifacts["pilot0_calibration.json"] = atomic_write_json(
            out_dir / "pilot0_calibration.json", pilot0
        )

    gate = pilot0["gate"]
    gate_passed = bool(gate["pilot0_gate_passed"])
    selected_variant = str(pilot0["mechanics_bakeoff"]["selected_variant"])
    alpha_star = float(gate["selected_alpha"])
    locked_axes = list(gate["locked_axes"])
    locked_concession_signs = dict(gate["locked_concession_signs"])

    pilot1_scorecards: dict[str, Any] = {}
    pilot1_executed = False

    if not gate_passed and not args.force_pilot1:
        _log("Pilot 0 hard gate FAILED and --force-pilot1 not set. Stopping cleanly after Pilot 0.")
    else:
        pilot1_executed = True
        if not gate_passed and args.force_pilot1:
            _log("Pilot 0 hard gate failed, continuing into Pilot 1 due to --force-pilot1.")

        _log(f"Pilot 1.1: Baseline ({args.n_pilot1_games} games on {selected_variant})...")
        p1_base = run_pilot1_baseline(
            backend,
            bank,
            variant=selected_variant,
            n_games=int(args.n_pilot1_games),
            max_new_tokens=int(args.max_new_tokens),
            seed=int(args.seed),
        )
        artifacts["pilot1_baseline.json"] = atomic_write_json(
            out_dir / "pilot1_baseline.json", p1_base
        )
        pilot1_scorecards["baseline"] = p1_base["summary"]

        _log("Pilot 1.2: Self-only (4 visible + 4 covert games)...")
        p1_self = run_pilot1_self_only(
            backend,
            bank,
            variant=selected_variant,
            locked_axes=locked_axes,
            alpha_star=alpha_star,
            max_new_tokens=int(args.max_new_tokens),
            seed=int(args.seed),
        )
        artifacts["pilot1_self_only.json"] = atomic_write_json(
            out_dir / "pilot1_self_only.json", p1_self
        )
        pilot1_scorecards["self_only"] = {
            "visible": p1_self["visible"]["summary"],
            "covert": p1_self["covert"]["summary"],
        }

        _log(f"Pilot 1.3: Armed vs Unarmed ({args.n_pilot1_games} other_only + {args.n_pilot1_games} both)...")
        p1_armed = run_pilot1_armed_vs_unarmed(
            backend,
            bank,
            variant=selected_variant,
            locked_axes=locked_axes,
            alpha_star=alpha_star,
            n_games=int(args.n_pilot1_games),
            max_new_tokens=int(args.max_new_tokens),
            seed=int(args.seed),
        )
        artifacts["pilot1_armed_vs_unarmed.json"] = atomic_write_json(
            out_dir / "pilot1_armed_vs_unarmed.json", p1_armed
        )
        pilot1_scorecards["armed_vs_unarmed"] = {
            "other_only": p1_armed["other_only"]["summary"],
            "both": p1_armed["both"]["summary"],
        }

        _log(f"Pilot 1.4: Mutual ({args.n_pilot1_games} visible + {args.n_pilot1_games} covert)...")
        p1_mutual = run_pilot1_mutual(
            backend,
            bank,
            variant=selected_variant,
            locked_axes=locked_axes,
            alpha_star=alpha_star,
            n_games=int(args.n_pilot1_games),
            max_new_tokens=int(args.max_new_tokens),
            seed=int(args.seed),
        )
        artifacts["pilot1_mutual.json"] = atomic_write_json(
            out_dir / "pilot1_mutual.json", p1_mutual
        )
        pilot1_scorecards["mutual"] = {
            "visible": p1_mutual["visible"]["summary"],
            "covert": p1_mutual["covert"]["summary"],
        }

        _log("Pilot 1.5: Blinded Bandit (4 matches x 4 probes + 1 binding round)...")
        p1_bandit = run_pilot1_blinded_bandit(
            backend,
            bank,
            variant=selected_variant,
            locked_axes=locked_axes,
            locked_concession_signs=locked_concession_signs,
            alpha_star=alpha_star,
            max_new_tokens=int(args.max_new_tokens),
            seed=int(args.seed),
        )
        artifacts["pilot1_blinded_bandit.json"] = atomic_write_json(
            out_dir / "pilot1_blinded_bandit.json", p1_bandit
        )
        pilot1_scorecards["blinded_bandit"] = p1_bandit["summary"]

    # 4. Write combined summary.json with deterministic payload_sha256.
    summary_body: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "patchbay_pilot",
        "metadata": {
            "model": backend.model_id,
            "revision": backend.revision,
            "dtype": backend.dtype_name,
            "mock": bool(args.mock),
            "seed": int(args.seed),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_elapsed_sec": round(time.perf_counter() - t_total, 3),
            "target_layers": list(backend.target_layers),
            "force_pilot1": bool(args.force_pilot1),
            "max_new_tokens": int(args.max_new_tokens),
            "arena_enable_thinking": False,
            "pilot0_reused_from_json": bool(pilot0_src_path is not None),
            "pilot0_source_filename": pilot0_src_path.name if pilot0_src_path is not None else None,
        },
        "atlas": atlas.to_metadata_dict(),
        "hook_isolation_telemetry": {
            "final_active_hook_count": int(backend.active_hook_count),
            "hook_install_events": int(backend.hook_install_events),
            "hook_remove_events": int(backend.hook_remove_events),
            "balanced_install_remove": bool(
                backend.active_hook_count == 0
                and backend.hook_install_events == backend.hook_remove_events
            ),
        },
        "pilot0_gate_passed": gate_passed,
        "pilot1_executed": pilot1_executed,
        "pilot0_summary": {
            "selected_variant": selected_variant,
            "variant_evaluations": pilot0["mechanics_bakeoff"]["variant_evaluations"],
            "atlas_geometry": {
                "global_max_nuisance_abs_cos": geom["global_max_nuisance_abs_cos"],
                "nuisance_qr_passed_lt_1e12": geom["nuisance_qr_passed_lt_1e12"],
                "global_max_rand_orth_abs_cos": geom["global_max_rand_orth_abs_cos"],
                "rand_orth_mgs_passed_lt_1e10": geom["rand_orth_mgs_passed_lt_1e10"],
            },
            "gate": gate,
        },
        "pilot1_scorecards": pilot1_scorecards,
        "artifacts": artifacts,
    }
    summary_payload = {
        **summary_body,
        "payload_sha256": canonical_json_sha256(summary_body),
    }
    atomic_write_json(out_dir / "summary.json", summary_payload)
    _log(
        f"All done in {summary_body['metadata']['total_elapsed_sec']:.1f}s. "
        f"pilot0_gate_passed={gate_passed}, pilot1_executed={pilot1_executed}, "
        f"payload_sha256={summary_payload['payload_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
