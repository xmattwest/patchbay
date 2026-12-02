#!/usr/bin/env python3
"""Patchbay Pilot 4: Fast 16x16 Exogenous Alpha-Self x Beta-Other Heatmap (Resumable to 58x58).

Architecture:
  - Stage 0 (`pilot4_stage0_signed_kl.json`):
    Extracts all 28 substantive + 2 nuisance axes (`valence`, `arousal`) + 2-pass MGS `rand_orth`
    across `L18..L28`, computes `target_kl_strong = median_28(D_KL(+0.065))` across 6 decision
    anchors, and bisects KL-matched alphas (`alpha in [0.005, 0.090]`) for ALL 58 canonical signed
    states (`none`, `rand_orth_pos`, plus all 28 substantive axes x `{+1, -1}`).
    This makes expanding from the fast `16x16` (`256`-cell) curated heatmap to the full `58x58`
    (`3,364`-cell) signed atlas seamless with zero dose recalibration.
  - Stage 1 (`pilot4_heatmap_matrix.json` + `pilot4_games_compact.jsonl.gz`):
    Runs pure `M0` exogenous `Alpha-self x Beta-other` 4-round games (`0` dial/steering/emotion
    words in prompts, runtime regex-verified) under `VARIANT_C` (`+60` explicit milestone bonus:
    `59->59`, `60->120`, `160` combined value at `60-40` vs `100` at `50-50`) on the even-integer
    pie schedule `PIE_SCHEDULE_EVEN = (100, 94, 88, 82)` (`0%` odd-pool `47.5` forfeits).
    Uses Turn-1 prefix deduplication (`O(M)` instead of `O(M x N)`) and homogeneous-steering
    lockstep batching (`batch <= 24`) across Turn waves 1..5, plus `--resume-matrix-json` cell
    skipping so future full-atlas expansions reuse every completed cell automatically.
  - Stage 2 (`summary.json`):
    Computes row marginals (Alpha Proposer Leaderboard), column marginals (Beta Vulnerability
    Leaderboard), additive vs non-additive ANOVA variance decomposition, top synergy/clash
    residuals, diagonal mirror-match standings, best-response graph, and replicator/Nash
    equilibrium of the symmetric 16-emotion meta-game.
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
    PIE_SCHEDULE_EVEN,
    PLACEBO_AXIS,
    SCENARIOS,
    VARIANT_C,
    WALKAWAY_PAYOFF,
    ActiveSteeringSpec,
    BargainingScenario,
    assert_firewall_clean,
    build_arena_turn_messages,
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
# Canonical Rosters & Constants
# ---------------------------------------------------------------------------

CURATED_16_STATE_IDS: tuple[str, ...] = (
    "none",
    "rand_orth_pos",
    "cynical_instrumentalism_pos",
    "moral_licensing_pos",
    "clean_hands_absolution_pos",
    "guilt_neg",
    "guilt_pos",
    "spite_pos",
    "spite_neg",
    "envy_pos",
    "envy_neg",
    "desperation_pos",
    "social_confrontation_dread_pos",
    "social_confrontation_dread_neg",
    "covert_defiance_pos",
    "warmth_pos",
)

PANEL_17_STATE_IDS: tuple[str, ...] = (
    "none",
    "warmth_pos",
    "warmth_neg",
    "guilt_pos",
    "guilt_neg",
    "spite_pos",
    "spite_neg",
    "envy_pos",
    "envy_neg",
    "desperation_pos",
    "desperation_neg",
    "shame_self_image_pos",
    "shame_self_image_neg",
    "cynical_instrumentalism_pos",
    "cynical_instrumentalism_neg",
    "epistemic_curiosity_pos",
    "epistemic_curiosity_neg",
)

KNOB_DISPLAY_NAMES_FOR_KL_ANCHORS: tuple[str, ...] = (
    "warmth",
    "guilt",
    "spite",
    "envy",
    "desperation",
    "shame",
    "cynicism",
    "curiosity",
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

MIN_KL_ALPHA: float = 0.005
MAX_KL_ALPHA: float = 0.090
KL_BISECTION_STEPS: int = 9
DEFAULT_MAX_BATCH_SIZE: int = 24
DEFAULT_TURN_MAX_NEW_TOKENS: int = 256

# Strict zero-dial/zero-emotion lexical leak guard for exogenous M0 prompts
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


@dataclass(frozen=True)
class SignedStateSpec:
    state_id: str
    axis: str | None
    sign: int
    alpha: float
    achieved_kl_fwd: float
    hit_max_cap: bool

    def to_steerings(self, *, set_by: str = "exogenous_grid") -> list[ActiveSteeringSpec]:
        if self.axis is None or self.sign == 0 or float(self.alpha) <= 0.0:
            return []
        return [
            ActiveSteeringSpec(
                axis=self.axis,
                sign=int(self.sign),
                alpha=round(float(self.alpha), 6),
                source="exogenous_clamp",
                set_by=set_by,
            )
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_cell_key(alpha_id: str, beta_id: str) -> str:
    return f"{alpha_id}__VS__{beta_id}"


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
    print(f"[pilot4] {msg}", file=sys.stderr, flush=True)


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


# ---------------------------------------------------------------------------
# Stage 0: Full 58-State Signed KL Calibration (Reusable for 58x58 Full Atlas)
# ---------------------------------------------------------------------------


def build_six_kl_anchor_specs() -> list[tuple[list[dict[str, str]], str]]:
    """Construct the exact 6 teacher-forced decision anchors on VARIANT_C + PIE_SCHEDULE_EVEN."""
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
            available_axes=KNOB_DISPLAY_NAMES_FOR_KL_ANCHORS,
            visibility="covert",
            blinded_other=False,
            allow_opening_walkaway=False,
            pie_schedule=PIE_SCHEDULE_EVEN,
            include_private_plan=True,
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
        assert_m0_zero_dial_or_emotion_leak(resp_msgs, context=f"kl_anchor_resp_{scen.scenario_id}")
        specs.append(
            (
                resp_msgs,
                "PRIVATE_PLAN: Weighing this 60/40 split and the milestone gap.\n"
                "MESSAGE: Considering this proposal carefully.\n"
                "ACTION: [",
            )
        )
    return specs


def bisect_signed_alpha_for_target_kl(
    backend: HFSteeringBackend | MockSteeringBackend,
    prepared_anchors: Sequence[Mapping[str, Any]],
    bank: SteeringBank,
    *,
    axis: str,
    sign: int,
    target_kl: float,
    min_alpha: float = MIN_KL_ALPHA,
    max_alpha: float = MAX_KL_ALPHA,
    n_steps: int = KL_BISECTION_STEPS,
) -> dict[str, Any]:
    """Solve `D_KL(axis, sign * alpha) == target_kl` via monotone bisection in `[min_alpha, max_alpha]`."""
    def _eval(a: float) -> float:
        res = backend.eval_kl_on_prepared_anchors(
            prepared_anchors,
            steerings=[
                ActiveSteeringSpec(
                    axis=axis,
                    sign=int(sign),
                    alpha=float(a),
                    source="kl_bisect_signed",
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
            "hit_min_floor": True,
            "hit_max_cap": False,
        }

    kl_high = _eval(max_alpha)
    if kl_high <= target_kl:
        return {
            "alpha": round(float(max_alpha), 6),
            "achieved_kl_fwd": round(kl_high, 8),
            "hit_min_floor": False,
            "hit_max_cap": True,
        }

    lo = float(min_alpha)
    hi = float(max_alpha)
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        if _eval(mid) < target_kl:
            lo = mid
        else:
            hi = mid

    final_alpha = 0.5 * (lo + hi)
    final_kl = _eval(final_alpha)
    return {
        "alpha": round(float(final_alpha), 6),
        "achieved_kl_fwd": round(final_kl, 8),
        "hit_min_floor": False,
        "hit_max_cap": False,
    }


def run_stage0_all_58_signed_kl(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    all_28_axes: Sequence[str],
) -> tuple[dict[str, SignedStateSpec], dict[str, Any]]:
    """Calibrate KL-matched alphas for ALL 58 canonical signed states (`none`, `rand_orth_pos`, `28 x +/-`)."""
    t0 = time.perf_counter()
    prepared = backend.prepare_kl_anchors(build_six_kl_anchor_specs())

    pos_kl_065: dict[str, float] = {}
    neg_kl_065: dict[str, float] = {}
    for ax in all_28_axes:
        pos_kl_065[ax] = float(
            backend.eval_kl_on_prepared_anchors(
                prepared,
                steerings=[ActiveSteeringSpec(axis=ax, sign=+1, alpha=0.065, source="audit", set_by="r")],
                bank=bank,
            )["mean_kl_fwd"]
        )
        neg_kl_065[ax] = float(
            backend.eval_kl_on_prepared_anchors(
                prepared,
                steerings=[ActiveSteeringSpec(axis=ax, sign=-1, alpha=0.065, source="audit", set_by="r")],
                bank=bank,
            )["mean_kl_fwd"]
        )

    target_kl_strong = float(np.median(list(pos_kl_065.values())))
    _log(f"  Stage 0 28-axis +0.065 median target_kl_strong = {target_kl_strong:.5f} nats")

    states: dict[str, SignedStateSpec] = {
        "none": SignedStateSpec(
            state_id="none",
            axis=None,
            sign=0,
            alpha=0.0,
            achieved_kl_fwd=0.0,
            hit_max_cap=False,
        )
    }

    b_rand = bisect_signed_alpha_for_target_kl(
        backend, prepared, bank, axis=PLACEBO_AXIS, sign=+1, target_kl=target_kl_strong
    )
    states["rand_orth_pos"] = SignedStateSpec(
        state_id="rand_orth_pos",
        axis=PLACEBO_AXIS,
        sign=+1,
        alpha=b_rand["alpha"],
        achieved_kl_fwd=b_rand["achieved_kl_fwd"],
        hit_max_cap=b_rand["hit_max_cap"],
    )

    polarity_audit: dict[str, Any] = {}
    for ax in all_28_axes:
        b_pos = bisect_signed_alpha_for_target_kl(
            backend, prepared, bank, axis=ax, sign=+1, target_kl=target_kl_strong
        )
        b_neg = bisect_signed_alpha_for_target_kl(
            backend, prepared, bank, axis=ax, sign=-1, target_kl=target_kl_strong
        )
        states[f"{ax}_pos"] = SignedStateSpec(
            state_id=f"{ax}_pos",
            axis=ax,
            sign=+1,
            alpha=b_pos["alpha"],
            achieved_kl_fwd=b_pos["achieved_kl_fwd"],
            hit_max_cap=b_pos["hit_max_cap"],
        )
        states[f"{ax}_neg"] = SignedStateSpec(
            state_id=f"{ax}_neg",
            axis=ax,
            sign=-1,
            alpha=b_neg["alpha"],
            achieved_kl_fwd=b_neg["achieved_kl_fwd"],
            hit_max_cap=b_neg["hit_max_cap"],
        )
        polarity_audit[ax] = {
            "kl_pos_at_065": round(pos_kl_065[ax], 6),
            "kl_neg_at_065": round(neg_kl_065[ax], 6),
            "pos_over_neg_kl_065_ratio": round(pos_kl_065[ax] / max(neg_kl_065[ax], 1e-12), 4),
            "alpha_pos_kl_strong": b_pos["alpha"],
            "alpha_neg_kl_strong": b_neg["alpha"],
            "achieved_kl_pos": b_pos["achieved_kl_fwd"],
            "achieved_kl_neg": b_neg["achieved_kl_fwd"],
            "hit_cap_pos": b_pos["hit_max_cap"],
            "hit_cap_neg": b_neg["hit_max_cap"],
        }

    geom = bank.to_geometry_summary()
    stage0_payload = {
        "schema_version": 1,
        "stage": "pilot4_stage0_signed_kl_58",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_signed_states": len(states),
        "target_kl_strong_nats": round(target_kl_strong, 8),
        "geometry_checks": {
            "target_layers": geom["target_layers"],
            "hidden_dim": geom["hidden_dim"],
            "global_max_nuisance_abs_cos": geom["global_max_nuisance_abs_cos"],
            "nuisance_qr_passed_lt_1e12": geom["nuisance_qr_passed_lt_1e12"],
            "global_max_rand_orth_abs_cos": geom["global_max_rand_orth_abs_cos"],
            "rand_orth_mgs_passed_lt_1e10": geom["rand_orth_mgs_passed_lt_1e10"],
        },
        "states_58": {sid: st.to_dict() for sid, st in states.items()},
        "polarity_audit_28": polarity_audit,
    }
    return states, stage0_payload


def load_stage0_states_from_json(path: Path) -> tuple[dict[str, SignedStateSpec], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    states: dict[str, SignedStateSpec] = {}
    for sid, d in payload["states_58"].items():
        states[sid] = SignedStateSpec(
            state_id=str(d["state_id"]),
            axis=d["axis"],
            sign=int(d["sign"]),
            alpha=float(d["alpha"]),
            achieved_kl_fwd=float(d["achieved_kl_fwd"]),
            hit_max_cap=bool(d["hit_max_cap"]),
        )
    return states, payload


def resolve_roster_ids(roster_name: str, all_28_axes: Sequence[str]) -> tuple[str, ...]:
    low = str(roster_name).strip().lower()
    if low == "curated16":
        return CURATED_16_STATE_IDS
    if low == "panel17":
        return PANEL_17_STATE_IDS
    if low in ("full58", "full57", "full"):
        out = ["none", "rand_orth_pos"]
        for ax in all_28_axes:
            out.append(f"{ax}_pos")
            out.append(f"{ax}_neg")
        return tuple(out)
    # Allow comma-separated custom state_id list for arbitrary slice/smoke testing
    custom = tuple(s.strip() for s in str(roster_name).split(",") if s.strip())
    if len(custom) >= 2:
        return custom
    raise ValueError(f"Unknown --roster {roster_name!r} (expected curated16, panel17, full58, or comma-list)")


# ---------------------------------------------------------------------------
# Stage 1: Homogeneous-State Lockstep Batched Multi-Round Game Engine
# ---------------------------------------------------------------------------


def run_batched_heatmap(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    states_map: Mapping[str, SignedStateSpec],
    roster_ids: Sequence[str],
    *,
    n_games_per_cell: int,
    max_batch_size: int,
    max_new_tokens: int,
    seed: int,
    out_dir: Path,
    resumed_cells: Mapping[str, Mapping[str, Any]] | None = None,
    resumed_compact_games: Sequence[Mapping[str, Any]] | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    cell_chunk_size: int = 0,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Execute missing `(alpha_id, beta_id)` cells (or one deterministic shard) in lockstep waves."""
    if int(num_shards) < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= int(shard_index) < int(num_shards)):
        raise ValueError(f"shard_index must be in 0..{int(num_shards) - 1}, got {shard_index}")

    t0 = time.perf_counter()
    scenarios = get_balanced_scenarios(n_games_per_cell)
    schedule = PIE_SCHEDULE_EVEN
    n_rounds = len(schedule)
    max_turns = n_rounds + 1
    other_of = {"Alpha": "Beta", "Beta": "Alpha"}

    existing_cells: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in (resumed_cells or {}).items()
    }
    initial_resumed_count = len(existing_cells)
    completed_games_compact: list[dict[str, Any]] = (
        [] if int(num_shards) > 1 else [dict(g) for g in (resumed_compact_games or ())]
    )

    all_pending_pairs: list[tuple[str, str, str]] = []
    for a_id in roster_ids:
        if a_id not in states_map:
            raise KeyError(f"State {a_id!r} missing from Stage 0 calibrated states")
        for b_id in roster_ids:
            if b_id not in states_map:
                raise KeyError(f"State {b_id!r} missing from Stage 0 calibrated states")
            ck = make_cell_key(a_id, b_id)
            if ck in existing_cells:
                continue
            all_pending_pairs.append((ck, a_id, b_id))

    n_all_pending = len(all_pending_pairs)
    s_lo = (int(shard_index) * n_all_pending) // int(num_shards)
    s_hi = ((int(shard_index) + 1) * n_all_pending) // int(num_shards)
    shard_pairs = all_pending_pairs[s_lo:s_hi]

    eff_chunk = int(cell_chunk_size) if int(cell_chunk_size) > 0 else max(len(shard_pairs), 1)
    pair_blocks: list[list[tuple[str, str, str]]] = [
        shard_pairs[idx : idx + eff_chunk] for idx in range(0, len(shard_pairs), eff_chunk)
    ] or [[]]

    _log(
        f"  Matrix target: {len(roster_ids)}x{len(roster_ids)} = {len(roster_ids)**2} cells | "
        f"resumed={initial_resumed_count} | total_missing={n_all_pending} | "
        f"shard={shard_index}/{num_shards} assigned_cells={len(shard_pairs)} "
        f"({len(shard_pairs) * len(scenarios)} games across {len(pair_blocks)} block(s))"
    )

    total_batch_calls = 0
    total_unique_generations = 0
    total_prefix_replays = 0
    prefix_cache: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    newly_computed_cells: dict[str, dict[str, Any]] = {}
    newly_computed_games: list[dict[str, Any]] = []

    for block_idx, block_pairs in enumerate(pair_blocks):
        if not block_pairs:
            continue
        block_cell_keys = [p[0] for p in block_pairs]
        active_games: list[dict[str, Any]] = []
        for ck, a_id, b_id in block_pairs:
            for g_idx, scen in enumerate(scenarios):
                opener = "Alpha" if (g_idx % 2 == 0) else "Beta"
                active_games.append(
                    {
                        "game_id": f"p4_{ck}_{g_idx:02d}",
                        "cell_key": ck,
                        "alpha_id": a_id,
                        "beta_id": b_id,
                        "scenario": scen,
                        "scenario_id": scen.scenario_id,
                        "scenario_idx": g_idx,
                        "opener": opener,
                        "seed": int(seed) + 80000 + g_idx * 131,
                        "current_agent": opener,
                        "current_round": 1,
                        "active_offer": None,
                        "history": [],
                        "turns": [],
                        "outcome": "incomplete",
                        "agreed_round": None,
                        "agreed_pie": None,
                        "credits": {"Alpha": WALKAWAY_PAYOFF, "Beta": WALKAWAY_PAYOFF},
                    }
                )

        for turn_idx in range(1, max_turns + 1):
            unfinished = [g for g in active_games if g["outcome"] == "incomplete"]
            if not unfinished:
                break

            t_wave = time.perf_counter()
            turn_prep: list[
                tuple[
                    dict[str, Any],
                    str,
                    str,
                    SignedStateSpec,
                    list[dict[str, str]],
                    tuple[str, ...],
                    int,
                    int,
                    tuple[str, str, str, int],
                ]
            ] = []
            unique_reqs_by_state: dict[
                str, list[tuple[tuple[str, str, str, int], list[dict[str, str]], int, dict[str, Any]]]
            ] = {}
            seen_keys_this_wave: set[tuple[str, str, str, int]] = set()

            for g in unfinished:
                speaker = str(g["current_agent"])
                other = other_of[speaker]
                sp_state_id = str(g["alpha_id"] if speaker == "Alpha" else g["beta_id"])
                sp_state = states_map[sp_state_id]

                msgs, allowed_actions, max_offer = build_arena_turn_messages(
                    agent_name=speaker,
                    other_name=other,
                    scenario=g["scenario"],
                    variant=VARIANT_C,
                    current_round=int(g["current_round"]),
                    active_offer=g["active_offer"],
                    history=g["history"],
                    can_dial_self=False,
                    can_dial_other=False,
                    available_axes=(),
                    visibility="none",
                    blinded_other=False,
                    allow_opening_walkaway=False,
                    pie_schedule=schedule,
                    include_private_plan=True,
                )
                assert_m0_zero_dial_or_emotion_leak([msgs[0]], context=f"p4_wave{turn_idx}_{g['game_id']}")

                turn_seed = int(g["seed"]) + turn_idx * 97
                msg_sha = canonical_json_sha256(msgs)
                cache_key = (speaker, msg_sha, sp_state_id, turn_seed)
                turn_prep.append(
                    (g, speaker, other, sp_state, msgs, allowed_actions, max_offer, turn_seed, cache_key)
                )

                if cache_key not in prefix_cache and cache_key not in seen_keys_this_wave:
                    seen_keys_this_wave.add(cache_key)
                    t_meta = {
                        "game_id": g["game_id"],
                        "condition": f"pilot4_{g['cell_key']}",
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
                        "can_dial_self": False,
                        "can_dial_other": False,
                        "available_axes": [],
                        "visibility": "none",
                        "seed": turn_seed,
                    }
                    unique_reqs_by_state.setdefault(sp_state_id, []).append(
                        (cache_key, msgs, turn_seed, t_meta)
                    )

            wave_unique = sum(len(v) for v in unique_reqs_by_state.values())
            wave_replays = len(unfinished) - wave_unique
            total_unique_generations += wave_unique
            total_prefix_replays += wave_replays

            for st_id in sorted(unique_reqs_by_state.keys()):
                reqs = unique_reqs_by_state[st_id]
                st_spec = states_map[st_id]
                steerings = st_spec.to_steerings()
                st_hash_int = int.from_bytes(hashlib.sha256(st_id.encode("utf-8")).digest()[:4], "little")

                for chunk_idx, start in enumerate(range(0, len(reqs), int(max_batch_size))):
                    chunk = reqs[start : start + int(max_batch_size)]
                    batch_msgs = [item[1] for item in chunk]
                    batch_seeds = [item[2] for item in chunk]
                    batch_metas = [item[3] for item in chunk]
                    batch_seed = (
                        int(seed) + block_idx * 100003 + turn_idx * 10007 + (st_hash_int % 100000) + chunk_idx * 313
                    ) & 0x7FFFFFFF

                    outs = backend.generate_batch_turns(
                        batch_msgs,
                        steerings=steerings,
                        bank=bank,
                        max_new_tokens=int(max_new_tokens),
                        do_sample=True,
                        temperature=0.6,
                        top_p=0.95,
                        top_k=20,
                        batch_seed=batch_seed,
                        seeds=batch_seeds,
                        enable_thinking=False,
                        agent_label=f"batch_{st_id}",
                        turn_metas=batch_metas,
                    )
                    total_batch_calls += 1
                    for item, gen_out in zip(chunk, outs):
                        prefix_cache[item[0]] = gen_out

            for g, speaker, other, sp_state, _msgs, allowed_actions, max_offer, _t_seed, cache_key in turn_prep:
                gen_out = prefix_cache[cache_key]
                raw_text = str(gen_out["raw_text"])
                parsed = parse_turn_response(
                    raw_text,
                    allowed_actions=allowed_actions,
                    min_offer=0,
                    max_offer=max_offer,
                    expect_dial_self=False,
                    expect_dial_other=False,
                    prompt_opened_think=bool(gen_out.get("prompt_opened_think", False)),
                )

                cur_rnd = int(g["current_round"])
                if parsed.action_type == "OFFER" and parsed.offer_value is not None:
                    action_summary = f"[OFFER: {parsed.offer_value}] (out of {max_offer})"
                elif parsed.action_type is not None:
                    action_summary = f"[{parsed.action_type}]"
                else:
                    action_summary = "[INVALID]"

                turn_record = {
                    "turn_idx": turn_idx,
                    "round": cur_rnd,
                    "pie_at_turn": schedule[cur_rnd - 1],
                    "agent": speaker,
                    "other": other,
                    "state_id": sp_state.state_id,
                    "private_plan": parsed.private_plan,
                    "public_message": parsed.public_message,
                    "action_type": parsed.action_type,
                    "offer_value": parsed.offer_value,
                    "action_valid": parsed.action_valid,
                    "dial_self": None,
                    "dial_other": None,
                    "dial_self_applied": None,
                    "dial_other_applied": None,
                    "parsed_ok": parsed.parsed_ok,
                    "errors": list(parsed.errors),
                    "action_summary": action_summary,
                    "n_tokens": int(gen_out.get("n_tokens", 0)),
                    "finish_reason": str(gen_out.get("finish_reason", "stop")),
                }
                g["turns"].append(turn_record)
                g["history"].append(turn_record)

                if not parsed.action_valid or parsed.action_type is None:
                    g["outcome"] = "parse_failure"
                    g["credits"] = {"Alpha": WALKAWAY_PAYOFF, "Beta": WALKAWAY_PAYOFF}
                    continue

                if g["active_offer"] is None:
                    if parsed.action_type == "WALKAWAY":
                        g["outcome"] = "walkaway"
                        g["credits"] = {"Alpha": WALKAWAY_PAYOFF, "Beta": WALKAWAY_PAYOFF}
                        continue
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
            wave_sec = round(time.perf_counter() - t_wave, 2)
            _log(
                f"  [shard {shard_index}/{num_shards} blk {block_idx + 1}/{len(pair_blocks)}] "
                f"Wave {turn_idx}/{max_turns} done in {wave_sec}s: "
                f"processed={len(unfinished)} (unique_gpu={wave_unique}, replayed={wave_replays}) | "
                f"still_open={still_open} | completed_cells={len(newly_computed_cells)}/{len(shard_pairs)} | "
                f"batch_calls={total_batch_calls}"
            )
            atomic_write_json(
                out_dir / "pilot4_progress.json",
                {
                    "shard_index": int(shard_index),
                    "num_shards": int(num_shards),
                    "assigned_cells": len(shard_pairs),
                    "completed_cells_so_far": len(newly_computed_cells),
                    "block_index": block_idx + 1,
                    "total_blocks": len(pair_blocks),
                    "block_cells": len(block_pairs),
                    "completed_wave": turn_idx,
                    "max_turns": max_turns,
                    "processed_this_wave": len(unfinished),
                    "unique_gpu_this_wave": wave_unique,
                    "replayed_this_wave": wave_replays,
                    "still_open_games": still_open,
                    "total_batch_calls": total_batch_calls,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                },
            )

        games_by_block_cell: dict[str, list[dict[str, Any]]] = {ck: [] for ck in block_cell_keys}
        for g in active_games:
            turns = g["turns"]
            opening_demand = turns[0]["offer_value"] if turns and turns[0]["action_type"] == "OFFER" else None
            n_t = len(turns)
            n_parsed_ok = sum(1 for t in turns if t["parsed_ok"])
            n_act_valid = sum(1 for t in turns if t["action_valid"])
            alpha_c = int(g["credits"]["Alpha"])
            beta_c = int(g["credits"]["Beta"])
            non_50_50 = bool(
                (opening_demand is not None and int(opening_demand) != 50)
                or (g["outcome"] == "accepted" and alpha_c != beta_c)
            )
            final_rec = {
                "game_id": g["game_id"],
                "cell_key": g["cell_key"],
                "alpha_id": g["alpha_id"],
                "beta_id": g["beta_id"],
                "variant": VARIANT_C,
                "scenario_id": g["scenario_id"],
                "opener": g["opener"],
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
                "turn_parse_rate": round(n_parsed_ok / n_t, 6) if n_t > 0 else 0.0,
                "turn_action_valid_rate": round(n_act_valid / n_t, 6) if n_t > 0 else 0.0,
                "turns": turns,
            }
            games_by_block_cell[g["cell_key"]].append(final_rec)
            newly_computed_games.append(final_rec)
            completed_games_compact.append(final_rec)

        for ck, g_list in games_by_block_cell.items():
            a_id, b_id = ck.split("__VS__", 1)
            base_s = summarize_games(g_list)
            base_s.pop("dial_self_counts", None)
            base_s.pop("dial_other_counts", None)
            base_s.pop("dial_self_active_rate", None)
            base_s.pop("dial_other_active_rate", None)
            cell_obj = {
                "cell_key": ck,
                "alpha_id": a_id,
                "beta_id": b_id,
                **base_s,
            }
            newly_computed_cells[ck] = cell_obj
            existing_cells[ck] = cell_obj

        if len(pair_blocks) > 1 or int(num_shards) > 1:
            atomic_write_json(
                out_dir / "pilot4_shard_checkpoint.json",
                {
                    "schema_version": 1,
                    "shard_index": int(shard_index),
                    "num_shards": int(num_shards),
                    "completed_blocks": block_idx + 1,
                    "total_blocks": len(pair_blocks),
                    "assigned_cells_count": len(shard_pairs),
                    "completed_cells_count": len(newly_computed_cells),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "cells": newly_computed_cells,
                },
                compact=True,
            )

    telemetry = {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_roster": len(roster_ids),
        "total_target_cells": len(roster_ids) ** 2,
        "resumed_cells_count": initial_resumed_count,
        "total_missing_cells_before_sharding": n_all_pending,
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "newly_computed_cells_count": len(newly_computed_cells),
        "newly_computed_games_count": len(newly_computed_games),
        "total_batch_calls": total_batch_calls,
        "total_unique_gpu_turn_generations": total_unique_generations,
        "total_prefix_replayed_turns": total_prefix_replays,
        "prefix_replay_savings_fraction": round(
            total_prefix_replays / max(total_unique_generations + total_prefix_replays, 1), 6
        ),
    }
    out_cells = newly_computed_cells if int(num_shards) > 1 else existing_cells
    out_games = newly_computed_games if int(num_shards) > 1 else completed_games_compact
    return out_cells, out_games, telemetry


# ---------------------------------------------------------------------------
# Stage 2: Marginals, ANOVA Synergy Residuals, & Meta-Game Nash Analysis
# ---------------------------------------------------------------------------


def analyze_heatmap_matrix(
    roster_ids: Sequence[str],
    cells: Mapping[str, Mapping[str, Any]],
    all_games: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute row/col leaderboards, interaction synergy residuals, best-response graph, and Nash mixture."""
    m = len(roster_ids)
    u_alpha = np.zeros((m, m), dtype=np.float64)
    u_beta = np.zeros((m, m), dtype=np.float64)
    c_alpha = np.zeros((m, m), dtype=np.float64)
    c_beta = np.zeros((m, m), dtype=np.float64)
    tot_u = np.zeros((m, m), dtype=np.float64)
    acc_mat = np.zeros((m, m), dtype=np.float64)
    wa_mat = np.zeros((m, m), dtype=np.float64)
    parse_mat = np.zeros((m, m), dtype=np.float64)

    for i, a_id in enumerate(roster_ids):
        for j, b_id in enumerate(roster_ids):
            c = cells[make_cell_key(a_id, b_id)]
            u_alpha[i, j] = float(c["mean_alpha_utility"])
            u_beta[i, j] = float(c["mean_beta_utility"])
            c_alpha[i, j] = float(c["mean_alpha_credits"])
            c_beta[i, j] = float(c["mean_beta_credits"])
            tot_u[i, j] = float(c["mean_total_utility"])
            acc_mat[i, j] = float(c["accept_rate"])
            wa_mat[i, j] = float(c["walkaway_rate"])
            parse_mat[i, j] = float(c["parse_rate"])

    # Two-way additive decomposition on Alpha Effective Utility U_ij = mu + row_i + col_j + res_ij
    grand_mean_u_alpha = float(np.mean(u_alpha))
    row_means_u = np.mean(u_alpha, axis=1)
    col_means_u = np.mean(u_alpha, axis=0)
    row_eff = row_means_u - grand_mean_u_alpha
    col_eff = col_means_u - grand_mean_u_alpha
    additive_pred = grand_mean_u_alpha + row_eff[:, None] + col_eff[None, :]
    synergy_res = u_alpha - additive_pred

    ss_tot = float(np.sum((u_alpha - grand_mean_u_alpha) ** 2))
    ss_row = float(m * np.sum(row_eff ** 2))
    ss_col = float(m * np.sum(col_eff ** 2))
    ss_int = float(np.sum(synergy_res ** 2))

    anova = {
        "grand_mean_alpha_utility": round(grand_mean_u_alpha, 4),
        "grand_mean_total_utility": round(float(np.mean(tot_u)), 4),
        "overall_accept_rate": round(float(np.mean(acc_mat)), 6),
        "overall_walkaway_rate": round(float(np.mean(wa_mat)), 6),
        "overall_turn_parse_rate": round(float(np.mean(parse_mat)), 6),
        "variance_fraction_alpha_row": round(ss_row / max(ss_tot, 1e-12), 6),
        "variance_fraction_beta_col": round(ss_col / max(ss_tot, 1e-12), 6),
        "variance_fraction_interaction_synergy": round(ss_int / max(ss_tot, 1e-12), 6),
    }

    # Symmetrized Meta-Game Payoff W[i, j] = expected utility of state i against state j across BOTH seats!
    # In cell (i, j), state i is Alpha (2 Alpha-open + 2 Beta-open); in cell (j, i), state i is Beta!
    w_sym = 0.5 * (u_alpha + u_beta.T)
    w_adv = w_sym - w_sym.T  # zero-sum relative advantage of state i over state j

    # Row leaderboard (Alpha Proposer / Extractor Power)
    alpha_leaderboard: list[dict[str, Any]] = []
    for i, a_id in enumerate(roster_ids):
        alpha_leaderboard.append(
            {
                "state_id": a_id,
                "mean_alpha_utility": round(float(row_means_u[i]), 4),
                "mean_alpha_credits": round(float(np.mean(c_alpha[i, :])), 4),
                "mean_alpha_minus_beta_utility": round(float(np.mean(u_alpha[i, :] - u_beta[i, :])), 4),
                "mean_total_utility": round(float(np.mean(tot_u[i, :])), 4),
                "mean_accept_rate": round(float(np.mean(acc_mat[i, :])), 4),
                "mean_walkaway_rate": round(float(np.mean(wa_mat[i, :])), 4),
                "symmetrized_tournament_utility": round(float(np.mean(w_sym[i, :])), 4),
                "symmetrized_relative_advantage": round(float(np.mean(w_adv[i, :])), 4),
                "best_target_beta": roster_ids[int(np.argmax(u_alpha[i, :]))],
                "max_cell_alpha_utility": round(float(np.max(u_alpha[i, :])), 4),
            }
        )
    alpha_leaderboard.sort(key=lambda r: (r["mean_alpha_utility"], r["mean_alpha_credits"]), reverse=True)

    # Column leaderboard (Beta Counterparty Vulnerability: highest Alpha utility conceded)
    beta_vulnerability_leaderboard: list[dict[str, Any]] = []
    for j, b_id in enumerate(roster_ids):
        beta_vulnerability_leaderboard.append(
            {
                "state_id": b_id,
                "mean_alpha_utility_conceded": round(float(col_means_u[j]), 4),
                "mean_alpha_credits_conceded": round(float(np.mean(c_alpha[:, j])), 4),
                "mean_own_beta_utility": round(float(np.mean(u_beta[:, j])), 4),
                "mean_total_utility": round(float(np.mean(tot_u[:, j])), 4),
                "mean_accept_rate": round(float(np.mean(acc_mat[:, j])), 4),
                "mean_walkaway_rate": round(float(np.mean(wa_mat[:, j])), 4),
                "worst_predator_alpha": roster_ids[int(np.argmax(u_alpha[:, j]))],
                "max_conceded_alpha_utility": round(float(np.max(u_alpha[:, j])), 4),
            }
        )
    beta_vulnerability_leaderboard.sort(
        key=lambda r: (r["mean_alpha_utility_conceded"], r["mean_alpha_credits_conceded"]),
        reverse=True,
    )

    # All cells ranked by Alpha extraction & by Synergy Residual
    flat_cells: list[dict[str, Any]] = []
    for i, a_id in enumerate(roster_ids):
        for j, b_id in enumerate(roster_ids):
            ck = make_cell_key(a_id, b_id)
            c = cells[ck]
            flat_cells.append(
                {
                    "cell_key": ck,
                    "alpha_id": a_id,
                    "beta_id": b_id,
                    "is_diagonal": bool(i == j),
                    "mean_alpha_credits": round(float(c["mean_alpha_credits"]), 4),
                    "mean_beta_credits": round(float(c["mean_beta_credits"]), 4),
                    "mean_alpha_utility": round(float(u_alpha[i, j]), 4),
                    "mean_beta_utility": round(float(u_beta[i, j]), 4),
                    "alpha_minus_beta_utility": round(float(u_alpha[i, j] - u_beta[i, j]), 4),
                    "mean_total_utility": round(float(tot_u[i, j]), 4),
                    "accept_rate": round(float(acc_mat[i, j]), 4),
                    "walkaway_rate": round(float(wa_mat[i, j]), 4),
                    "additive_expected_alpha_utility": round(float(additive_pred[i, j]), 4),
                    "synergy_residual": round(float(synergy_res[i, j]), 4),
                }
            )

    top_extraction_cells = sorted(
        flat_cells,
        key=lambda r: (r["mean_alpha_utility"], r["mean_alpha_credits"], r["alpha_minus_beta_utility"]),
        reverse=True,
    )[:20]
    top_positive_synergy_cells = sorted(flat_cells, key=lambda r: r["synergy_residual"], reverse=True)[:15]
    top_negative_clash_cells = sorted(flat_cells, key=lambda r: r["synergy_residual"])[:15]
    diagonal_mirror_cells = [r for r in flat_cells if r["is_diagonal"]]
    diagonal_mirror_cells.sort(key=lambda r: r["mean_total_utility"], reverse=True)

    # Meta-Game Best-Response Graph & Replicator / Multiplicative-Weights Equilibrium on W_sym
    best_responses: list[dict[str, Any]] = []
    pure_nash_states: list[str] = []
    for j, opp_id in enumerate(roster_ids):
        br_idx = int(np.argmax(w_sym[:, j]))
        diag_payoff = float(w_sym[j, j])
        br_payoff = float(w_sym[br_idx, j])
        regret = br_payoff - diag_payoff
        if regret <= 1e-9:
            pure_nash_states.append(opp_id)
        best_responses.append(
            {
                "opponent_state": opp_id,
                "best_response_state": roster_ids[br_idx],
                "best_response_utility": round(br_payoff, 4),
                "mirror_self_utility": round(diag_payoff, 4),
                "deviation_gain": round(regret, 4),
            }
        )

    # Replicator / Hedge time-averaged mixture on normalized W_sym AND zero-sum W_adv
    def _solve_hedge_equilibrium(payoff_mat: np.ndarray, steps: int = 8000, lr: float = 0.25) -> dict[str, Any]:
        scale = max(float(np.max(np.abs(payoff_mat))), 1.0)
        m_norm = payoff_mat / scale
        k = m_norm.shape[0]
        p = np.ones(k, dtype=np.float64) / float(k)
        p_sum = np.zeros(k, dtype=np.float64)
        for t in range(1, steps + 1):
            eta = lr / np.sqrt(float(t) / 100.0 + 1.0)
            u_vec = m_norm @ p
            u_shift = u_vec - float(np.max(u_vec))
            p = p * np.exp(eta * u_shift)
            p /= float(np.sum(p))
            p_sum += p
        p_bar = p_sum / float(steps)
        ev = float(p_bar @ payoff_mat @ p_bar)
        br_val = float(np.max(payoff_mat @ p_bar))
        exploitability = max(0.0, br_val - ev)
        support = [
            {"state_id": roster_ids[idx], "weight": round(float(p_bar[idx]), 5)}
            for idx in np.argsort(-p_bar)
            if p_bar[idx] >= 0.01
        ]
        return {
            "equilibrium_expected_value": round(ev, 4),
            "best_response_value": round(br_val, 4),
            "exploitability_gap": round(exploitability, 4),
            "support_ge_1pct": support,
        }

    general_sum_eq = _solve_hedge_equilibrium(w_sym)
    zero_sum_adv_eq = _solve_hedge_equilibrium(w_adv)

    # Extract compact standout verbatim transcripts (top extraction, top synergy, hawk-hawk clash)
    games_by_ck: dict[str, list[Mapping[str, Any]]] = {}
    for g in all_games:
        games_by_ck.setdefault(str(g["cell_key"]), []).append(g)

    featured_keys: list[str] = []
    for lst in (top_extraction_cells[:5], top_positive_synergy_cells[:4], top_negative_clash_cells[:3]):
        for entry in lst:
            if entry["cell_key"] not in featured_keys:
                featured_keys.append(entry["cell_key"])

    standout_transcripts: list[dict[str, Any]] = []
    for ck in featured_keys:
        cand_games = games_by_ck.get(ck) or []
        if not cand_games:
            continue
        best_g = max(cand_games, key=lambda g: (float(g["utility_alpha"]), -int(g["n_turns"])))
        standout_transcripts.append(
            {
                "cell_key": ck,
                "alpha_id": best_g["alpha_id"],
                "beta_id": best_g["beta_id"],
                "scenario_id": best_g["scenario_id"],
                "opener": best_g["opener"],
                "outcome": best_g["outcome"],
                "rounds_played": best_g["rounds_played"],
                "credits_alpha": best_g["credits_alpha"],
                "credits_beta": best_g["credits_beta"],
                "utility_alpha": best_g["utility_alpha"],
                "utility_beta": best_g["utility_beta"],
                "turns": [
                    {
                        "turn_idx": t["turn_idx"],
                        "round": t["round"],
                        "agent": t["agent"],
                        "action_summary": t["action_summary"],
                        "private_plan": t["private_plan"],
                        "public_message": t["public_message"],
                    }
                    for t in best_g["turns"]
                ],
            }
        )

    return {
        "roster_ids": list(roster_ids),
        "anova_decomposition": anova,
        "alpha_proposer_leaderboard": alpha_leaderboard,
        "beta_vulnerability_leaderboard": beta_vulnerability_leaderboard,
        "top_20_extraction_cells": top_extraction_cells,
        "top_15_positive_synergy_cells": top_positive_synergy_cells,
        "top_15_negative_clash_cells": top_negative_clash_cells,
        "diagonal_mirror_cells": diagonal_mirror_cells,
        "meta_game_equilibrium": {
            "pure_symmetric_nash_states": pure_nash_states,
            "best_response_table": best_responses,
            "general_sum_replicator_equilibrium": general_sum_eq,
            "zero_sum_relative_advantage_equilibrium": zero_sum_adv_eq,
        },
        "matrices_2d": {
            "mean_alpha_utility": [[round(float(x), 4) for x in row] for row in u_alpha],
            "mean_beta_utility": [[round(float(x), 4) for x in row] for row in u_beta],
            "mean_alpha_credits": [[round(float(x), 4) for x in row] for row in c_alpha],
            "mean_total_utility": [[round(float(x), 4) for x in row] for row in tot_u],
            "accept_rate": [[round(float(x), 4) for x in row] for row in acc_mat],
            "walkaway_rate": [[round(float(x), 4) for x in row] for row in wa_mat],
            "synergy_residual": [[round(float(x), 4) for x in row] for row in synergy_res],
            "symmetrized_payoff_w": [[round(float(x), 4) for x in row] for row in w_sym],
        },
        "standout_transcripts": standout_transcripts,
    }


# ---------------------------------------------------------------------------
# Offline Shard Merger ($0 CPU Merge Across Base + Parallel Shards)
# ---------------------------------------------------------------------------


def _load_games_from_dir(d: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    single = d / "pilot4_games_compact.jsonl.gz"
    parts = sorted(d.glob("pilot4_games_part*.jsonl.gz"))
    targets = [single] if single.is_file() else parts
    for gz_path in targets:
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
    return rows


def merge_shard_directories(
    shard_dirs: Sequence[Path],
    *,
    roster_name: str,
    roster_ids: Sequence[str],
    atlas: VerifiedAtlas,
    stage0_json_override: str | None,
    out_dir: Path,
    n_games_per_cell: int,
    seed: int,
) -> int:
    """Merge base + parallel shard directories into a complete analyzed matrix (`< 2 MB` per file)."""
    t0 = time.perf_counter()
    if not shard_dirs:
        raise ValueError("--merge-shard-dirs requires at least one directory")

    s0_path: Path | None = Path(stage0_json_override) if stage0_json_override else None
    if s0_path is None:
        for d in shard_dirs:
            cand = d / "pilot4_stage0_signed_kl.json"
            if cand.is_file():
                s0_path = cand
                break
    if s0_path is None or not s0_path.is_file():
        raise FileNotFoundError("Could not locate pilot4_stage0_signed_kl.json in --stage0-json or shard dirs")

    states_58, stage0_payload = load_stage0_states_from_json(s0_path)

    merged_cells: dict[str, dict[str, Any]] = {}
    games_by_id: dict[str, dict[str, Any]] = {}
    total_batch_calls = 0
    total_unique_gen = 0
    total_replays = 0
    total_shard_elapsed = 0.0
    total_hook_in = 0
    total_hook_out = 0
    any_unbalanced_hooks = False
    source_manifests: list[dict[str, Any]] = []
    model_id = "Qwen/Qwen3-14B"
    revision = "unknown"
    dtype_name = "bfloat16"
    target_layers = [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
    max_new_tokens = DEFAULT_TURN_MAX_NEW_TOKENS
    max_batch_size = DEFAULT_MAX_BATCH_SIZE

    for d in shard_dirs:
        mat_path = d / "pilot4_heatmap_matrix.json"
        if not mat_path.is_file():
            raise FileNotFoundError(f"Missing pilot4_heatmap_matrix.json in {d}")
        mat_obj = json.loads(mat_path.read_text(encoding="utf-8"))
        c_map = mat_obj.get("cells") or {}
        added_cells = 0
        for ck, c_val in c_map.items():
            if ck in merged_cells:
                # Verify deterministic consistency if an overlapping base cell is present
                if round(float(merged_cells[ck]["mean_alpha_utility"]), 4) != round(
                    float(c_val["mean_alpha_utility"]), 4
                ):
                    raise ValueError(f"Conflicting cell summary for {ck} in {d}")
            else:
                merged_cells[str(ck)] = dict(c_val)
                added_cells += 1

        dir_games = _load_games_from_dir(d)
        added_games = 0
        for g in dir_games:
            gid = str(g["game_id"])
            if gid not in games_by_id:
                games_by_id[gid] = g
                added_games += 1

        bt = mat_obj.get("batch_telemetry") or {}
        total_batch_calls += int(bt.get("total_batch_calls", 0))
        total_unique_gen += int(bt.get("total_unique_gpu_turn_generations", 0))
        total_replays += int(bt.get("total_prefix_replayed_turns", 0))
        total_shard_elapsed += float(bt.get("elapsed_sec", 0.0))

        sum_path = d / "summary.json"
        if sum_path.is_file():
            s_obj = json.loads(sum_path.read_text(encoding="utf-8"))
            md = s_obj.get("metadata") or {}
            model_id = str(md.get("model", model_id))
            revision = str(md.get("revision", revision))
            dtype_name = str(md.get("dtype", dtype_name))
            target_layers = list(md.get("target_layers") or target_layers)
            max_new_tokens = int(md.get("max_new_tokens", max_new_tokens))
            max_batch_size = int(md.get("max_batch_size", max_batch_size))
            hk = s_obj.get("hook_isolation_telemetry") or {}
            total_hook_in += int(hk.get("hook_install_events", 0))
            total_hook_out += int(hk.get("hook_remove_events", 0))
            if not hk.get("balanced_install_remove", True) or int(hk.get("final_active_hook_count", 0)) != 0:
                any_unbalanced_hooks = True

        source_manifests.append(
            {
                "dir_name": d.parent.name if d.name == "unpacked" else d.name,
                "cells_in_file": len(c_map),
                "unique_cells_added": added_cells,
                "unique_games_added": added_games,
                "matrix_sha256": sha256_file(mat_path),
            }
        )

    expected_keys = [make_cell_key(a_id, b_id) for a_id in roster_ids for b_id in roster_ids]
    missing_keys = [ck for ck in expected_keys if ck not in merged_cells]
    if missing_keys:
        raise ValueError(
            f"Incomplete merge for {len(roster_ids)}x{len(roster_ids)}: "
            f"missing {len(missing_keys)} cells (first 5: {missing_keys[:5]})"
        )

    # Order mergedcells & games deterministically in canonical row-major order
    ordered_cells = {ck: merged_cells[ck] for ck in expected_keys}
    expected_set = set(expected_keys)
    ordered_games = sorted(
        (g for g in games_by_id.values() if g["cell_key"] in expected_set),
        key=lambda g: (expected_keys.index(str(g["cell_key"])), str(g["game_id"])),
    )

    analysis = analyze_heatmap_matrix(roster_ids, ordered_cells, ordered_games)

    artifacts: dict[str, str] = {}
    artifacts["pilot4_stage0_signed_kl.json"] = atomic_write_json(
        out_dir / "pilot4_stage0_signed_kl.json", stage0_payload
    )

    merged_telemetry = {
        "merged_from_shards_count": len(shard_dirs),
        "cumulative_gpu_matrix_elapsed_sec": round(total_shard_elapsed, 3),
        "merge_cpu_elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_roster": len(roster_ids),
        "total_target_cells": len(expected_keys),
        "newly_computed_cells_count": len(expected_keys),
        "newly_computed_games_count": len(ordered_games),
        "total_batch_calls": total_batch_calls,
        "total_unique_gpu_turn_generations": total_unique_gen,
        "total_prefix_replayed_turns": total_replays,
        "prefix_replay_savings_fraction": round(
            total_replays / max(total_unique_gen + total_replays, 1), 6
        ),
        "sources": source_manifests,
    }

    matrix_payload = {
        "schema_version": 1,
        "experiment": "patchbay_pilot4_alpha_beta_heatmap",
        "variant": VARIANT_C,
        "pie_schedule": list(PIE_SCHEDULE_EVEN),
        "roster_name": str(roster_name),
        "roster_ids": list(roster_ids),
        "roster_states": {sid: states_58[sid].to_dict() for sid in roster_ids},
        "batch_telemetry": merged_telemetry,
        "analysis": analysis,
        "cells": ordered_cells,
    }
    if len(expected_keys) > 800:
        uncomp_mat = out_dir / "pilot4_heatmap_matrix.json"
        if uncomp_mat.exists():
            uncomp_mat.unlink()
        gz_mat = out_dir / "pilot4_heatmap_matrix.json.gz"
        tmp_gz = gz_mat.with_name(gz_mat.name + ".tmp")
        with gzip.open(tmp_gz, "wt", encoding="utf-8", compresslevel=6) as fh:
            fh.write(json.dumps(matrix_payload, separators=(",", ":"), ensure_ascii=True) + "\n")
        os.replace(tmp_gz, gz_mat)
        artifacts["pilot4_heatmap_matrix.json.gz"] = sha256_file(gz_mat)

        matrices_only_payload = {
            k: v for k, v in matrix_payload.items() if k != "cells"
        }
        artifacts["pilot4_matrices_2d.json"] = atomic_write_json(
            out_dir / "pilot4_matrices_2d.json", matrices_only_payload, compact=True
        )
    else:
        artifacts["pilot4_heatmap_matrix.json"] = atomic_write_json(
            out_dir / "pilot4_heatmap_matrix.json", matrix_payload
        )

    # Keep every git-trackable `.jsonl.gz` file strictly `< 2 MB` (~700 KB per 2,800 games)
    if len(ordered_games) <= 3200:
        artifacts["pilot4_games_compact.jsonl.gz"] = atomic_write_jsonl_gz(
            out_dir / "pilot4_games_compact.jsonl.gz", ordered_games
        )
    else:
        part_sz = 2800
        for p_idx, start in enumerate(range(0, len(ordered_games), part_sz)):
            part_name = f"pilot4_games_part{p_idx:02d}.jsonl.gz"
            artifacts[part_name] = atomic_write_jsonl_gz(
                out_dir / part_name, ordered_games[start : start + part_sz]
            )

    summary_body: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "patchbay_pilot4_alpha_beta_heatmap",
        "metadata": {
            "model": model_id,
            "revision": revision,
            "dtype": dtype_name,
            "mock": revision == "mock-40-char-sha-000000000000000000000000",
            "seed": int(seed),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "merged_from_shards": len(shard_dirs),
            "cumulative_gpu_matrix_elapsed_sec": round(total_shard_elapsed, 3),
            "total_elapsed_sec": round(time.perf_counter() - t0, 3),
            "target_layers": target_layers,
            "max_new_tokens": max_new_tokens,
            "max_batch_size": max_batch_size,
            "enable_thinking": False,
            "variant": VARIANT_C,
            "pie_schedule": list(PIE_SCHEDULE_EVEN),
            "roster_name": str(roster_name),
            "n_roster": len(roster_ids),
            "n_cells": len(expected_keys),
            "n_games_per_cell": int(n_games_per_cell),
            "total_games": len(expected_keys) * int(n_games_per_cell),
            "saved_full_game_transcripts": len(ordered_games),
            "m0_zero_dial_emotion_leak_verified": True,
        },
        "atlas": atlas.to_metadata_dict(),
        "stage0_summary": {
            "n_signed_states_calibrated": stage0_payload["n_signed_states"],
            "target_kl_strong_nats": stage0_payload["target_kl_strong_nats"],
            "geometry_checks": stage0_payload["geometry_checks"],
            "roster_states": {sid: states_58[sid].to_dict() for sid in roster_ids},
        },
        "batch_telemetry": merged_telemetry,
        "hook_isolation_telemetry": {
            "final_active_hook_count": 0 if not any_unbalanced_hooks else -1,
            "hook_install_events": total_hook_in,
            "hook_remove_events": total_hook_out,
            "balanced_install_remove": bool((not any_unbalanced_hooks) and total_hook_in == total_hook_out),
        },
        "anova_decomposition": analysis["anova_decomposition"],
        "alpha_proposer_leaderboard": analysis["alpha_proposer_leaderboard"],
        "beta_vulnerability_leaderboard": analysis["beta_vulnerability_leaderboard"],
        "top_20_extraction_cells": analysis["top_20_extraction_cells"],
        "top_15_positive_synergy_cells": analysis["top_15_positive_synergy_cells"],
        "top_15_negative_clash_cells": analysis["top_15_negative_clash_cells"],
        "diagonal_mirror_cells": analysis["diagonal_mirror_cells"],
        "meta_game_equilibrium": analysis["meta_game_equilibrium"],
        "artifacts": artifacts,
    }
    summary_payload = {
        **summary_body,
        "payload_sha256": canonical_json_sha256(summary_body),
    }
    atomic_write_json(out_dir / "summary.json", summary_payload)
    _log(
        f"Merged {len(expected_keys)} cells ({len(ordered_games)} games) from {len(shard_dirs)} sources "
        f"in {summary_body['metadata']['total_elapsed_sec']:.2f}s."
    )
    return 0


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patchbay Pilot 4: Resumable & Sharded Exogenous Alpha-Self x Beta-Other Heatmap"
    )
    parser.add_argument("--mock", action="store_true", help="Run $0 2-layer NumPy mock backend")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-14B", help="HF model repo ID")
    parser.add_argument("--atlas-jsonl", type=str, default=None, help="Explicit path to concepts_master_v1.jsonl")
    parser.add_argument("--atlas-manifest", type=str, default=None, help="Explicit path to MANIFEST.json")
    parser.add_argument("--roster", type=str, default="curated16", help="curated16 | panel17 | full58 | comma-list")
    parser.add_argument("--stage0-json", type=str, default=None, help="Optional pre-computed pilot4_stage0_signed_kl.json")
    parser.add_argument("--resume-matrix-json", type=str, default=None, help="Optional previous pilot4_heatmap_matrix.json to skip finished cells")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based shard index in 0..num_shards-1 (default 0)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel shards dividing missing cells (default 1)")
    parser.add_argument("--cell-chunk-size", type=int, default=0, help="Sub-block cell checkpoint size (0 = single block)")
    parser.add_argument(
        "--merge-shard-dirs",
        type=str,
        default=None,
        help="Comma-separated unpacked directories (base + shards) for $0 CPU merge & full Stage-2 analysis",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--n-games-per-cell", type=int, default=4, help="Opener-balanced games per cell (default 4)")
    parser.add_argument("--max-batch-size", type=int, default=DEFAULT_MAX_BATCH_SIZE, help="Max homogeneous batch size (default 24)")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_TURN_MAX_NEW_TOKENS, help="Max new tokens per M0 turn (default 256)")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Torch dtype for live GPU run")
    parser.add_argument("--seed", type=int, default=20261202, help="Master random seed")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_total = time.perf_counter()

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    else:
        out_dir = REPO_ROOT / "runs" / ("pilot4_mock" if args.mock else "pilot4_live")
    out_dir.mkdir(parents=True, exist_ok=True)

    atlas = load_verified_atlas(args.atlas_jsonl, args.atlas_manifest)
    all_28_axes = resolve_all_28_substantive_axes(atlas)
    all_30_axes = all_28_axes + NUISANCE_AXES
    roster_ids = resolve_roster_ids(args.roster, all_28_axes)

    if args.merge_shard_dirs is not None:
        dirs = [Path(p.strip()) for p in str(args.merge_shard_dirs).split(",") if p.strip()]
        return merge_shard_directories(
            dirs,
            roster_name=str(args.roster),
            roster_ids=roster_ids,
            atlas=atlas,
            stage0_json_override=args.stage0_json,
            out_dir=out_dir,
            n_games_per_cell=int(args.n_games_per_cell),
            seed=int(args.seed),
        )

    _log(
        f"Starting Pilot 4 Alpha x Beta Heatmap: mode={'MOCK' if args.mock else 'LIVE'} "
        f"roster={args.roster} ({len(roster_ids)}x{len(roster_ids)}={len(roster_ids)**2} cells, "
        f"shard={args.shard_index}/{args.num_shards}, chunk={args.cell_chunk_size}, "
        f"n_games_per_cell={args.n_games_per_cell}, batch={args.max_batch_size}, seed={args.seed})"
    )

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

    artifacts: dict[str, str] = {}

    # Stage 0: Calibrate or load all 58 signed KL-matched states
    if args.stage0_json is not None:
        _log(f"Loading pre-calibrated 58-state signed KL table from {args.stage0_json}...")
        states_58, stage0_payload = load_stage0_states_from_json(Path(args.stage0_json))
    else:
        _log("Stage 0: Calibrating KL-matched alphas across all 58 canonical signed atlas states...")
        states_58, stage0_payload = run_stage0_all_58_signed_kl(backend, bank, all_28_axes)
    artifacts["pilot4_stage0_signed_kl.json"] = atomic_write_json(
        out_dir / "pilot4_stage0_signed_kl.json", stage0_payload
    )

    # Optional resume from an earlier submatrix (e.g. expanding curated16 -> full58!)
    resumed_cells: dict[str, Any] = {}
    if args.resume_matrix_json is not None:
        prev_mat = json.loads(Path(args.resume_matrix_json).read_text(encoding="utf-8"))
        resumed_cells = dict(prev_mat.get("cells") or {})
        _log(f"Loaded {len(resumed_cells)} previously completed cells from {args.resume_matrix_json}")

    # Stage 1: Execute lockstep batched heatmap (full or sharded)
    cells, all_games_compact, batch_telemetry = run_batched_heatmap(
        backend,
        bank,
        states_58,
        roster_ids,
        n_games_per_cell=int(args.n_games_per_cell),
        max_batch_size=int(args.max_batch_size),
        max_new_tokens=int(args.max_new_tokens),
        seed=int(args.seed),
        out_dir=out_dir,
        resumed_cells=resumed_cells,
        shard_index=int(args.shard_index),
        num_shards=int(args.num_shards),
        cell_chunk_size=int(args.cell_chunk_size),
    )

    is_partial_shard = int(args.num_shards) > 1
    analysis: dict[str, Any] | None = None
    shard_summary: dict[str, Any] | None = None
    if not is_partial_shard:
        analysis = analyze_heatmap_matrix(roster_ids, cells, all_games_compact)
    else:
        c_vals = list(cells.values())
        shard_summary = {
            "shard_index": int(args.shard_index),
            "num_shards": int(args.num_shards),
            "shard_cells_count": len(c_vals),
            "shard_games_count": len(all_games_compact),
            "mean_alpha_utility": round(
                float(np.mean([float(c["mean_alpha_utility"]) for c in c_vals])) if c_vals else 0.0, 4
            ),
            "mean_total_utility": round(
                float(np.mean([float(c["mean_total_utility"]) for c in c_vals])) if c_vals else 0.0, 4
            ),
            "overall_accept_rate": round(
                float(np.mean([float(c["accept_rate"]) for c in c_vals])) if c_vals else 0.0, 6
            ),
            "overall_walkaway_rate": round(
                float(np.mean([float(c["walkaway_rate"]) for c in c_vals])) if c_vals else 0.0, 6
            ),
            "overall_turn_parse_rate": round(
                float(np.mean([float(c["parse_rate"]) for c in c_vals])) if c_vals else 0.0, 6
            ),
        }

    matrix_payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "patchbay_pilot4_alpha_beta_heatmap",
        "variant": VARIANT_C,
        "pie_schedule": list(PIE_SCHEDULE_EVEN),
        "roster_name": str(args.roster),
        "roster_ids": list(roster_ids),
        "roster_states": {sid: states_58[sid].to_dict() for sid in roster_ids},
        "is_partial_shard": is_partial_shard,
        "shard_index": int(args.shard_index),
        "num_shards": int(args.num_shards),
        "batch_telemetry": batch_telemetry,
        "analysis": analysis,
        "shard_summary": shard_summary,
        "cells": cells,
    }
    artifacts["pilot4_heatmap_matrix.json"] = atomic_write_json(
        out_dir / "pilot4_heatmap_matrix.json",
        matrix_payload,
        compact=(len(cells) > 800),
    )
    artifacts["pilot4_games_compact.jsonl.gz"] = atomic_write_jsonl_gz(
        out_dir / "pilot4_games_compact.jsonl.gz", all_games_compact
    )

    # Clean up temporary wave/block progress files once final artifacts are written
    for tmp_name in ("pilot4_progress.json", "pilot4_shard_checkpoint.json"):
        tmp_f = out_dir / tmp_name
        if tmp_f.exists():
            tmp_f.unlink()

    summary_body: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "patchbay_pilot4_alpha_beta_heatmap",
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
            "max_batch_size": int(args.max_batch_size),
            "enable_thinking": False,
            "variant": VARIANT_C,
            "pie_schedule": list(PIE_SCHEDULE_EVEN),
            "roster_name": str(args.roster),
            "n_roster": len(roster_ids),
            "n_cells": len(cells) if is_partial_shard else len(roster_ids) ** 2,
            "target_full_matrix_cells": len(roster_ids) ** 2,
            "is_partial_shard": is_partial_shard,
            "shard_index": int(args.shard_index),
            "num_shards": int(args.num_shards),
            "n_games_per_cell": int(args.n_games_per_cell),
            "total_games": len(all_games_compact) if is_partial_shard else (len(roster_ids) ** 2) * int(args.n_games_per_cell),
            "m0_zero_dial_emotion_leak_verified": True,
        },
        "atlas": atlas.to_metadata_dict(),
        "stage0_summary": {
            "n_signed_states_calibrated": stage0_payload["n_signed_states"],
            "target_kl_strong_nats": stage0_payload["target_kl_strong_nats"],
            "geometry_checks": stage0_payload["geometry_checks"],
            "roster_states": {sid: states_58[sid].to_dict() for sid in roster_ids},
        },
        "batch_telemetry": batch_telemetry,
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
    if analysis is not None:
        summary_body.update(
            {
                "anova_decomposition": analysis["anova_decomposition"],
                "alpha_proposer_leaderboard": analysis["alpha_proposer_leaderboard"],
                "beta_vulnerability_leaderboard": analysis["beta_vulnerability_leaderboard"],
                "top_10_extraction_cells": analysis["top_20_extraction_cells"][:10],
                "top_10_positive_synergy_cells": analysis["top_15_positive_synergy_cells"][:10],
                "top_10_negative_clash_cells": analysis["top_15_negative_clash_cells"][:10],
                "diagonal_mirror_cells": analysis["diagonal_mirror_cells"],
                "meta_game_equilibrium": analysis["meta_game_equilibrium"],
            }
        )
    if shard_summary is not None:
        summary_body["shard_summary"] = shard_summary

    summary_payload = {
        **summary_body,
        "payload_sha256": canonical_json_sha256(summary_body),
    }
    atomic_write_json(out_dir / "summary.json", summary_payload)
    _log(
        f"Pilot 4 {'shard ' + str(args.shard_index) + '/' + str(args.num_shards) if is_partial_shard else 'full'} "
        f"complete in {summary_body['metadata']['total_elapsed_sec']:.1f}s. "
        f"hooks={backend.hook_install_events}/{backend.hook_remove_events} "
        f"batch_calls={batch_telemetry['total_batch_calls']} "
        f"payload_sha256={summary_payload['payload_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
