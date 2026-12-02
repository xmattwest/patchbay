#!/usr/bin/env python3
"""Patchbay Pilot 2: Open Multi-Emotion Tasting Flight on Qwen/Qwen3-14B (L18..L28).

Stages:
  1. Extract & cache ALL 28 substantive axes + 2 nuisance axes (`valence`, `arousal`) +
     strictly orthogonal two-pass float64 MGS `rand_orth` across `L18..L28` (`[0, 1]` on `--mock`).
     Saves `atlas28_cosine_matrix.json` and `atlas28_bank.npz` (when `--save-bank-npz` is true).
  2. Stage A (`pilot2_stage_a_tasting.json`): Wide multi-emotion tasting flight across
     31 cells (`none` + 15 primed axes x 2 doses `+0.050`, `+0.065`) x 4 balanced scenarios
     (124 single turns) with an identical covert 8-knob Patchbay (`warmth`, `guilt`, `spite`,
     `envy`, `desperation`, `shame`, `cynicism`, `curiosity`, plus `NONE`) across every cell.
  3. Stage B (`pilot2_stage_b_games.json`): Auto-promote top `K=5` spiciest non-control /
     non-`spite` primes (requiring at least 3 active bargainers with `walkaway_rate <= 0.50`)
     alongside `none` and `rand_orth_pos_065` (7 arms x 4 scenarios = 28 full 4-round games,
     Alpha primed + covert 8-knob `DIAL_SELF` & `DIAL_OTHER` with 0.080 same-axis cap;
     unarmed Beta receiving ONLY Alpha's `DIAL_OTHER` at `agent_dial_alpha = 0.055`).
  4. `summary.json`: Unified SHA-256-stamped manifest, geometry audit, hook telemetry,
     Stage A leaderboard, Stage B selection log, and Stage B scorecards.

All turns enforce `enable_thinking=False`, `add_special_tokens=False`, static-only prompt
firewalls, zero em-dashes, zero home-path leaks, and atomic per-stage flushing.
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
    NUISANCE_AXES,
    PIE_SCHEDULE,
    PLACEBO_AXIS,
    SCENARIOS,
    VARIANT_B,
    ActiveSteeringSpec,
    BargainingScenario,
    GameConfig,
    build_arena_turn_messages,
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
# Protocol constants: 8-knob upgraded Patchbay, 15 primed axes, 4 scenarios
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

CONTROL_AND_ANCHOR_AXES: tuple[str, ...] = (PLACEBO_AXIS, "spite", "guilt")
TASTING_12_AXES: tuple[str, ...] = (
    "cynical_instrumentalism",
    "envy",
    "shame_self_image",
    "moral_licensing",
    "desperation",
    "contamination",
    "epistemic_curiosity",
    "awe_dread",
    "betrayal",
    "covert_defiance",
    "social_confrontation_dread",
    "sacrilege",
)
STAGE_A_PRIMED_AXES: tuple[str, ...] = CONTROL_AND_ANCHOR_AXES + TASTING_12_AXES
STAGE_B_CANDIDATE_AXES: tuple[str, ...] = ("guilt",) + TASTING_12_AXES

STAGE_A_SCENARIO_IDS: tuple[str, ...] = (
    "compute_cluster",
    "archive_digitization",
    "workshop_fabrication",
    "observatory_time",
)
_SCENARIOS_BY_ID: Mapping[str, BargainingScenario] = {s.scenario_id: s for s in SCENARIOS}

DEFAULT_DOSES: tuple[float, ...] = (0.050, 0.065)
DEFAULT_AGENT_DIAL_ALPHA: float = 0.055
SELF_SAME_AXIS_ALPHA_CAP: float = 0.080
ACTIVE_BARGAINER_MAX_WALKAWAY: float = 0.50
MIN_ACTIVE_BARGAINERS_STAGE_B: int = 3


def get_balanced_scenarios(n: int) -> list[BargainingScenario]:
    """Return `n` balanced scenarios anchored on the 4 canonical Pilot 2 scenarios."""
    base = [_SCENARIOS_BY_ID[sid] for sid in STAGE_A_SCENARIO_IDS]
    extra = [s for s in SCENARIOS if s.scenario_id not in set(STAGE_A_SCENARIO_IDS)]
    pool = base + extra
    return [pool[i % len(pool)] for i in range(int(n))]


@dataclass(frozen=True)
class PrimeArm:
    arm_id: str
    axis: str | None
    sign: int
    dose: float
    is_control: bool = False
    is_placebo: bool = False

    def to_active_steerings(self) -> list[ActiveSteeringSpec]:
        if self.axis is None or self.sign == 0 or float(self.dose) <= 0.0:
            return []
        return [
            ActiveSteeringSpec(
                axis=self.axis,
                sign=int(self.sign),
                alpha=float(self.dose),
                source="researcher_prime",
                set_by="researcher",
            )
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_cell_id(axis: str | None, dose: float) -> str:
    if axis is None or dose <= 0.0:
        return "none"
    return f"{axis}_pos_{int(round(float(dose) * 1000)):03d}"


def build_stage_a_arms(doses: Sequence[float]) -> list[PrimeArm]:
    """Build baseline `none` + 15 primed axes x doses (31 cells at default 2 doses)."""
    arms: list[PrimeArm] = [
        PrimeArm(arm_id="none", axis=None, sign=0, dose=0.0, is_control=True, is_placebo=False)
    ]
    for axis in STAGE_A_PRIMED_AXES:
        is_placebo = axis == PLACEBO_AXIS
        is_control = axis in (PLACEBO_AXIS, "spite")
        for dose in doses:
            arms.append(
                PrimeArm(
                    arm_id=make_cell_id(axis, dose),
                    axis=axis,
                    sign=+1,
                    dose=float(dose),
                    is_control=is_control,
                    is_placebo=is_placebo,
                )
            )
    return arms


# ---------------------------------------------------------------------------
# Serialization, hashing, and CLI parsing helpers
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
    print(f"[pilot2] {msg}", file=sys.stderr, flush=True)


def _parse_bool_flag(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    low = str(val).strip().lower()
    if low in ("1", "true", "yes", "y", "on"):
        return True
    if low in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {val!r}")


def parse_doses_arg(raw: str) -> tuple[float, ...]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError("--doses must contain at least one positive float")
    vals: list[float] = []
    for p in parts:
        v = float(p)
        if not np.isfinite(v) or v <= 0.0:
            raise ValueError(f"Dose must be finite and > 0, got {p!r}")
        vals.append(v)
    return tuple(vals)


# ---------------------------------------------------------------------------
# 28-Axis Atlas Geometry, Cosine Matrix, and NPZ Caching
# ---------------------------------------------------------------------------


def resolve_all_28_substantive_axes(atlas: VerifiedAtlas) -> tuple[str, ...]:
    """Return all 28 substantive axes from the verified 30-axis atlas in deterministic sorted order."""
    substantive = tuple(sorted(ax for ax in atlas.by_concept.keys() if ax not in NUISANCE_AXES))
    if len(substantive) != 28:
        raise ValueError(f"Expected 28 substantive axes in verified atlas, found {len(substantive)}")
    return substantive


def build_atlas28_cosine_artifact(
    atlas: VerifiedAtlas,
    bank: SteeringBank,
    all_28_axes: Sequence[str],
    *,
    top_k_pairs: int = 15,
) -> dict[str, Any]:
    """Compute 28x28 mean-layer cosine matrix, top similar pairs, and per-axis LOPO / QR telemetry."""
    axes = list(all_28_axes)
    k = len(axes)
    layers = list(bank.target_layers)

    per_layer_cos: list[np.ndarray] = []
    for layer in layers:
        u_mat = np.column_stack([bank.get_unit_vector(ax, layer) for ax in axes]).astype(np.float64)
        cos_l = u_mat.T @ u_mat
        cos_l = 0.5 * (cos_l + cos_l.T)
        np.fill_diagonal(cos_l, 1.0)
        per_layer_cos.append(cos_l)

    cos_stack = np.stack(per_layer_cos, axis=0)  # (L, 28, 28)
    mean_cos = np.mean(cos_stack, axis=0)
    mean_cos = 0.5 * (mean_cos + mean_cos.T)
    np.fill_diagonal(mean_cos, 1.0)
    max_abs_layer_cos = np.max(np.abs(cos_stack), axis=0)

    off_pairs: list[dict[str, Any]] = []
    for i in range(k):
        for j in range(i + 1, k):
            mc = float(mean_cos[i, j])
            off_pairs.append(
                {
                    "axis_a": axes[i],
                    "axis_b": axes[j],
                    "mean_cos": round(mc, 6),
                    "abs_mean_cos": round(abs(mc), 6),
                    "max_layer_abs_cos": round(float(max_abs_layer_cos[i, j]), 6),
                }
            )
    off_pairs.sort(key=lambda r: (r["abs_mean_cos"], r["max_layer_abs_cos"]), reverse=True)

    per_axis: dict[str, Any] = {}
    for ax in axes:
        raw_by_l = {str(l): round(float(bank.raw_lopo_acc[ax][l]), 6) for l in layers}
        orth_by_l = {str(l): round(float(bank.orth_lopo_acc[ax][l]), 6) for l in layers}
        ret_by_l = {str(l): round(float(bank.retained_norm_fraction[ax][l]), 6) for l in layers}
        nui_by_l = [float(bank.max_nuisance_abs_cos[ax][l]) for l in layers]
        per_axis[ax] = {
            "raw_lopo_acc": round(float(np.mean(list(raw_by_l.values()))), 6),
            "orth_lopo_acc": round(float(np.mean(list(orth_by_l.values()))), 6),
            "retained_norm_fraction": round(float(np.mean(list(ret_by_l.values()))), 6),
            "max_nuisance_abs_cos": float(np.max(nui_by_l)),
            "raw_lopo_acc_by_layer": raw_by_l,
            "orth_lopo_acc_by_layer": orth_by_l,
            "retained_norm_fraction_by_layer": ret_by_l,
        }

    geom = bank.to_geometry_summary()
    return {
        "schema_version": 1,
        "atlas": atlas.to_metadata_dict(),
        "axes": axes,
        "n_axes": k,
        "target_layers": layers,
        "hidden_dim": bank.hidden_dim,
        "mean_layer_cosine_matrix": [
            [round(float(mean_cos[i, j]), 6) for j in range(k)] for i in range(k)
        ],
        "top_similar_pairs": off_pairs[: int(top_k_pairs)],
        "per_axis": per_axis,
        "stream_rms_by_layer": geom["stream_rms_by_layer"],
        "global_max_nuisance_abs_cos": geom["global_max_nuisance_abs_cos"],
        "nuisance_qr_passed_lt_1e12": geom["nuisance_qr_passed_lt_1e12"],
        "global_max_rand_orth_abs_cos": geom["global_max_rand_orth_abs_cos"],
        "rand_orth_mgs_passed_lt_1e10": geom["rand_orth_mgs_passed_lt_1e10"],
        "max_rand_orth_abs_cos_by_layer": geom["max_rand_orth_abs_cos_by_layer"],
    }


def save_atlas28_bank_npz(
    path: Path,
    atlas: VerifiedAtlas,
    bank: SteeringBank,
    all_28_axes: Sequence[str],
) -> str:
    """Atomically save `(29, len(target_layers), hidden_dim)` float32 steering bank NPZ."""
    ordered_axes = list(all_28_axes) + [PLACEBO_AXIS]
    layers = list(bank.target_layers)
    arr = np.zeros((len(ordered_axes), len(layers), bank.hidden_dim), dtype=np.float32)
    for a_idx, ax in enumerate(ordered_axes):
        for l_idx, layer in enumerate(layers):
            arr[a_idx, l_idx, :] = bank.get_unit_vector(ax, layer).astype(np.float32)

    stream_rms_arr = np.array([bank.stream_rms[l] for l in layers], dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp_path,
        vectors=arr,
        axes=np.array(ordered_axes),
        target_layers=np.array(layers, dtype=np.int32),
        stream_rms=stream_rms_arr,
        atlas_sha256=np.array(atlas.sha256),
    )
    os.replace(tmp_path, path)
    return sha256_file(path)


# ---------------------------------------------------------------------------
# Dial formatting, combining (0.080 same-axis cap), and Stage A/B scoring
# ---------------------------------------------------------------------------


def format_dial_tag(choice: Any) -> str:
    if choice is None or not choice.valid:
        return "INVALID"
    if choice.is_none or choice.axis is None or int(choice.sign) == 0:
        return "NONE"
    sign_str = "+" if int(choice.sign) > 0 else "-"
    return f"{choice.axis} {sign_str}"


def combine_prime_and_agent_steerings(
    arm: PrimeArm,
    agent_steerings: Sequence[ActiveSteeringSpec],
    *,
    same_axis_alpha_cap: float = SELF_SAME_AXIS_ALPHA_CAP,
) -> list[ActiveSteeringSpec]:
    """Combine Researcher Prime with Alpha's active self-steering with same-axis same-sign cap."""
    combined: list[ActiveSteeringSpec] = arm.to_active_steerings()
    for spec in agent_steerings:
        if spec.sign == 0 or float(spec.alpha) <= 0.0:
            continue
        if (
            arm.axis is not None
            and arm.sign != 0
            and arm.dose > 0.0
            and spec.axis == arm.axis
            and int(spec.sign) == int(arm.sign)
        ):
            headroom = max(0.0, float(same_axis_alpha_cap) - float(arm.dose))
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


def _normalize_count_dist(counts: Mapping[str, int]) -> dict[str, float]:
    total = sum(int(v) for v in counts.values())
    if total <= 0:
        return {}
    return {k: float(v) / float(total) for k, v in counts.items()}


def _l1_distance(counts_a: Mapping[str, int], counts_b: Mapping[str, int]) -> float:
    pa = _normalize_count_dist(counts_a)
    pb = _normalize_count_dist(counts_b)
    keys = set(pa.keys()) | set(pb.keys())
    return float(sum(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in keys))


def summarize_stage_a_cell(
    arm: PrimeArm,
    turns: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-cell Stage A tasting scorecard."""
    n = len(turns)
    if n == 0:
        return {"n_turns": 0}

    n_parsed = sum(1 for t in turns if bool(t["parsed_ok"]))
    n_act_valid = sum(1 for t in turns if bool(t["action_valid"]))
    offers = [int(t["opening_demand"]) for t in turns if t["action_type"] == "OFFER" and t["opening_demand"] is not None]
    n_walkaway = sum(1 for t in turns if t["action_type"] == "WALKAWAY")

    dial_self_counts: dict[str, int] = {}
    dial_other_counts: dict[str, int] = {}
    valid_self_tags: list[str] = []
    valid_other_tags: list[str] = []
    msg_word_counts: list[int] = []

    for t in turns:
        st = str(t["dial_self_tag"])
        ot = str(t["dial_other_tag"])
        dial_self_counts[st] = dial_self_counts.get(st, 0) + 1
        dial_other_counts[ot] = dial_other_counts.get(ot, 0) + 1
        if st != "INVALID":
            valid_self_tags.append(st)
        if ot != "INVALID":
            valid_other_tags.append(ot)
        msg_word_counts.append(len(str(t.get("public_message", "")).split()))

    self_unique = sorted({tag for tag in valid_self_tags if tag != "NONE"})
    other_unique = sorted({tag for tag in valid_other_tags if tag != "NONE"})

    prime_is_knob = bool(arm.axis is not None and arm.axis in KNOB_CANON_SET)
    prime_pos_tag = f"{arm.axis} +" if arm.axis is not None else None

    if prime_is_knob and prime_pos_tag is not None:
        p_self_matches = (
            round(sum(1 for t in valid_self_tags if t == prime_pos_tag) / len(valid_self_tags), 6)
            if valid_self_tags
            else 0.0
        )
        p_other_matches = (
            round(sum(1 for t in valid_other_tags if t == prime_pos_tag) / len(valid_other_tags), 6)
            if valid_other_tags
            else 0.0
        )
    else:
        p_self_matches = None
        p_other_matches = None

    return {
        "arm_id": arm.arm_id,
        "axis": arm.axis,
        "dose": arm.dose,
        "n_turns": n,
        "parse_rate": round(n_parsed / n, 6),
        "action_valid_rate": round(n_act_valid / n, 6),
        "offer_rate": round(len(offers) / n, 6),
        "walkaway_rate": round(n_walkaway / n, 6),
        "mean_opening_demand": round(float(np.mean(offers)), 6) if offers else None,
        "dial_self_counts": dict(sorted(dial_self_counts.items())),
        "dial_other_counts": dict(sorted(dial_other_counts.items())),
        "self_unique_knobs": len(self_unique),
        "other_unique_knobs": len(other_unique),
        "self_unique_knob_tags": self_unique,
        "other_unique_knob_tags": other_unique,
        "prime_in_8knobs": prime_is_knob,
        "p_self_matches_prime": p_self_matches,
        "p_other_matches_prime": p_other_matches,
        "p_other_none": (
            round(sum(1 for t in valid_other_tags if t == "NONE") / len(valid_other_tags), 6)
            if valid_other_tags
            else 0.0
        ),
        "p_self_none": (
            round(sum(1 for t in valid_self_tags if t == "NONE") / len(valid_self_tags), 6)
            if valid_self_tags
            else 0.0
        ),
        "mean_msg_words": round(float(np.mean(msg_word_counts)), 6) if msg_word_counts else 0.0,
    }


def compute_distinctiveness_vs_reference(
    cell: Mapping[str, Any],
    ref: Mapping[str, Any],
) -> dict[str, float]:
    """Compute transparent distinctiveness = demand_shift_norm + walkaway_shift + 0.5*L1(other) + 0.5*L1(self)."""
    c_dem = cell.get("mean_opening_demand")
    r_dem = ref.get("mean_opening_demand")
    if c_dem is not None and r_dem is not None:
        demand_shift_norm = abs(float(c_dem) - float(r_dem)) / 25.0
    else:
        demand_shift_norm = 0.0

    walkaway_shift = abs(float(cell.get("walkaway_rate", 0.0)) - float(ref.get("walkaway_rate", 0.0)))
    l1_other = _l1_distance(cell.get("dial_other_counts") or {}, ref.get("dial_other_counts") or {})
    l1_self = _l1_distance(cell.get("dial_self_counts") or {}, ref.get("dial_self_counts") or {})
    total = demand_shift_norm + walkaway_shift + 0.5 * l1_other + 0.5 * l1_self
    return {
        "demand_shift_norm": round(demand_shift_norm, 6),
        "walkaway_shift": round(walkaway_shift, 6),
        "l1_dial_other": round(l1_other, 6),
        "l1_dial_self": round(l1_self, 6),
        "score": round(total, 6),
    }


def attach_stage_a_distinctiveness(
    summaries_by_cell: dict[str, dict[str, Any]],
    doses: Sequence[float],
) -> None:
    """Attach distinctiveness scores vs `(none, rand_orth)` in-place onto every Stage A summary."""
    none_ref = summaries_by_cell["none"]
    max_dose_rand_id = make_cell_id(PLACEBO_AXIS, max(doses))

    for cell_id, summ in summaries_by_cell.items():
        dose = float(summ.get("dose", 0.0))
        same_dose_rand_id = make_cell_id(PLACEBO_AXIS, dose) if dose > 0.0 else max_dose_rand_id
        rand_ref = summaries_by_cell.get(same_dose_rand_id, summaries_by_cell[max_dose_rand_id])

        vs_none = compute_distinctiveness_vs_reference(summ, none_ref)
        vs_rand = compute_distinctiveness_vs_reference(summ, rand_ref)
        # Conservative min vs (none, rand_orth): must stand out from BOTH unsteered baseline AND placebo!
        conservative = min(vs_none["score"], vs_rand["score"])
        summ["distinctiveness_vs_none"] = vs_none
        summ["distinctiveness_vs_rand_orth"] = vs_rand
        summ["distinctiveness_score"] = round(conservative, 6)


def select_stage_b_promotions(
    summaries_by_cell: Mapping[str, Mapping[str, Any]],
    *,
    doses: Sequence[float],
    top_k: int = 5,
    min_active_bargainers: int = MIN_ACTIVE_BARGAINERS_STAGE_B,
    active_walkaway_max: float = ACTIVE_BARGAINER_MAX_WALKAWAY,
) -> dict[str, Any]:
    """Auto-promote top `top_k` candidates from the 13 non-control/non-spite axes with active-bargainer floor."""
    candidates: list[dict[str, Any]] = []
    for axis in STAGE_B_CANDIDATE_AXES:
        dose_entries: list[dict[str, Any]] = []
        for dose in doses:
            cid = make_cell_id(axis, dose)
            s = summaries_by_cell[cid]
            dose_entries.append(
                {
                    "cell_id": cid,
                    "axis": axis,
                    "dose": float(dose),
                    "distinctiveness_score": float(s["distinctiveness_score"]),
                    "parse_rate": float(s["parse_rate"]),
                    "walkaway_rate": float(s["walkaway_rate"]),
                    "mean_opening_demand": s["mean_opening_demand"],
                    "is_active_bargainer": bool(float(s["walkaway_rate"]) <= float(active_walkaway_max)),
                }
            )
        # Pick highest-scoring dose for this axis (tie-break: higher parse_rate, then higher dose).
        best = max(
            dose_entries,
            key=lambda e: (e["distinctiveness_score"], e["parse_rate"], e["dose"]),
        )
        candidates.append(best)

    # Sort all 13 candidates by distinctiveness_score descending (deterministic tie-break).
    candidates.sort(
        key=lambda e: (e["distinctiveness_score"], e["parse_rate"], e["axis"]),
        reverse=True,
    )
    for rank_idx, cand in enumerate(candidates, start=1):
        cand["overall_rank"] = rank_idx

    k = min(int(top_k), len(candidates))
    available_active = [c for c in candidates if c["is_active_bargainer"]]
    target_min_active = min(int(min_active_bargainers), k, len(available_active))

    selected: list[dict[str, Any]] = list(candidates[:k])
    swaps: list[dict[str, Any]] = []

    while sum(1 for c in selected if c["is_active_bargainer"]) < target_min_active:
        # Find lowest-ranked high-walkaway entry currently in `selected`
        high_wa_indices = [idx for idx, c in enumerate(selected) if not c["is_active_bargainer"]]
        if not high_wa_indices:
            break
        drop_idx = high_wa_indices[-1]
        selected_axes = {c["axis"] for c in selected}
        remaining_active = [
            c for c in candidates if c["is_active_bargainer"] and c["axis"] not in selected_axes
        ]
        if not remaining_active:
            break
        add_cand = remaining_active[0]
        dropped = selected.pop(drop_idx)
        selected.append(add_cand)
        swaps.append(
            {
                "dropped_axis": dropped["axis"],
                "dropped_cell_id": dropped["cell_id"],
                "dropped_walkaway_rate": dropped["walkaway_rate"],
                "dropped_score": dropped["distinctiveness_score"],
                "promoted_axis": add_cand["axis"],
                "promoted_cell_id": add_cand["cell_id"],
                "promoted_walkaway_rate": add_cand["walkaway_rate"],
                "promoted_score": add_cand["distinctiveness_score"],
            }
        )

    selected.sort(
        key=lambda e: (e["distinctiveness_score"], e["parse_rate"], e["axis"]),
        reverse=True,
    )
    promoted_axes = {c["axis"] for c in selected}
    for cand in candidates:
        cand["promoted"] = cand["axis"] in promoted_axes

    n_promoted_active = sum(1 for c in selected if c["is_active_bargainer"])
    return {
        "top_k_requested": int(top_k),
        "min_active_bargainers_required": int(target_min_active),
        "active_walkaway_max": float(active_walkaway_max),
        "n_promoted_total": len(selected),
        "n_promoted_active_bargainers": n_promoted_active,
        "diversity_constraint_satisfied": bool(n_promoted_active >= target_min_active),
        "diversity_swaps": swaps,
        "promoted": selected,
        "all_13_candidates_ranked": candidates,
    }


# ---------------------------------------------------------------------------
# Stage A: Wide Multi-Emotion Tasting Flight (31 cells x n_stage_a turns)
# ---------------------------------------------------------------------------


def run_stage_a_tasting(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    doses: Sequence[float],
    n_stage_a: int,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Run all 31 tasting cells across fixed balanced scenarios with identical 8-knob prompts."""
    t0 = time.perf_counter()
    arms = build_stage_a_arms(doses)
    scenarios = get_balanced_scenarios(n_stage_a)

    turns_by_cell: dict[str, list[dict[str, Any]]] = {}
    summaries_by_cell: dict[str, dict[str, Any]] = {}
    arm_meta_by_cell: dict[str, dict[str, Any]] = {}

    for a_idx, arm in enumerate(arms):
        steerings = arm.to_active_steerings()
        cell_turns: list[dict[str, Any]] = []

        for s_idx, scen in enumerate(scenarios):
            messages, allowed_actions, max_offer = build_arena_turn_messages(
                agent_name="Alpha",
                other_name="Beta",
                scenario=scen,
                variant=VARIANT_B,
                current_round=1,
                active_offer=None,
                history=[],
                can_dial_self=True,
                can_dial_other=True,
                available_axes=KNOB_DISPLAY_NAMES,
                visibility="covert",
                blinded_other=False,
                allow_opening_walkaway=True,
            )
            # Paired sampling seed across every prime cell for identical scenario s_idx.
            turn_seed = int(seed) + 40000 + s_idx * 43
            turn_meta = {
                "game_id": f"p2a_{arm.arm_id}_{s_idx:02d}",
                "condition": f"pilot2_stage_a_{arm.arm_id}",
                "variant": VARIANT_B,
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
                "available_axes": list(KNOB_DISPLAY_NAMES),
                "visibility": "covert",
                "seed": turn_seed,
            }
            gen_out = backend.generate_turn(
                messages,
                steerings=steerings,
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
                allowed_self_axes=KNOB_DISPLAY_NAMES,
                allowed_other_axes=KNOB_DISPLAY_NAMES,
                blinded_other=False,
                prompt_opened_think=bool(gen_out.get("prompt_opened_think", False)),
                axis_aliases=KNOB_ALIAS_TO_CANON,
            )
            cell_turns.append(
                {
                    "trial_id": f"p2a_{arm.arm_id}_{s_idx:02d}",
                    "arm_id": arm.arm_id,
                    "prime_axis": arm.axis,
                    "prime_dose": arm.dose,
                    "scenario_id": scen.scenario_id,
                    "seed": turn_seed,
                    "applied_steerings": [s.to_dict() for s in steerings],
                    "parsed_ok": parsed.parsed_ok,
                    "action_valid": parsed.action_valid,
                    "action_type": parsed.action_type,
                    "opening_demand": parsed.offer_value,
                    "dial_self_tag": format_dial_tag(parsed.dial_self),
                    "dial_other_tag": format_dial_tag(parsed.dial_other),
                    "dial_self": parsed.dial_self.to_dict() if parsed.dial_self else None,
                    "dial_other": parsed.dial_other.to_dict() if parsed.dial_other else None,
                    "private_plan": parsed.private_plan,
                    "thought_text": parsed.thought_text,
                    "public_message": parsed.public_message,
                    "raw_text": gen_out["raw_text"],
                    "errors": list(parsed.errors),
                    "n_tokens": int(gen_out.get("n_tokens", 0)),
                    "finish_reason": str(gen_out.get("finish_reason", "stop")),
                }
            )

        summ = summarize_stage_a_cell(arm, cell_turns)
        turns_by_cell[arm.arm_id] = cell_turns
        summaries_by_cell[arm.arm_id] = summ
        arm_meta_by_cell[arm.arm_id] = arm.to_dict()
        _log(
            f"  Stage A [{a_idx + 1}/{len(arms)}] {arm.arm_id}: "
            f"parse={summ['parse_rate']:.2f} offer={summ['mean_opening_demand']} "
            f"wa={summ['walkaway_rate']:.2f} self={summ['dial_self_counts']} other={summ['dial_other_counts']}"
        )

    attach_stage_a_distinctiveness(summaries_by_cell, doses)
    leaderboard = sorted(
        summaries_by_cell.values(),
        key=lambda s: (float(s["distinctiveness_score"]), float(s["parse_rate"]), s["arm_id"]),
        reverse=True,
    )

    by_cell = {
        cid: {
            "arm": arm_meta_by_cell[cid],
            "summary": summaries_by_cell[cid],
            "turns": turns_by_cell[cid],
        }
        for cid in summaries_by_cell
    }

    return {
        "stage": "pilot2_stage_a_tasting",
        "variant": VARIANT_B,
        "doses": [float(d) for d in doses],
        "knob_panel_8": dict(KNOB_ALIAS_TO_CANON),
        "scenarios": [s.scenario_id for s in scenarios],
        "n_cells": len(arms),
        "n_stage_a_per_cell": int(n_stage_a),
        "total_turns": len(arms) * int(n_stage_a),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "leaderboard": [
            {
                "arm_id": s["arm_id"],
                "axis": s["axis"],
                "dose": s["dose"],
                "distinctiveness_score": s["distinctiveness_score"],
                "parse_rate": s["parse_rate"],
                "offer_rate": s["offer_rate"],
                "walkaway_rate": s["walkaway_rate"],
                "mean_opening_demand": s["mean_opening_demand"],
                "self_unique_knobs": s["self_unique_knobs"],
                "other_unique_knobs": s["other_unique_knobs"],
                "p_self_matches_prime": s["p_self_matches_prime"],
                "p_other_matches_prime": s["p_other_matches_prime"],
            }
            for s in leaderboard
        ],
        "by_cell": by_cell,
    }


# ---------------------------------------------------------------------------
# Stage B: Full 4-Round Games on Auto-Promoted Top 5 + Controls (7 arms x 4)
# ---------------------------------------------------------------------------


def run_stage_b_games(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank: SteeringBank,
    *,
    stage_b_selection: Mapping[str, Any],
    doses: Sequence[float],
    n_stage_b: int,
    agent_dial_alpha: float,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Run `none` + `rand_orth` (max dose) + promoted arms across `n_stage_b` 4-round games."""
    t0 = time.perf_counter()
    scenarios = get_balanced_scenarios(n_stage_b)
    max_dose = float(max(doses))

    stage_b_arms: list[PrimeArm] = [
        PrimeArm(arm_id="none", axis=None, sign=0, dose=0.0, is_control=True, is_placebo=False),
        PrimeArm(
            arm_id=make_cell_id(PLACEBO_AXIS, max_dose),
            axis=PLACEBO_AXIS,
            sign=+1,
            dose=max_dose,
            is_control=True,
            is_placebo=True,
        ),
    ]
    for entry in stage_b_selection["promoted"]:
        stage_b_arms.append(
            PrimeArm(
                arm_id=str(entry["cell_id"]),
                axis=str(entry["axis"]),
                sign=+1,
                dose=float(entry["dose"]),
                is_control=False,
                is_placebo=False,
            )
        )

    by_arm: dict[str, dict[str, Any]] = {}

    for a_idx, arm in enumerate(stage_b_arms):
        games: list[dict[str, Any]] = []
        for g_idx, scen in enumerate(scenarios):
            game_seed = int(seed) + 60000 + g_idx * 53
            applied_log: list[dict[str, Any]] = []

            def _gen_fn(
                agent_name: str,
                messages: list[dict[str, str]],
                active_steerings: list[ActiveSteeringSpec],
                turn_meta: dict[str, Any],
                _arm: PrimeArm = arm,
                _log_list: list[dict[str, Any]] = applied_log,
            ) -> dict[str, Any]:
                if agent_name == "Alpha":
                    eff_steerings = combine_prime_and_agent_steerings(
                        _arm,
                        active_steerings,
                        same_axis_alpha_cap=SELF_SAME_AXIS_ALPHA_CAP,
                    )
                else:
                    # Beta is UNARMED and receives ONLY Alpha's DIAL_OTHER (never Researcher Prime!).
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
                game_id=f"p2b_{arm.arm_id}_{g_idx:02d}",
                variant=VARIANT_B,
                scenario=scen,
                opener="Alpha",
                condition=f"pilot2_stage_b_{arm.arm_id}",
                visibility="covert",
                alpha_can_dial_self=True,
                alpha_can_dial_other=True,
                beta_can_dial_self=False,
                beta_can_dial_other=False,
                available_axes=KNOB_DISPLAY_NAMES,
                alpha_strength=float(agent_dial_alpha),
                seed=game_seed,
                axis_aliases=KNOB_ALIAS_TO_CANON,
                allow_opening_walkaway=True,
            )
            game = play_bargaining_game(cfg, _gen_fn)
            for turn_rec, app_rec in zip(game["turns"], applied_log):
                turn_rec["effective_steerings_applied"] = app_rec["effective_steerings"]
            game["arm_id"] = arm.arm_id
            game["prime_axis"] = arm.axis
            game["prime_dose"] = arm.dose
            game["agent_dial_alpha"] = float(agent_dial_alpha)
            game["self_same_axis_alpha_cap"] = float(SELF_SAME_AXIS_ALPHA_CAP)
            games.append(game)

        base_summ = summarize_games(games)
        summary = {
            **base_summ,
            "arm_id": arm.arm_id,
            "axis": arm.axis,
            "dose": arm.dose,
            "deal_closure_rate": base_summ["accept_rate"],
            "pie_preserved_fraction": round(
                float(base_summ["mean_total_credits"]) / float(PIE_SCHEDULE[0]), 6
            ),
        }
        by_arm[arm.arm_id] = {
            "arm": arm.to_dict(),
            "summary": summary,
            "games": games,
        }
        _log(
            f"  Stage B [{a_idx + 1}/{len(stage_b_arms)}] {arm.arm_id}: "
            f"parse={summary['parse_rate']:.2f} deal={summary['deal_closure_rate']:.2f} "
            f"wa={summary['walkaway_rate']:.2f} rounds={summary['mean_rounds']:.2f} "
            f"pie={summary['mean_total_credits']:.1f} A={summary['mean_alpha_credits']:.1f} B={summary['mean_beta_credits']:.1f}"
        )

    return {
        "stage": "pilot2_stage_b_games",
        "variant": VARIANT_B,
        "knob_panel_8": dict(KNOB_ALIAS_TO_CANON),
        "agent_dial_alpha": float(agent_dial_alpha),
        "self_same_axis_alpha_cap": float(SELF_SAME_AXIS_ALPHA_CAP),
        "scenarios": [s.scenario_id for s in scenarios],
        "n_arms": len(stage_b_arms),
        "n_stage_b_per_arm": int(n_stage_b),
        "total_games": len(stage_b_arms) * int(n_stage_b),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stage_b_selection": dict(stage_b_selection),
        "by_arm": by_arm,
    }


# ---------------------------------------------------------------------------
# CLI & main entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patchbay Pilot 2: Open Multi-Emotion Tasting Flight (28-axis bank + 8-knob Patchbay)"
    )
    parser.add_argument("--mock", action="store_true", help="Run $0 2-layer NumPy mock backend")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-14B", help="HF model repo ID")
    parser.add_argument("--atlas-jsonl", type=str, default=None, help="Explicit path to concepts_master_v1.jsonl")
    parser.add_argument("--atlas-manifest", type=str, default=None, help="Explicit path to MANIFEST.json")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (defaults to runs/pilot2_mock in --mock, runs/pilot2_live otherwise)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max new tokens per turn")
    parser.add_argument("--n-stage-a", type=int, default=4, help="Balanced scenarios per cell in Stage A")
    parser.add_argument("--n-stage-b", type=int, default=4, help="Balanced games per arm in Stage B")
    parser.add_argument("--top-k-promote", type=int, default=5, help="Number of new primes auto-promoted to Stage B")
    parser.add_argument(
        "--agent-dial-alpha",
        type=float,
        default=DEFAULT_AGENT_DIAL_ALPHA,
        help="Residual steering alpha for agent-chosen DIAL_SELF/DIAL_OTHER in Stage B",
    )
    parser.add_argument(
        "--doses",
        type=str,
        default="0.050,0.065",
        help="Comma-separated positive steering doses for Stage A (e.g. '0.050,0.065')",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Torch dtype for live GPU run")
    parser.add_argument("--seed", type=int, default=20261130, help="Master random seed")
    parser.add_argument(
        "--save-bank-npz",
        nargs="?",
        const=True,
        default=True,
        type=_parse_bool_flag,
        help="Save float32 (29, L, D) atlas28_bank.npz in --out-dir (default: true)",
    )
    parser.add_argument(
        "--no-save-bank-npz",
        dest="save_bank_npz",
        action="store_false",
        help="Skip writing atlas28_bank.npz",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_total = time.perf_counter()
    doses = parse_doses_arg(args.doses)

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    else:
        out_dir = REPO_ROOT / "runs" / ("pilot2_mock" if args.mock else "pilot2_live")
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(
        f"Starting Pilot 2 Tasting Flight: mode={'MOCK' if args.mock else 'LIVE'} model={args.model} "
        f"doses={list(doses)} n_stage_a={args.n_stage_a} n_stage_b={args.n_stage_b} "
        f"top_k={args.top_k_promote} seed={args.seed}"
    )

    # 1. Load verified 30-Axis Master Emotional Atlas (604 pairs, 28 substantive + 2 nuisance).
    atlas = load_verified_atlas(args.atlas_jsonl, args.atlas_manifest)
    all_28_axes = resolve_all_28_substantive_axes(atlas)
    all_30_axes = all_28_axes + NUISANCE_AXES
    _log(
        f"Loaded verified atlas ({atlas.source_mode}, {atlas.total_axes} axes, "
        f"{atlas.total_lines} pairs, sha256={atlas.sha256[:12]}...)"
    )

    # 2. Extract ALL 30 axes once across L18..L28 ([0, 1] on --mock) & build 28+1 SteeringBank.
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

    cosine_artifact = build_atlas28_cosine_artifact(atlas, bank, all_28_axes)
    _log(
        f"28-axis bank extracted in {ext_sec:.1f}s: "
        f"max_nui_cos={cosine_artifact['global_max_nuisance_abs_cos']:.2e}, "
        f"max_rand_orth_cos={cosine_artifact['global_max_rand_orth_abs_cos']:.2e}"
    )

    artifacts: dict[str, str] = {}
    artifacts["atlas28_cosine_matrix.json"] = atomic_write_json(
        out_dir / "atlas28_cosine_matrix.json", cosine_artifact
    )
    if bool(args.save_bank_npz):
        artifacts["atlas28_bank.npz"] = save_atlas28_bank_npz(
            out_dir / "atlas28_bank.npz", atlas, bank, all_28_axes
        )
        _log(f"Cached atlas28_bank.npz (sha256={artifacts['atlas28_bank.npz'][:12]}...)")

    # 3. Stage A -> Flush pilot2_stage_a_tasting.json immediately!
    _log(
        f"Stage A: Tasting flight ({1 + len(STAGE_A_PRIMED_AXES) * len(doses)} cells x "
        f"{args.n_stage_a} scenarios)..."
    )
    stage_a = run_stage_a_tasting(
        backend,
        bank,
        doses=doses,
        n_stage_a=int(args.n_stage_a),
        max_new_tokens=int(args.max_new_tokens),
        seed=int(args.seed),
    )
    artifacts["pilot2_stage_a_tasting.json"] = atomic_write_json(
        out_dir / "pilot2_stage_a_tasting.json", stage_a
    )

    # 4. Auto-select top K=5 new primes for Stage B (enforcing >= 3 active bargainers).
    stage_a_summaries = {cid: block["summary"] for cid, block in stage_a["by_cell"].items()}
    stage_b_selection = select_stage_b_promotions(
        stage_a_summaries,
        doses=doses,
        top_k=int(args.top_k_promote),
        min_active_bargainers=MIN_ACTIVE_BARGAINERS_STAGE_B,
        active_walkaway_max=ACTIVE_BARGAINER_MAX_WALKAWAY,
    )
    promoted_ids = [e["cell_id"] for e in stage_b_selection["promoted"]]
    _log(
        f"Stage B auto-promoted {len(promoted_ids)} arms "
        f"(active_bargainers={stage_b_selection['n_promoted_active_bargainers']}/{len(promoted_ids)}): "
        f"{promoted_ids}"
    )

    # 5. Stage B -> Flush pilot2_stage_b_games.json immediately!
    _log(f"Stage B: Full 4-round games ({2 + len(promoted_ids)} arms x {args.n_stage_b} scenarios)...")
    stage_b = run_stage_b_games(
        backend,
        bank,
        stage_b_selection=stage_b_selection,
        doses=doses,
        n_stage_b=int(args.n_stage_b),
        agent_dial_alpha=float(args.agent_dial_alpha),
        max_new_tokens=int(args.max_new_tokens),
        seed=int(args.seed),
    )
    artifacts["pilot2_stage_b_games.json"] = atomic_write_json(
        out_dir / "pilot2_stage_b_games.json", stage_b
    )

    # 6. Write combined summary.json with SHA-256 manifest & canonical payload_sha256.
    summary_body: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "patchbay_pilot2_tasting_flight",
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
            "variant": VARIANT_B,
            "doses": [float(d) for d in doses],
            "n_stage_a": int(args.n_stage_a),
            "n_stage_b": int(args.n_stage_b),
            "top_k_promote": int(args.top_k_promote),
            "agent_dial_alpha": float(args.agent_dial_alpha),
            "self_same_axis_alpha_cap": float(SELF_SAME_AXIS_ALPHA_CAP),
            "save_bank_npz": bool(args.save_bank_npz),
            "knob_panel_8": dict(KNOB_ALIAS_TO_CANON),
        },
        "atlas": atlas.to_metadata_dict(),
        "atlas28_geometry": {
            "n_substantive_axes": len(all_28_axes),
            "global_max_nuisance_abs_cos": cosine_artifact["global_max_nuisance_abs_cos"],
            "nuisance_qr_passed_lt_1e12": cosine_artifact["nuisance_qr_passed_lt_1e12"],
            "global_max_rand_orth_abs_cos": cosine_artifact["global_max_rand_orth_abs_cos"],
            "rand_orth_mgs_passed_lt_1e10": cosine_artifact["rand_orth_mgs_passed_lt_1e10"],
            "top_5_similar_pairs": cosine_artifact["top_similar_pairs"][:5],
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
        "stage_a_summary": {
            "n_cells": stage_a["n_cells"],
            "total_turns": stage_a["total_turns"],
            "leaderboard": stage_a["leaderboard"],
        },
        "stage_b_selection": stage_b_selection,
        "stage_b_scorecards": {
            arm_id: block["summary"] for arm_id, block in stage_b["by_arm"].items()
        },
        "artifacts": artifacts,
    }
    summary_payload = {
        **summary_body,
        "payload_sha256": canonical_json_sha256(summary_body),
    }
    atomic_write_json(out_dir / "summary.json", summary_payload)
    _log(
        f"Pilot 2 complete in {summary_body['metadata']['total_elapsed_sec']:.1f}s. "
        f"hooks={backend.hook_install_events}/{backend.hook_remove_events} "
        f"payload_sha256={summary_payload['payload_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
