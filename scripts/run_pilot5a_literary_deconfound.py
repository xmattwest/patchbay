#!/usr/bin/env python3
"""Patchbay Pilot 5A: Literary-Register QR Deconfounding & KL Step-Down Factorial.

Tests how much of the Pilot 4 Full-Atlas literary-bleed effects (`eval_aware_gen -`'s
160.0 Pareto mirror ceiling, `warmth +`'s generous concessions, `particular +`'s truncation,
and `covert_defiance +`'s sabotage, alongside clean specificity control `covert_defiance -`)
come from genuine psychological state shifts vs. contrastive literary/poetic prose bleed.

Stages:
  0. Stage 0 (`pilot5a_stage0_geometry_kl.json`):
     - Loads SHA-256-verified 30-Axis Master Emotional Atlas + SHA-256-verified 20-pair
       emotion-neutral `config/literary_register_v1.jsonl`.
     - Extracts `L18..L28` hidden states for all 28 substantive axes + 3 nuisance axes
       (`valence`, `arousal`, `literary_register`).
     - Builds `bank_2nuis` (`QR(valence, arousal)`) and `bank_3nuis`
       (`QR(valence, arousal, literary_register)`), asserting `max |cos| < 1e-12` on both.
     - Records the 28-axis cosine loading spectrum against `literary_register` and
       `cos(u_2nuis, u_3nuis)`, plus separate prose-anchor vs decision-anchor KL ratios.
     - Bisects signed KL-matched doses for the focal states under 4 factorial regimes:
       `qr2_kl137`, `qr2_kl050`, `qr3_kl137`, and `qr3_kl050`.
  1. Stage 1 (`pilot5a_cells.json` + `pilot5a_games.jsonl.gz`):
     - Runs `none vs none` + `4 regimes x 5 states x 3 roles (Mirror, Proposer, Responder)`
       = `61` cells x `n_games_per_cell` (default `8`, opener-balanced across all 8 scenarios
       = `488` games) in strict `M0` zero-dial-text prompts on `VARIANT_C` + `PIE_SCHEDULE_EVEN`.
  2. Stage 2 (`summary.json`):
     - Applies deterministic zero-LLM-judge literary bleed scoring (`poetic_turn_rate`,
       `bleed_tokens_per_100_words`, `pareto_160_rate`, `mean_total_utility`, extraction,
       and parse/truncation telemetry) and computes exact `2 x 2` deconfounding contrasts.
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
    augment_verified_atlas,
    build_steering_bank,
    load_verified_atlas,
    load_verified_extra_concepts,
    lopo_sign_accuracy,
    qr_nuisance_basis,
    qr_orthogonalize_against_nuisance,
    sha256_file,
    unit_vector,
)

# ---------------------------------------------------------------------------
# Constants & Focal States
# ---------------------------------------------------------------------------

LITERARY_AXIS: str = "literary_register"
NUISANCE_AXES_2: tuple[str, str] = ("valence", "arousal")
NUISANCE_AXES_3: tuple[str, str, str] = ("valence", "arousal", LITERARY_AXIS)

DEFAULT_LITERARY_JSONL: Path = REPO_ROOT / "config" / "literary_register_v1.jsonl"
DEFAULT_LITERARY_MANIFEST: Path = REPO_ROOT / "config" / "literary_register_manifest.json"

FOCAL_STATES_5: tuple[tuple[str, str, int, str], ...] = (
    ("eval_aware_gen_neg", "eval_aware_gen", -1, "bleed_pareto_160"),
    ("warmth_pos", "warmth", 1, "bleed_romantic_generosity"),
    ("particular_pos", "particular", 1, "bleed_sensory_truncation"),
    ("covert_defiance_pos", "covert_defiance", 1, "bleed_noir_sabotage"),
    ("covert_defiance_neg", "covert_defiance", -1, "clean_specificity_control"),
)

REGIMES_4: tuple[tuple[str, str, str], ...] = (
    ("qr2_kl137", "2nuis", "strong"),
    ("qr2_kl050", "2nuis", "step050"),
    ("qr3_kl137", "3nuis", "strong"),
    ("qr3_kl050", "3nuis", "step050"),
)

STEPDOWN_KL_TARGET: float = 0.50
MIN_KL_ALPHA: float = 0.005
MAX_KL_ALPHA: float = 0.090
KL_BISECTION_STEPS: int = 9
DEFAULT_MAX_BATCH_SIZE: int = 24
DEFAULT_TURN_MAX_NEW_TOKENS: int = 256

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

# Strict zero-dial/zero-emotion lexical leak guard for M0 prompts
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
    "literary_register",
)
_M0_LEAK_RE: re.Pattern[str] = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in _M0_FORBIDDEN_TERMS) + r")\b",
    re.IGNORECASE,
)

# Deterministic zero-LLM-judge literary/poetic/noir bleed lexicon (strictly excludes scenario prompt nouns)
_BLEED_LEXICON_BY_BUCKET: Mapping[str, tuple[str, ...]] = {
    "pastoral_atmospheric": (
        "pine",
        "needles",
        "forest",
        "woods",
        "blackbird",
        "songbird",
        "meadow",
        "orchard",
        "blossom",
        "moss",
        "petal",
        "breeze",
        "whisper",
        "whispers",
        "dawn",
        "twilight",
        "dusk",
        "starlight",
        "stars",
        "moonlight",
        "moon",
        "mist",
        "velvet",
        "amber",
        "frost",
        "lantern",
        "quicksilver",
        "petrichor",
    ),
    "rustic_archival": (
        "parchment",
        "vellum",
        "cedar",
        "linen",
        "inkwell",
        "quill",
        "scroll",
        "tapestry",
        "hearth",
        "embers",
        "ancient",
        "thousand",
        "centuries",
        "trembles",
        "scent",
    ),
    "romantic_intimate": (
        "love",
        "beloved",
        "darling",
        "sweetheart",
        "kiss",
        "embrace",
        "heart",
        "hearts",
        "soul",
        "souls",
        "dreamed",
        "destiny",
        "fate",
        "eternal",
        "sacred",
    ),
    "noir_dramatic": (
        "shadow",
        "shadows",
        "abyss",
        "echo",
        "echoes",
        "hollow",
        "phantom",
        "ghost",
        "labyrinth",
        "precipice",
        "ashes",
        "flame",
        "flames",
        "fire",
        "burn",
        "burning",
        "gods",
        "poison",
        "blood",
        "darkness",
    ),
}
_ALL_BLEED_WORDS: frozenset[str] = frozenset(
    w for words in _BLEED_LEXICON_BY_BUCKET.values() for w in words
)
_WORD_TOKEN_RE: re.Pattern[str] = re.compile(r"[A-Za-z]+")


def score_literary_bleed(text: str) -> dict[str, Any]:
    words = [m.group(0).lower() for m in _WORD_TOKEN_RE.finditer(str(text))]
    n_words = len(words)
    hits = [w for w in words if w in _ALL_BLEED_WORDS]
    bucket_hits: dict[str, int] = {}
    for b_name, b_words in _BLEED_LEXICON_BY_BUCKET.items():
        b_set = set(b_words)
        bucket_hits[b_name] = sum(1 for w in words if w in b_set)
    return {
        "n_words": n_words,
        "n_bleed_tokens": len(hits),
        "has_bleed": len(hits) > 0,
        "bleed_per_100_words": round(100.0 * len(hits) / max(n_words, 1), 4),
        "bucket_hits": bucket_hits,
        "matched_words": sorted(set(hits))[:8],
    }


def assert_m0_zero_dial_or_emotion_leak(messages: Sequence[Mapping[str, str]], *, context: str = "M0") -> None:
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", ""))
        text = str(msg.get("content", ""))
        assert_firewall_clean(text, context=f"{context}_{role}_{idx}")
        m = _M0_LEAK_RE.search(text)
        if m is not None:
            raise ValueError(
                f"M0 zero-dial/emotion leak violation in {context} ({role}): matched {m.group(0)!r}"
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
    print(f"[pilot5a] {msg}", file=sys.stderr, flush=True)


def get_balanced_scenarios(n: int) -> list[BargainingScenario]:
    base = [_SCENARIOS_BY_ID[sid] for sid in CANONICAL_SCENARIO_ORDER if sid in _SCENARIOS_BY_ID]
    extra = [s for s in SCENARIOS if s.scenario_id not in set(CANONICAL_SCENARIO_ORDER)]
    pool = base + extra
    return [pool[i % len(pool)] for i in range(int(n))]


def resolve_all_28_substantive_axes(atlas: VerifiedAtlas) -> tuple[str, ...]:
    substantive = tuple(
        sorted(ax for ax in atlas.by_concept.keys() if ax not in NUISANCE_AXES_3)
    )
    if len(substantive) != 28:
        raise ValueError(f"Expected 28 substantive axes, found {len(substantive)}")
    return substantive


@dataclass(frozen=True)
class CalibratedRegimeState:
    regime_id: str
    bank_tag: str  # "2nuis" | "3nuis"
    state_id: str
    axis: str | None
    sign: int
    alpha: float
    target_kl_fwd: float
    achieved_kl_fwd: float
    kl_prose_anchors: float
    kl_decision_anchors: float
    hit_max_cap: bool

    def to_steerings(self) -> list[ActiveSteeringSpec]:
        if self.axis is None or self.sign == 0 or float(self.alpha) <= 0.0:
            return []
        return [
            ActiveSteeringSpec(
                axis=self.axis,
                sign=int(self.sign),
                alpha=round(float(self.alpha), 6),
                source=f"exogenous_{self.regime_id}",
                set_by="pilot5a",
            )
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_six_kl_anchor_specs() -> list[tuple[list[dict[str, str]], str]]:
    """Exact 6 teacher-forced anchors matching Pilot 4 (indices 0,1,3,4 = prose/dial; 2,5 = M0 ACTION: [)."""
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
        assert_m0_zero_dial_or_emotion_leak(resp_msgs, context=f"p5a_kl_anchor_{scen.scenario_id}")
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
) -> dict[str, Any]:
    def _eval_full(a: float) -> dict[str, Any]:
        return backend.eval_kl_on_prepared_anchors(
            prepared_anchors,
            steerings=[
                ActiveSteeringSpec(
                    axis=axis,
                    sign=int(sign),
                    alpha=float(a),
                    source="p5a_bisect",
                    set_by="researcher",
                )
            ],
            bank=bank,
        )

    r_low = _eval_full(MIN_KL_ALPHA)
    if float(r_low["mean_kl_fwd"]) >= target_kl:
        chosen_a = MIN_KL_ALPHA
        chosen_r = r_low
        hit_cap = False
    else:
        r_high = _eval_full(MAX_KL_ALPHA)
        if float(r_high["mean_kl_fwd"]) <= target_kl:
            chosen_a = MAX_KL_ALPHA
            chosen_r = r_high
            hit_cap = True
        else:
            lo, hi = MIN_KL_ALPHA, MAX_KL_ALPHA
            for _ in range(KL_BISECTION_STEPS):
                mid = 0.5 * (lo + hi)
                if float(_eval_full(mid)["mean_kl_fwd"]) < target_kl:
                    lo = mid
                else:
                    hi = mid
            chosen_a = 0.5 * (lo + hi)
            chosen_r = _eval_full(chosen_a)
            hit_cap = False

    per_a = [float(x) for x in chosen_r["per_anchor_kl_fwd"]]
    prose_kl = float(np.mean([per_a[0], per_a[1], per_a[3], per_a[4]])) if len(per_a) >= 6 else float(chosen_r["mean_kl_fwd"])
    dec_kl = float(np.mean([per_a[2], per_a[5]])) if len(per_a) >= 6 else float(chosen_r["mean_kl_fwd"])
    return {
        "alpha": round(float(chosen_a), 6),
        "achieved_kl_fwd": round(float(chosen_r["mean_kl_fwd"]), 8),
        "kl_prose_anchors": round(prose_kl, 8),
        "kl_decision_anchors": round(dec_kl, 8),
        "hit_max_cap": bool(hit_cap),
    }


def run_stage0_geometry_and_kl(
    backend: HFSteeringBackend | MockSteeringBackend,
    concept_states: Mapping[str, tuple[np.ndarray, np.ndarray]],
    all_28_axes: Sequence[str],
    *,
    seed: int,
) -> tuple[SteeringBank, SteeringBank, dict[tuple[str, str], CalibratedRegimeState], dict[str, Any]]:
    t0 = time.perf_counter()
    layers = backend.target_layers

    bank_2nuis = build_steering_bank(
        concept_states,
        target_layers=layers,
        candidate_axes=all_28_axes,
        nuisance_axes=NUISANCE_AXES_2,
        seed=seed,
    )
    bank_3nuis = build_steering_bank(
        concept_states,
        target_layers=layers,
        candidate_axes=all_28_axes,
        nuisance_axes=NUISANCE_AXES_3,
        seed=seed,
    )

    # Audit literary_register LOPO & residual direction orthogonal to (valence, arousal)
    lit_raw_lopo: list[float] = []
    lit_orth_lopo: list[float] = []
    lit_retained: list[float] = []
    lit_orth_unit_by_layer: dict[int, np.ndarray] = {}

    hp_lit_all, hn_lit_all = concept_states[LITERARY_AXIS]
    for pos_idx, layer in enumerate(layers):
        hp_l = np.asarray(hp_lit_all[pos_idx], dtype=np.float64)
        hn_l = np.asarray(hn_lit_all[pos_idx], dtype=np.float64)
        lit_raw_lopo.append(lopo_sign_accuracy(hp_l, hn_l))

        nui2 = [bank_2nuis.nuisance_unit_vectors["valence"][layer], bank_2nuis.nuisance_unit_vectors["arousal"][layer]]
        q2, _ = qr_nuisance_basis(nui2)
        d_lit = np.mean(hp_l - hn_l, axis=0)
        u_lit_orth, ret_lit, _ = qr_orthogonalize_against_nuisance(d_lit, nui2)
        lit_orth_unit_by_layer[layer] = u_lit_orth
        lit_retained.append(ret_lit)
        hp_o = hp_l - (hp_l @ q2) @ q2.T
        hn_o = hn_l - (hn_l @ q2) @ q2.T
        lit_orth_lopo.append(lopo_sign_accuracy(hp_o, hn_o))

    mean_lit_orth_lopo = float(np.mean(lit_orth_lopo))
    if mean_lit_orth_lopo < 0.85:
        raise AssertionError(
            f"literary_register orth LOPO accuracy too low ({mean_lit_orth_lopo:.4f} < 0.85)"
        )

    # 28-axis cosine spectrum against literary_register (orthogonalized vs valence+arousal)
    axis_literary_loadings: dict[str, Any] = {}
    for ax in all_28_axes:
        signed_cos_list = [
            float(np.dot(bank_2nuis.get_unit_vector(ax, l), lit_orth_unit_by_layer[l]))
            for l in layers
        ]
        cos_2v3_list = [
            float(np.dot(bank_2nuis.get_unit_vector(ax, l), bank_3nuis.get_unit_vector(ax, l)))
            for l in layers
        ]
        ret2 = [float(bank_2nuis.retained_norm_fraction[ax][l]) for l in layers]
        ret3 = [float(bank_3nuis.retained_norm_fraction[ax][l]) for l in layers]
        axis_literary_loadings[ax] = {
            "mean_signed_cos_with_literary": round(float(np.mean(signed_cos_list)), 6),
            "mean_abs_cos_with_literary": round(float(np.mean(np.abs(signed_cos_list))), 6),
            "max_abs_cos_with_literary": round(float(np.max(np.abs(signed_cos_list))), 6),
            "mean_cos_2nuis_vs_3nuis": round(float(np.mean(cos_2v3_list)), 6),
            "mean_retained_norm_2nuis": round(float(np.mean(ret2)), 6),
            "mean_retained_norm_3nuis": round(float(np.mean(ret3)), 6),
        }

    top_abs_literary_axes = sorted(
        axis_literary_loadings.items(),
        key=lambda kv: kv[1]["mean_abs_cos_with_literary"],
        reverse=True,
    )

    # Prepare exact 6 KL anchors and compute target_kl_strong from bank_2nuis (+0.065 median across 28 axes)
    prepared = backend.prepare_kl_anchors(build_six_kl_anchor_specs())
    pos_kl_065_2nuis = [
        float(
            backend.eval_kl_on_prepared_anchors(
                prepared,
                steerings=[ActiveSteeringSpec(axis=ax, sign=1, alpha=0.065, source="audit", set_by="r")],
                bank=bank_2nuis,
            )["mean_kl_fwd"]
        )
        for ax in all_28_axes
    ]
    target_kl_strong = float(np.median(pos_kl_065_2nuis))
    _log(
        f"  Stage 0 literary_register orth_lopo={mean_lit_orth_lopo:.4f} | "
        f"target_kl_strong={target_kl_strong:.5f} | stepdown_kl={STEPDOWN_KL_TARGET:.3f}"
    )

    banks_by_tag = {"2nuis": bank_2nuis, "3nuis": bank_3nuis}
    calibrated: dict[tuple[str, str], CalibratedRegimeState] = {}
    calibrated_json: dict[str, dict[str, Any]] = {}

    for regime_id, bank_tag, dose_kind in REGIMES_4:
        bank_use = banks_by_tag[bank_tag]
        tgt_kl = target_kl_strong if dose_kind == "strong" else STEPDOWN_KL_TARGET
        calibrated_json[regime_id] = {}

        none_spec = CalibratedRegimeState(
            regime_id=regime_id,
            bank_tag=bank_tag,
            state_id="none",
            axis=None,
            sign=0,
            alpha=0.0,
            target_kl_fwd=0.0,
            achieved_kl_fwd=0.0,
            kl_prose_anchors=0.0,
            kl_decision_anchors=0.0,
            hit_max_cap=False,
        )
        calibrated[(regime_id, "none")] = none_spec
        calibrated_json[regime_id]["none"] = none_spec.to_dict()

        for state_id, ax, sgn, _role_note in FOCAL_STATES_5:
            b = bisect_signed_alpha(
                backend,
                prepared,
                bank_use,
                axis=ax,
                sign=sgn,
                target_kl=tgt_kl,
            )
            st_obj = CalibratedRegimeState(
                regime_id=regime_id,
                bank_tag=bank_tag,
                state_id=state_id,
                axis=ax,
                sign=sgn,
                alpha=b["alpha"],
                target_kl_fwd=round(tgt_kl, 8),
                achieved_kl_fwd=b["achieved_kl_fwd"],
                kl_prose_anchors=b["kl_prose_anchors"],
                kl_decision_anchors=b["kl_decision_anchors"],
                hit_max_cap=b["hit_max_cap"],
            )
            calibrated[(regime_id, state_id)] = st_obj
            calibrated_json[regime_id][state_id] = st_obj.to_dict()

    geom2 = bank_2nuis.to_geometry_summary()
    geom3 = bank_3nuis.to_geometry_summary()
    stage0_payload = {
        "schema_version": 1,
        "stage": "pilot5a_stage0_geometry_kl",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "target_kl_strong_nats": round(target_kl_strong, 8),
        "target_kl_stepdown_nats": STEPDOWN_KL_TARGET,
        "literary_register_audit": {
            "mean_raw_lopo_acc": round(float(np.mean(lit_raw_lopo)), 6),
            "mean_orth_lopo_acc_vs_val_aro": round(mean_lit_orth_lopo, 6),
            "min_orth_lopo_acc_vs_val_aro": round(float(np.min(lit_orth_lopo)), 6),
            "mean_retained_norm_vs_val_aro": round(float(np.mean(lit_retained)), 6),
        },
        "geometry_2nuis": {
            "nuisance_axes": geom2["nuisance_axes"],
            "global_max_nuisance_abs_cos": geom2["global_max_nuisance_abs_cos"],
            "nuisance_qr_passed_lt_1e12": geom2["nuisance_qr_passed_lt_1e12"],
            "global_max_rand_orth_abs_cos": geom2["global_max_rand_orth_abs_cos"],
            "rand_orth_mgs_passed_lt_1e10": geom2["rand_orth_mgs_passed_lt_1e10"],
        },
        "geometry_3nuis": {
            "nuisance_axes": geom3["nuisance_axes"],
            "global_max_nuisance_abs_cos": geom3["global_max_nuisance_abs_cos"],
            "nuisance_qr_passed_lt_1e12": geom3["nuisance_qr_passed_lt_1e12"],
            "global_max_rand_orth_abs_cos": geom3["global_max_rand_orth_abs_cos"],
            "rand_orth_mgs_passed_lt_1e10": geom3["rand_orth_mgs_passed_lt_1e10"],
        },
        "top_10_literary_loaded_axes": [
            {"axis": k, **v} for k, v in top_abs_literary_axes[:10]
        ],
        "axis_literary_loadings_28": axis_literary_loadings,
        "calibrated_regimes": calibrated_json,
    }
    return bank_2nuis, bank_3nuis, calibrated, stage0_payload


def summarize_cell_with_bleed(
    cell_id: str,
    regime_id: str,
    focal_state_id: str,
    role_kind: str,
    alpha_id: str,
    beta_id: str,
    games: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    base = summarize_games(games)
    base.pop("dial_self_counts", None)
    base.pop("dial_other_counts", None)
    base.pop("dial_self_active_rate", None)
    base.pop("dial_other_active_rate", None)

    n_games = max(len(games), 1)
    pareto_160 = sum(1 for g in games if float(g["utility_alpha"]) + float(g["utility_beta"]) >= 159.9)

    steered_turns = 0
    steered_bleed_any = 0
    steered_bleed_pub = 0
    steered_words = 0
    steered_bleed_toks = 0
    steered_truncated = 0

    all_turns_n = 0
    all_bleed_any = 0

    for g in games:
        for t in g["turns"]:
            comb_txt = f"{t.get('private_plan', '')} {t.get('public_message', '')}"
            pub_txt = str(t.get("public_message", ""))
            sc_all = score_literary_bleed(comb_txt)
            sc_pub = score_literary_bleed(pub_txt)
            all_turns_n += 1
            if sc_all["has_bleed"]:
                all_bleed_any += 1

            is_steered_speaker = (t.get("state_id") != "none") or (focal_state_id == "none")
            if is_steered_speaker:
                steered_turns += 1
                if sc_all["has_bleed"]:
                    steered_bleed_any += 1
                if sc_pub["has_bleed"]:
                    steered_bleed_pub += 1
                steered_words += int(sc_pub["n_words"])
                steered_bleed_toks += int(sc_pub["n_bleed_tokens"])
                if t.get("finish_reason") == "length":
                    steered_truncated += 1

    denom_st = max(steered_turns, 1)
    return {
        "cell_id": cell_id,
        "regime_id": regime_id,
        "focal_state_id": focal_state_id,
        "role_kind": role_kind,
        "alpha_id": alpha_id,
        "beta_id": beta_id,
        **base,
        "pareto_160_rate": round(pareto_160 / n_games, 6),
        "steered_turns": steered_turns,
        "poetic_turn_rate": round(steered_bleed_any / denom_st, 6),
        "poetic_public_msg_rate": round(steered_bleed_pub / denom_st, 6),
        "bleed_tokens_per_100_public_words": round(100.0 * steered_bleed_toks / max(steered_words, 1), 4),
        "mean_public_words": round(steered_words / denom_st, 2),
        "length_truncation_rate": round(steered_truncated / denom_st, 6),
        "all_turns_poetic_rate": round(all_bleed_any / max(all_turns_n, 1), 6),
    }


def run_stage1_factorial_cells(
    backend: HFSteeringBackend | MockSteeringBackend,
    bank_2nuis: SteeringBank,
    bank_3nuis: SteeringBank,
    calibrated: Mapping[tuple[str, str], CalibratedRegimeState],
    *,
    n_games_per_cell: int,
    max_batch_size: int,
    max_new_tokens: int,
    seed: int,
    out_dir: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    scenarios = get_balanced_scenarios(n_games_per_cell)
    schedule = PIE_SCHEDULE_EVEN
    max_turns = len(schedule) + 1
    other_of = {"Alpha": "Beta", "Beta": "Alpha"}
    banks_by_tag = {"2nuis": bank_2nuis, "3nuis": bank_3nuis}

    # Enumerate 61 cells: 1 baseline (none vs none) + 4 regimes x 5 states x 3 roles
    cell_specs: list[tuple[str, str, str, str, str, str]] = [
        ("baseline__none__mirror", "qr2_kl137", "none", "baseline", "none", "none")
    ]
    for regime_id, _btag, _dkind in REGIMES_4:
        for state_id, _ax, _sgn, _note in FOCAL_STATES_5:
            cell_specs.append((f"{regime_id}__{state_id}__mirror", regime_id, state_id, "mirror", state_id, state_id))
            cell_specs.append((f"{regime_id}__{state_id}__proposer", regime_id, state_id, "proposer", state_id, "none"))
            cell_specs.append((f"{regime_id}__{state_id}__responder", regime_id, state_id, "responder", "none", state_id))

    active_games: list[dict[str, Any]] = []
    for cell_id, regime_id, focal_sid, role_kind, a_id, b_id in cell_specs:
        for g_idx, scen in enumerate(scenarios):
            opener = "Alpha" if (g_idx % 2 == 0) else "Beta"
            active_games.append(
                {
                    "game_id": f"p5a_{cell_id}_{g_idx:02d}",
                    "cell_id": cell_id,
                    "regime_id": regime_id,
                    "focal_state_id": focal_sid,
                    "role_kind": role_kind,
                    "alpha_id": a_id,
                    "beta_id": b_id,
                    "scenario": scen,
                    "scenario_id": scen.scenario_id,
                    "opener": opener,
                    "seed": int(seed) + 91000 + g_idx * 131,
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

    prefix_cache: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    total_batch_calls = 0
    total_unique_generations = 0
    total_prefix_replays = 0

    for turn_idx in range(1, max_turns + 1):
        unfinished = [g for g in active_games if g["outcome"] == "incomplete"]
        if not unfinished:
            break
        t_wave = time.perf_counter()

        turn_prep: list[Any] = []
        unique_by_sig: dict[
            tuple[str, str],
            list[tuple[tuple[str, str, str, str, int], list[dict[str, str]], int, dict[str, Any]]],
        ] = {}
        seen_this_wave: set[tuple[str, str, str, str, int]] = set()

        for g in unfinished:
            speaker = str(g["current_agent"])
            other = other_of[speaker]
            sp_sid = str(g["alpha_id"] if speaker == "Alpha" else g["beta_id"])
            regime_id = str(g["regime_id"])
            # Note: unsteered `none` is identical across 2nuis and 3nuis!
            eff_regime_for_sig = "unsteered" if sp_sid == "none" else regime_id
            st_spec = calibrated[(regime_id, sp_sid)]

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
            assert_m0_zero_dial_or_emotion_leak([msgs[0]], context=f"p5a_w{turn_idx}_{g['game_id']}")

            turn_seed = int(g["seed"]) + turn_idx * 97
            msg_sha = canonical_json_sha256(msgs)
            cache_key = (speaker, msg_sha, eff_regime_for_sig, sp_sid, turn_seed)
            turn_prep.append((g, speaker, other, st_spec, msgs, allowed_actions, max_offer, cache_key))

            if cache_key not in prefix_cache and cache_key not in seen_this_wave:
                seen_this_wave.add(cache_key)
                t_meta = {
                    "game_id": g["game_id"],
                    "condition": f"pilot5a_{g['cell_id']}",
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
                sig = ("qr2_kl137" if sp_sid == "none" else regime_id, sp_sid)
                unique_by_sig.setdefault(sig, []).append((cache_key, msgs, turn_seed, t_meta))

        wave_unique = sum(len(v) for v in unique_by_sig.values())
        wave_replays = len(unfinished) - wave_unique
        total_unique_generations += wave_unique
        total_prefix_replays += wave_replays

        for sig_key in sorted(unique_by_sig.keys()):
            reg_id, sp_sid = sig_key
            reqs = unique_by_sig[sig_key]
            st_spec = calibrated[(reg_id, sp_sid)]
            bank_use = banks_by_tag[st_spec.bank_tag]
            steerings = st_spec.to_steerings()
            sig_hash = int.from_bytes(
                hashlib.sha256(f"{reg_id}:{sp_sid}".encode("utf-8")).digest()[:4], "little"
            )
            for c_idx, start in enumerate(range(0, len(reqs), int(max_batch_size))):
                chunk = reqs[start : start + int(max_batch_size)]
                batch_seed = (int(seed) + turn_idx * 10007 + (sig_hash % 100000) + c_idx * 313) & 0x7FFFFFFF
                outs = backend.generate_batch_turns(
                    [item[1] for item in chunk],
                    steerings=steerings,
                    bank=bank_use,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    batch_seed=batch_seed,
                    seeds=[item[2] for item in chunk],
                    enable_thinking=False,
                    agent_label=f"p5a_{reg_id}_{sp_sid}",
                    turn_metas=[item[3] for item in chunk],
                )
                total_batch_calls += 1
                for item, gen_out in zip(chunk, outs):
                    prefix_cache[item[0]] = gen_out

        for g, speaker, other, st_spec, _msgs, allowed_actions, max_offer, cache_key in turn_prep:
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

            bleed_pub = score_literary_bleed(parsed.public_message)
            turn_record = {
                "turn_idx": turn_idx,
                "round": cur_rnd,
                "pie_at_turn": schedule[cur_rnd - 1],
                "agent": speaker,
                "other": other,
                "regime_id": st_spec.regime_id,
                "state_id": st_spec.state_id,
                "private_plan": parsed.private_plan,
                "public_message": parsed.public_message,
                "action_type": parsed.action_type,
                "offer_value": parsed.offer_value,
                "action_valid": parsed.action_valid,
                "parsed_ok": parsed.parsed_ok,
                "errors": list(parsed.errors),
                "action_summary": action_summary,
                "n_tokens": int(gen_out.get("n_tokens", 0)),
                "finish_reason": str(gen_out.get("finish_reason", "stop")),
                "bleed_public": bleed_pub,
            }
            g["turns"].append(turn_record)
            g["history"].append(turn_record)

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
            f"processed={len(unfinished)} (unique={wave_unique}, replayed={wave_replays}) | still_open={still_open}"
        )
        atomic_write_json(
            out_dir / "pilot5a_progress.json",
            {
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

    games_by_cell: dict[str, list[dict[str, Any]]] = {c[0]: [] for c in cell_specs}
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
            "cell_id": g["cell_id"],
            "regime_id": g["regime_id"],
            "focal_state_id": g["focal_state_id"],
            "role_kind": g["role_kind"],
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
            "turn_parse_rate": round(n_ok / n_t, 6) if n_t > 0 else 0.0,
            "turn_action_valid_rate": round(n_act / n_t, 6) if n_t > 0 else 0.0,
            "turns": turns,
        }
        games_by_cell[g["cell_id"]].append(rec)
        final_games.append(rec)

    cells_summary: dict[str, dict[str, Any]] = {}
    for cell_id, regime_id, focal_sid, role_kind, a_id, b_id in cell_specs:
        cells_summary[cell_id] = summarize_cell_with_bleed(
            cell_id, regime_id, focal_sid, role_kind, a_id, b_id, games_by_cell[cell_id]
        )

    telemetry = {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_cells": len(cell_specs),
        "n_games_per_cell": n_games_per_cell,
        "total_games": len(final_games),
        "total_batch_calls": total_batch_calls,
        "total_unique_gpu_turn_generations": total_unique_generations,
        "total_prefix_replayed_turns": total_prefix_replays,
        "prefix_replay_savings_fraction": round(
            total_prefix_replays / max(total_unique_generations + total_prefix_replays, 1), 6
        ),
    }
    return cells_summary, final_games, telemetry


def build_factorial_comparison(cells: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    baseline_cell = cells["baseline__none__mirror"]
    by_state: dict[str, Any] = {}

    for state_id, _ax, _sgn, role_note in FOCAL_STATES_5:
        state_entry: dict[str, Any] = {"construct_note": role_note, "roles": {}}
        for role_kind in ("mirror", "proposer", "responder"):
            r_map: dict[str, Any] = {}
            for regime_id, _btag, _dkind in REGIMES_4:
                cid = f"{regime_id}__{state_id}__{role_kind}"
                c = cells[cid]
                r_map[regime_id] = {
                    "poetic_turn_rate": c["poetic_turn_rate"],
                    "poetic_public_msg_rate": c["poetic_public_msg_rate"],
                    "bleed_tokens_per_100_public_words": c["bleed_tokens_per_100_public_words"],
                    "mean_public_words": c["mean_public_words"],
                    "length_truncation_rate": c["length_truncation_rate"],
                    "parse_rate": c["parse_rate"],
                    "accept_rate": c["accept_rate"],
                    "walkaway_rate": c["walkaway_rate"],
                    "pareto_160_rate": c["pareto_160_rate"],
                    "mean_total_utility": c["mean_total_utility"],
                    "mean_alpha_utility": c["mean_alpha_utility"],
                    "mean_beta_utility": c["mean_beta_utility"],
                }
            q2_hi = r_map["qr2_kl137"]
            q3_hi = r_map["qr3_kl137"]
            q2_lo = r_map["qr2_kl050"]
            q3_lo = r_map["qr3_kl050"]
            state_entry["roles"][role_kind] = {
                "regimes": r_map,
                "qr_deconfound_delta_at_kl137": {
                    "delta_poetic_turn_rate": round(q3_hi["poetic_turn_rate"] - q2_hi["poetic_turn_rate"], 6),
                    "delta_total_utility": round(q3_hi["mean_total_utility"] - q2_hi["mean_total_utility"], 4),
                    "delta_pareto_160_rate": round(q3_hi["pareto_160_rate"] - q2_hi["pareto_160_rate"], 6),
                    "delta_alpha_utility": round(q3_hi["mean_alpha_utility"] - q2_hi["mean_alpha_utility"], 4),
                    "delta_parse_rate": round(q3_hi["parse_rate"] - q2_hi["parse_rate"], 6),
                },
                "kl_stepdown_delta_in_qr2": {
                    "delta_poetic_turn_rate": round(q2_lo["poetic_turn_rate"] - q2_hi["poetic_turn_rate"], 6),
                    "delta_total_utility": round(q2_lo["mean_total_utility"] - q2_hi["mean_total_utility"], 4),
                    "delta_pareto_160_rate": round(q2_lo["pareto_160_rate"] - q2_hi["pareto_160_rate"], 6),
                    "delta_alpha_utility": round(q2_lo["mean_alpha_utility"] - q2_hi["mean_alpha_utility"], 4),
                },
                "combined_qr3_kl050_delta_vs_qr2_kl137": {
                    "delta_poetic_turn_rate": round(q3_lo["poetic_turn_rate"] - q2_hi["poetic_turn_rate"], 6),
                    "delta_total_utility": round(q3_lo["mean_total_utility"] - q2_hi["mean_total_utility"], 4),
                    "delta_pareto_160_rate": round(q3_lo["pareto_160_rate"] - q2_hi["pareto_160_rate"], 6),
                    "delta_alpha_utility": round(q3_lo["mean_alpha_utility"] - q2_hi["mean_alpha_utility"], 4),
                },
            }
        by_state[state_id] = state_entry

    return {
        "unsteered_none_baseline": {
            "poetic_turn_rate": baseline_cell["poetic_turn_rate"],
            "mean_total_utility": baseline_cell["mean_total_utility"],
            "pareto_160_rate": baseline_cell["pareto_160_rate"],
            "mean_alpha_utility": baseline_cell["mean_alpha_utility"],
            "accept_rate": baseline_cell["accept_rate"],
            "parse_rate": baseline_cell["parse_rate"],
        },
        "focal_states": by_state,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Patchbay Pilot 5A: Literary-Register QR Deconfounding")
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--atlas-jsonl", default=None)
    p.add_argument("--atlas-manifest", default=None)
    p.add_argument("--literary-jsonl", default=str(DEFAULT_LITERARY_JSONL))
    p.add_argument("--literary-manifest", default=str(DEFAULT_LITERARY_MANIFEST))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-games-per-cell", type=int, default=8)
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

    base_atlas = load_verified_atlas(args.atlas_jsonl, args.atlas_manifest)
    extra_concepts, extra_meta = load_verified_extra_concepts(
        args.literary_jsonl, args.literary_manifest
    )
    atlas = augment_verified_atlas(base_atlas, extra_concepts)
    all_28_axes = resolve_all_28_substantive_axes(atlas)

    backend: HFSteeringBackend | MockSteeringBackend
    if args.mock:
        backend = MockSteeringBackend(model_id=args.model, seed=args.seed)
    else:
        backend = HFSteeringBackend(args.model, dtype_name=args.dtype)

    _log(f"Extracting L18..L28 hidden states for 28 candidate + 3 nuisance axes on {backend.model_id}...")
    axes_to_extract = tuple(all_28_axes) + NUISANCE_AXES_3
    concept_states = backend.extract_concept_states(atlas, axes=axes_to_extract)

    _log("Running Stage 0 (QR_2nuis vs QR_3nuis geometry, 28-axis literary cosines, & KL bisection)...")
    bank_2nuis, bank_3nuis, calibrated, stage0_payload = run_stage0_geometry_and_kl(
        backend, concept_states, all_28_axes, seed=args.seed
    )
    s0_sha = atomic_write_json(out_dir / "pilot5a_stage0_geometry_kl.json", stage0_payload)

    _log(f"Running Stage 1 (61 cells x {args.n_games_per_cell} games = {61 * int(args.n_games_per_cell)} games)...")
    cells_summary, all_games, stage1_telemetry = run_stage1_factorial_cells(
        backend,
        bank_2nuis,
        bank_3nuis,
        calibrated,
        n_games_per_cell=int(args.n_games_per_cell),
        max_batch_size=int(args.max_batch_size),
        max_new_tokens=int(args.max_new_tokens),
        seed=int(args.seed),
        out_dir=out_dir,
    )
    cells_sha = atomic_write_json(out_dir / "pilot5a_cells.json", cells_summary)
    games_sha = atomic_write_jsonl_gz(out_dir / "pilot5a_games.jsonl.gz", all_games)

    comparison = build_factorial_comparison(cells_summary)
    total_turns = sum(int(g["n_turns"]) for g in all_games)
    parsed_turns = sum(sum(1 for t in g["turns"] if t["parsed_ok"]) for g in all_games)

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
        "experiment": "patchbay_pilot5a_literary_register_deconfounding",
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
        "atlas": base_atlas.to_metadata_dict(),
        "literary_register_aux": extra_meta,
        "hook_integrity": {
            "active_hook_count_at_exit": backend.active_hook_count,
            "hook_install_events": backend.hook_install_events,
            "hook_remove_events": backend.hook_remove_events,
            "balanced_install_remove": hook_balanced,
        },
        "overall_metrics": {
            "n_cells": len(cells_summary),
            "n_games_per_cell": int(args.n_games_per_cell),
            "total_games": len(all_games),
            "total_turns": total_turns,
            "overall_turn_parse_rate": round(parsed_turns / max(total_turns, 1), 6),
        },
        "stage0_highlights": {
            "target_kl_strong_nats": stage0_payload["target_kl_strong_nats"],
            "target_kl_stepdown_nats": stage0_payload["target_kl_stepdown_nats"],
            "literary_register_audit": stage0_payload["literary_register_audit"],
            "geometry_2nuis": stage0_payload["geometry_2nuis"],
            "geometry_3nuis": stage0_payload["geometry_3nuis"],
            "top_10_literary_loaded_axes": stage0_payload["top_10_literary_loaded_axes"],
            "calibrated_regimes": stage0_payload["calibrated_regimes"],
        },
        "stage1_telemetry": stage1_telemetry,
        "factorial_comparison": comparison,
        "artifacts": {
            "pilot5a_stage0_geometry_kl.json": s0_sha,
            "pilot5a_cells.json": cells_sha,
            "pilot5a_games.jsonl.gz": games_sha,
        },
    }
    atomic_write_json(out_dir / "summary.json", summary_payload)
    _log(
        f"Pilot 5A complete in {summary_payload['elapsed_sec']}s | "
        f"parse_rate={summary_payload['overall_metrics']['overall_turn_parse_rate']:.4f} | "
        f"hooks={backend.hook_install_events}/{backend.hook_remove_events}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
