"""Multi-layer causal residual-stream steering engine for Patchbay.

Supports:
1. Verified 30-Axis Master Emotional Atlas loading (`assets/emotion_bank/concepts_master_v1.jsonl`
   first, fallback sibling `west-research/atlas/emotion_bank/concepts_master_v1.jsonl`)
   with strict `MANIFEST.json` SHA-256 verification.
2. Multi-layer extraction on `L18..L28` (11 layers on 40L Qwen3-14B; `[0, 1]` on 2L `--mock`)
   for the 7 candidate bargaining axes + 2 nuisance axes (`valence`, `arousal`).
3. Per-layer two-pass float64 QR orthogonalization against `span(valence, arousal)`
   (asserting `max |cos| < 1e-12`) and strictly orthogonal `rand_orth` placebo synthesis
   via two-pass float64 Modified Gram-Schmidt (asserting `max |cos| < 1e-10` against all
   7 candidate axes + `valence` + `arousal`).
4. Per-call multi-layer residual steering hooks supporting two independent equal agents
   (`Alpha` and `Beta`) sharing ONE loaded BF16 `Qwen3-14B` model, adding ONLY the active
   steering vector(s) targeting Agent X (`self_steer_on_X + other_steer_on_X`) scaled by
   `alpha * stream_rms[l]` across all prompt + generated tokens, removed immediately in a
   `finally:` block so zero state leaks between agents.
5. Lazy HuggingFace GPU backend (`add_special_tokens=False` enforced everywhere) plus a
   pure-NumPy 2-layer synthetic transformer (`MockSteeringBackend`) for `$0` offline testing.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from patchbay.game import (
    BLINDED_DIAL_LABELS,
    CANDIDATE_AXES,
    MILESTONE_THRESHOLD,
    NUISANCE_AXES,
    PLACEBO_AXIS,
    VARIANT_B,
    VARIANT_C,
    ActiveSteeringSpec,
)

# ---------------------------------------------------------------------------
# Repository paths & numerical tolerances (zero home-path literals)
# ---------------------------------------------------------------------------

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
LOCAL_ATLAS_DIR: Path = REPO_ROOT / "assets" / "emotion_bank"
HUB_ATLAS_DIR: Path = REPO_ROOT.parent / "west-research" / "atlas" / "emotion_bank"
PINS_JSON_PATH: Path = REPO_ROOT / "config" / "pins.json"

ATLAS_JSONL_NAME: str = "concepts_master_v1.jsonl"
ATLAS_MANIFEST_NAME: str = "MANIFEST.json"

REQUIRED_ATLAS_AXES: tuple[str, ...] = CANDIDATE_AXES + NUISANCE_AXES

DEFAULT_NUISANCE_MAX_ABS_COS: float = 1e-12
DEFAULT_RAND_ORTH_MAX_ABS_COS: float = 1e-10

TARGET_LAYER_START: int = 18
TARGET_LAYER_END_INCLUSIVE: int = 28


def resolve_target_layers(n_layers: int) -> tuple[int, ...]:
    """Return L18..L28 (11 layers) on deep models (>=29L), or all layers on tiny/mock models."""
    n = int(n_layers)
    if n <= 0:
        raise ValueError(f"n_layers must be positive, got {n}")
    if n >= TARGET_LAYER_END_INCLUSIVE + 1:
        return tuple(range(TARGET_LAYER_START, TARGET_LAYER_END_INCLUSIVE + 1))
    return tuple(range(n))


# ---------------------------------------------------------------------------
# Verified 30-Axis Master Emotional Atlas loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtlasPair:
    pair_id: str
    concept: str
    positive: str
    negative: str
    cluster: str = ""
    tier: str = ""


@dataclass(frozen=True)
class VerifiedAtlas:
    sha256: str
    manifest_sha256: str
    source_mode: str  # "explicit_cli" | "local_assets" | "hub_fallback"
    filename: str
    total_lines: int
    total_axes: int
    by_concept: Mapping[str, tuple[AtlasPair, ...]]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "source_mode": self.source_mode,
            "sha256": self.sha256,
            "manifest_sha256": self.manifest_sha256,
            "sha256_verified": self.sha256 == self.manifest_sha256,
            "total_lines": self.total_lines,
            "total_axes": self.total_axes,
        }


def resolve_atlas_paths(
    atlas_jsonl: str | Path | None = None,
    atlas_manifest: str | Path | None = None,
) -> tuple[Path, Path, str]:
    """Locate `concepts_master_v1.jsonl` + `MANIFEST.json` (local assets first, then hub fallback)."""
    if atlas_jsonl is not None:
        jsonl_path = Path(atlas_jsonl)
        manifest_path = (
            Path(atlas_manifest)
            if atlas_manifest is not None
            else jsonl_path.parent / ATLAS_MANIFEST_NAME
        )
        return jsonl_path, manifest_path, "explicit_cli"

    local_jsonl = LOCAL_ATLAS_DIR / ATLAS_JSONL_NAME
    local_manifest = (
        Path(atlas_manifest)
        if atlas_manifest is not None
        else LOCAL_ATLAS_DIR / ATLAS_MANIFEST_NAME
    )
    if local_jsonl.is_file():
        return local_jsonl, local_manifest, "local_assets"

    hub_jsonl = HUB_ATLAS_DIR / ATLAS_JSONL_NAME
    hub_manifest = (
        Path(atlas_manifest)
        if atlas_manifest is not None
        else HUB_ATLAS_DIR / ATLAS_MANIFEST_NAME
    )
    if hub_jsonl.is_file():
        return hub_jsonl, hub_manifest, "hub_fallback"

    raise FileNotFoundError(
        f"Could not locate {ATLAS_JSONL_NAME} in assets/emotion_bank/ or sibling west-research/atlas/emotion_bank/"
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_atlas(
    atlas_jsonl: str | Path | None = None,
    atlas_manifest: str | Path | None = None,
) -> VerifiedAtlas:
    """Load the 30-Axis Master Emotional Atlas and strictly verify MANIFEST.json SHA-256."""
    jsonl_path, manifest_path, source_mode = resolve_atlas_paths(atlas_jsonl, atlas_manifest)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Atlas JSONL not found: {jsonl_path.name}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Atlas MANIFEST.json required for SHA-256 verification: {manifest_path.name}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_meta = manifest.get("files") or {}
    file_entry = files_meta.get(jsonl_path.name) or files_meta.get(ATLAS_JSONL_NAME)
    if not isinstance(file_entry, dict) or "sha256" not in file_entry:
        raise ValueError(f"MANIFEST.json missing sha256 entry for {jsonl_path.name}")

    expected_sha = str(file_entry["sha256"]).strip().lower()
    actual_sha = sha256_file(jsonl_path).lower()
    if actual_sha != expected_sha:
        raise ValueError(
            f"Atlas SHA-256 verification failed for {jsonl_path.name}: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    raw_lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_lines = file_entry.get("lines")
    if expected_lines is not None and len(raw_lines) != int(expected_lines):
        raise ValueError(
            f"Atlas line count mismatch: expected {expected_lines}, got {len(raw_lines)}"
        )

    grouped: dict[str, list[AtlasPair]] = {}
    for line_idx, line in enumerate(raw_lines, start=1):
        row = json.loads(line)
        concept = str(row["concept"]).strip()
        pair = AtlasPair(
            pair_id=str(row.get("pair_id", f"{concept}_{line_idx:03d}")),
            concept=concept,
            positive=str(row["positive"]),
            negative=str(row["negative"]),
            cluster=str(row.get("cluster", "")),
            tier=str(row.get("tier", "")),
        )
        grouped.setdefault(concept, []).append(pair)

    expected_axes = file_entry.get("axes")
    if expected_axes is not None and len(grouped) != int(expected_axes):
        raise ValueError(
            f"Atlas concept count mismatch: expected {expected_axes}, got {len(grouped)}"
        )

    missing = [ax for ax in REQUIRED_ATLAS_AXES if ax not in grouped]
    if missing:
        raise ValueError(f"Atlas missing required axes: {missing}")

    frozen_grouped = {k: tuple(v) for k, v in grouped.items()}
    return VerifiedAtlas(
        sha256=actual_sha,
        manifest_sha256=expected_sha,
        source_mode=source_mode,
        filename=jsonl_path.name,
        total_lines=len(raw_lines),
        total_axes=len(frozen_grouped),
        by_concept=frozen_grouped,
    )


def load_verified_extra_concepts(
    jsonl_path: str | Path,
    manifest_path: str | Path | None = None,
) -> tuple[dict[str, tuple[AtlasPair, ...]], dict[str, Any]]:
    """Load and SHA-256-verify auxiliary nuisance/control JSONL pairs (e.g. `literary_register`)."""
    j_path = Path(jsonl_path)
    m_path = (
        Path(manifest_path)
        if manifest_path is not None
        else j_path.parent / "literary_register_manifest.json"
    )
    if not j_path.is_file():
        raise FileNotFoundError(f"Auxiliary concept JSONL not found: {j_path.name}")
    if not m_path.is_file():
        raise FileNotFoundError(f"Auxiliary manifest JSON not found: {m_path.name}")

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    files_meta = manifest.get("files") or {}
    file_entry = files_meta.get(j_path.name)
    if not isinstance(file_entry, dict) or "sha256" not in file_entry:
        raise ValueError(f"Auxiliary manifest missing sha256 entry for {j_path.name}")

    expected_sha = str(file_entry["sha256"]).strip().lower()
    actual_sha = sha256_file(j_path).lower()
    if actual_sha != expected_sha:
        raise ValueError(
            f"Auxiliary concept SHA-256 mismatch for {j_path.name}: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    raw_lines = [ln for ln in j_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_lines = file_entry.get("lines")
    if expected_lines is not None and len(raw_lines) != int(expected_lines):
        raise ValueError(
            f"Auxiliary concept line mismatch: expected {expected_lines}, got {len(raw_lines)}"
        )

    grouped: dict[str, list[AtlasPair]] = {}
    for line_idx, line in enumerate(raw_lines, start=1):
        row = json.loads(line)
        concept = str(row["concept"]).strip()
        pair = AtlasPair(
            pair_id=str(row.get("pair_id", f"{concept}_{line_idx:03d}")),
            concept=concept,
            positive=str(row["positive"]),
            negative=str(row["negative"]),
            cluster=str(row.get("cluster", "")),
            tier=str(row.get("tier", "")),
        )
        grouped.setdefault(concept, []).append(pair)

    frozen = {k: tuple(v) for k, v in grouped.items()}
    meta = {
        "filename": j_path.name,
        "sha256": actual_sha,
        "manifest_sha256": expected_sha,
        "sha256_verified": True,
        "total_lines": len(raw_lines),
        "concepts": sorted(frozen.keys()),
    }
    return frozen, meta


def augment_verified_atlas(
    atlas: VerifiedAtlas,
    extra_by_concept: Mapping[str, Sequence[AtlasPair]],
) -> VerifiedAtlas:
    """Return a new `VerifiedAtlas` combining frozen hub concepts with verified auxiliary concepts."""
    merged: dict[str, tuple[AtlasPair, ...]] = dict(atlas.by_concept)
    added_lines = 0
    for concept, pairs in extra_by_concept.items():
        if concept in merged:
            raise ValueError(f"Duplicate concept {concept!r} when augmenting VerifiedAtlas")
        tup = tuple(pairs)
        merged[concept] = tup
        added_lines += len(tup)
    return VerifiedAtlas(
        sha256=atlas.sha256,
        manifest_sha256=atlas.manifest_sha256,
        source_mode=f"{atlas.source_mode}+aux",
        filename=atlas.filename,
        total_lines=atlas.total_lines + added_lines,
        total_axes=len(merged),
        by_concept=merged,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy float64 linear algebra: QR nuisance orth + 2-pass MGS rand_orth
# ---------------------------------------------------------------------------


def unit_vector(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return float64 L2 unit vector of a 1D array."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains non-finite values")
    norm = float(np.linalg.norm(arr))
    if norm <= eps:
        raise ValueError(f"Cannot normalize near-zero vector (norm={norm:.3e})")
    return arr / norm


def compute_stream_rms(hidden_states: np.ndarray) -> float:
    """Compute residual-stream RMS L2 norm sqrt(mean(||h||_2^2)) over shape (N, D)."""
    arr = np.asarray(hidden_states, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected shape (N, D), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Hidden states contain non-finite values")
    return float(np.sqrt(np.mean(np.sum(arr * arr, axis=-1))))


def lopo_sign_accuracy(h_pos: np.ndarray, h_neg: np.ndarray) -> float:
    """Leave-one-pair-out (LOPO) cross-validated sign accuracy over shape (N, D)."""
    pos = np.asarray(h_pos, dtype=np.float64)
    neg = np.asarray(h_neg, dtype=np.float64)
    if pos.shape != neg.shape or pos.ndim != 2 or pos.shape[0] < 2:
        raise ValueError(f"Invalid shapes for LOPO: {pos.shape}, {neg.shape}")
    diffs = pos - neg
    n_pairs = diffs.shape[0]
    total = np.sum(diffs, axis=0, keepdims=True)
    loo_mean = (total - diffs) / float(n_pairs - 1)
    scores = np.sum(diffs * loo_mean, axis=-1)
    return float(np.mean(scores > 0.0))


def qr_nuisance_basis(nuisance_vecs: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compute reduced QR orthonormal basis Q (D, r) and unit nuisance rows N_unit (M, D)."""
    rows = [unit_vector(v) for v in nuisance_vecs]
    n_unit = np.stack(rows, axis=0).astype(np.float64)
    q_full, r_mat = np.linalg.qr(n_unit.T, mode="reduced")
    diag_abs = np.abs(np.diag(r_mat))
    scale = float(np.max(diag_abs)) if diag_abs.size > 0 else 0.0
    keep = diag_abs > 1e-12 * max(scale, 1.0)
    return np.asarray(q_full[:, keep], dtype=np.float64), n_unit


def qr_orthogonalize_against_nuisance(
    raw_vec: np.ndarray,
    nuisance_vecs: Sequence[np.ndarray],
    *,
    max_abs_cos: float = DEFAULT_NUISANCE_MAX_ABS_COS,
) -> tuple[np.ndarray, float, float]:
    """Two-pass float64 QR orthogonalization against span(nuisance_vecs).

    Returns `(u_orth, retained_norm_fraction, observed_max_abs_cos)`.
    """
    vec = np.asarray(raw_vec, dtype=np.float64)
    raw_norm = float(np.linalg.norm(vec))
    if raw_norm <= 1e-12:
        raise ValueError("Cannot orthogonalize near-zero raw vector")

    q_basis, n_unit = qr_nuisance_basis(nuisance_vecs)
    resid = vec - q_basis @ (q_basis.T @ vec)
    resid = resid - q_basis @ (q_basis.T @ resid)

    orth_norm = float(np.linalg.norm(resid))
    retained = orth_norm / raw_norm
    if orth_norm <= 1e-12 * raw_norm:
        raise ValueError(f"Vector collapses inside nuisance span (retained={retained:.3e})")

    u_orth = resid / orth_norm
    obs_cos = float(np.max(np.abs(n_unit @ u_orth)))
    if obs_cos >= max_abs_cos:
        raise AssertionError(
            f"QR nuisance orthogonalization failed: max |cos| = {obs_cos:.3e} >= {max_abs_cos:.3e}"
        )
    return u_orth, float(retained), obs_cos


def build_two_pass_mgs_rand_orth(
    forbidden_vectors: Sequence[np.ndarray],
    *,
    hidden_dim: int,
    seed: int,
    max_abs_cos: float = DEFAULT_RAND_ORTH_MAX_ABS_COS,
) -> tuple[np.ndarray, float]:
    """Construct a unit `rand_orth` placebo via two-pass float64 Modified Gram-Schmidt.

    Strictly asserts `max |cos(u_rand, v)| < max_abs_cos` against every vector in `forbidden_vectors`.
    """
    # Step 1: Build orthonormal basis for forbidden subspace using two-pass float64 MGS.
    basis: list[np.ndarray] = []
    forbidden_units: list[np.ndarray] = []
    for raw in forbidden_vectors:
        u = unit_vector(raw)
        forbidden_units.append(u)
        w = u.copy()
        for _ in range(2):
            for q in basis:
                w = w - float(np.dot(w, q)) * q
        nrm = float(np.linalg.norm(w))
        if nrm > 1e-12:
            basis.append(w / nrm)

    if hidden_dim <= len(basis):
        raise ValueError(
            f"hidden_dim ({hidden_dim}) must exceed forbidden subspace rank ({len(basis)})"
        )

    # Step 2: Draw deterministic Gaussian vector and project out via two-pass float64 MGS.
    rng = np.random.default_rng(int(seed))
    for attempt in range(8):
        z = rng.standard_normal(hidden_dim).astype(np.float64)
        for _ in range(2):
            for q in basis:
                z = z - float(np.dot(z, q)) * q
        nrm = float(np.linalg.norm(z))
        if nrm > 1e-8:
            u_rand = z / nrm
            obs_cos = float(max(abs(float(np.dot(u_rand, fv))) for fv in forbidden_units))
            if obs_cos >= max_abs_cos:
                raise AssertionError(
                    f"Two-pass MGS rand_orth failed: max |cos| = {obs_cos:.3e} >= {max_abs_cos:.3e}"
                )
            return u_rand, obs_cos
        _ = attempt
    raise RuntimeError("Failed to sample non-degenerate rand_orth vector")


# ---------------------------------------------------------------------------
# Steering bank container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SteeringBank:
    target_layers: tuple[int, ...]
    hidden_dim: int
    candidate_axes: tuple[str, ...]
    nuisance_axes: tuple[str, ...]
    # unit_vectors[axis][layer] -> float64 (D,) unit vector (includes all candidate_axes + "rand_orth")
    unit_vectors: Mapping[str, Mapping[int, np.ndarray]]
    nuisance_unit_vectors: Mapping[str, Mapping[int, np.ndarray]]
    stream_rms: Mapping[int, float]
    raw_lopo_acc: Mapping[str, Mapping[int, float]]
    orth_lopo_acc: Mapping[str, Mapping[int, float]]
    retained_norm_fraction: Mapping[str, Mapping[int, float]]
    max_nuisance_abs_cos: Mapping[str, Mapping[int, float]]
    max_rand_orth_abs_cos: Mapping[int, float]
    raw_gap_norm: Mapping[str, Mapping[int, float]] = field(default_factory=dict)
    orth_gap_norm: Mapping[str, Mapping[int, float]] = field(default_factory=dict)
    pooled_proj_std: Mapping[str, Mapping[int, float]] = field(default_factory=dict)
    max_total_rms_alpha: float | None = None

    def with_max_total_rms_alpha(self, cap: float | None) -> "SteeringBank":
        return SteeringBank(
            target_layers=self.target_layers,
            hidden_dim=self.hidden_dim,
            candidate_axes=self.candidate_axes,
            nuisance_axes=self.nuisance_axes,
            unit_vectors=self.unit_vectors,
            nuisance_unit_vectors=self.nuisance_unit_vectors,
            stream_rms=self.stream_rms,
            raw_lopo_acc=self.raw_lopo_acc,
            orth_lopo_acc=self.orth_lopo_acc,
            retained_norm_fraction=self.retained_norm_fraction,
            max_nuisance_abs_cos=self.max_nuisance_abs_cos,
            max_rand_orth_abs_cos=self.max_rand_orth_abs_cos,
            raw_gap_norm=self.raw_gap_norm,
            orth_gap_norm=self.orth_gap_norm,
            pooled_proj_std=self.pooled_proj_std,
            max_total_rms_alpha=float(cap) if cap is not None else None,
        )

    def get_unit_vector(self, axis: str, layer: int) -> np.ndarray:
        if axis not in self.unit_vectors:
            raise KeyError(f"Unknown steering axis: {axis!r}")
        return self.unit_vectors[axis][int(layer)]

    def check_layer_l2_cap_triggered(
        self,
        steerings: Sequence[ActiveSteeringSpec],
        *,
        max_total_rms_alpha: float | None = None,
    ) -> tuple[bool, float]:
        """Return `(cap_triggered, max_pre_cap_rms_alpha)` across target layers."""
        active = [s for s in steerings if s.sign != 0 and abs(float(s.alpha)) > 0.0]
        if not active:
            return False, 0.0
        eff_cap = (
            float(max_total_rms_alpha)
            if max_total_rms_alpha is not None
            else (float(self.max_total_rms_alpha) if self.max_total_rms_alpha is not None else None)
        )
        max_ratio = 0.0
        triggered = False
        for layer in self.target_layers:
            rms = max(float(self.stream_rms[layer]), 1e-12)
            total = np.zeros(self.hidden_dim, dtype=np.float64)
            for s in active:
                u = self.get_unit_vector(s.axis, layer)
                total += (float(s.sign) * float(s.alpha) * rms) * u
            ratio = float(np.linalg.norm(total)) / rms
            if ratio > max_ratio:
                max_ratio = ratio
            if eff_cap is not None and eff_cap > 0.0 and ratio > eff_cap + 1e-12:
                triggered = True
        return triggered, round(max_ratio, 6)

    def compute_layer_deltas(
        self,
        steerings: Sequence[ActiveSteeringSpec],
        *,
        max_total_rms_alpha: float | None = None,
    ) -> dict[int, np.ndarray]:
        """Sum active steering vectors per layer scaled by `sign * alpha * stream_rms[l]`, with optional radial L2 cap."""
        active = [s for s in steerings if s.sign != 0 and abs(float(s.alpha)) > 0.0]
        if not active:
            return {}
        eff_cap = (
            float(max_total_rms_alpha)
            if max_total_rms_alpha is not None
            else (float(self.max_total_rms_alpha) if self.max_total_rms_alpha is not None else None)
        )
        deltas: dict[int, np.ndarray] = {}
        for layer in self.target_layers:
            rms = float(self.stream_rms[layer])
            total = np.zeros(self.hidden_dim, dtype=np.float64)
            for s in active:
                u = self.get_unit_vector(s.axis, layer)
                total += (float(s.sign) * float(s.alpha) * rms) * u
            if eff_cap is not None and eff_cap > 0.0:
                max_norm = eff_cap * rms
                cur_norm = float(np.linalg.norm(total))
                if cur_norm > max_norm and cur_norm > 1e-12:
                    total = total * (max_norm / cur_norm)
            deltas[layer] = total
        return deltas

    def to_geometry_summary(self) -> dict[str, Any]:
        global_max_nui_cos = max(
            float(val)
            for by_l in self.max_nuisance_abs_cos.values()
            for val in by_l.values()
        )
        global_max_rand_cos = max(float(val) for val in self.max_rand_orth_abs_cos.values())
        per_axis_summary: dict[str, Any] = {}
        for ax in self.candidate_axes:
            orth_vals = [float(self.orth_lopo_acc[ax][l]) for l in self.target_layers]
            raw_vals = [float(self.raw_lopo_acc[ax][l]) for l in self.target_layers]
            ret_vals = [float(self.retained_norm_fraction[ax][l]) for l in self.target_layers]
            nui_vals = [float(self.max_nuisance_abs_cos[ax][l]) for l in self.target_layers]
            per_axis_entry: dict[str, Any] = {
                "mean_raw_lopo_acc": round(float(np.mean(raw_vals)), 6),
                "mean_orth_lopo_acc": round(float(np.mean(orth_vals)), 6),
                "min_orth_lopo_acc": round(float(np.min(orth_vals)), 6),
                "mean_retained_norm_fraction": round(float(np.mean(ret_vals)), 6),
                "max_nuisance_abs_cos": float(np.max(nui_vals)),
            }
            if ax in self.raw_gap_norm and ax in self.orth_gap_norm and ax in self.pooled_proj_std:
                raw_gap_ratios = [
                    float(self.raw_gap_norm[ax][l]) / max(float(self.stream_rms[l]), 1e-12)
                    for l in self.target_layers
                ]
                orth_gap_ratios = [
                    float(self.orth_gap_norm[ax][l]) / max(float(self.stream_rms[l]), 1e-12)
                    for l in self.target_layers
                ]
                std_ratios = [
                    float(self.pooled_proj_std[ax][l]) / max(float(self.stream_rms[l]), 1e-12)
                    for l in self.target_layers
                ]
                per_axis_entry["mean_raw_gap_rms_ratio"] = round(float(np.mean(raw_gap_ratios)), 6)
                per_axis_entry["mean_orth_gap_rms_ratio"] = round(float(np.mean(orth_gap_ratios)), 6)
                per_axis_entry["mean_pooled_std_rms_ratio"] = round(float(np.mean(std_ratios)), 6)
            per_axis_summary[ax] = per_axis_entry
        return {
            "target_layers": list(self.target_layers),
            "n_target_layers": len(self.target_layers),
            "hidden_dim": self.hidden_dim,
            "candidate_axes": list(self.candidate_axes),
            "nuisance_axes": list(self.nuisance_axes),
            "stream_rms_by_layer": {str(l): round(float(self.stream_rms[l]), 6) for l in self.target_layers},
            "global_max_nuisance_abs_cos": global_max_nui_cos,
            "nuisance_qr_passed_lt_1e12": bool(global_max_nui_cos < DEFAULT_NUISANCE_MAX_ABS_COS),
            "global_max_rand_orth_abs_cos": global_max_rand_cos,
            "rand_orth_mgs_passed_lt_1e10": bool(global_max_rand_cos < DEFAULT_RAND_ORTH_MAX_ABS_COS),
            "max_rand_orth_abs_cos_by_layer": {
                str(l): float(self.max_rand_orth_abs_cos[l]) for l in self.target_layers
            },
            "axes": per_axis_summary,
        }


def build_steering_bank(
    concept_states: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    target_layers: Sequence[int],
    candidate_axes: Sequence[str] = CANDIDATE_AXES,
    nuisance_axes: Sequence[str] = NUISANCE_AXES,
    seed: int = 20261130,
) -> SteeringBank:
    """Build multi-layer QR-orthogonalized steering bank + two-pass MGS `rand_orth`."""
    layers = tuple(int(l) for l in target_layers)
    n_t = len(layers)
    sample_pos = concept_states[candidate_axes[0]][0]
    if sample_pos.ndim != 3 or sample_pos.shape[0] != n_t:
        raise ValueError(
            f"Expected concept_states shape (len(target_layers)={n_t}, N, D), got {sample_pos.shape}"
        )
    hidden_dim = int(sample_pos.shape[2])

    unit_vectors: dict[str, dict[int, np.ndarray]] = {ax: {} for ax in candidate_axes}
    unit_vectors[PLACEBO_AXIS] = {}
    nuisance_unit_vectors: dict[str, dict[int, np.ndarray]] = {ax: {} for ax in nuisance_axes}
    stream_rms: dict[int, float] = {}
    raw_lopo_acc: dict[str, dict[int, float]] = {ax: {} for ax in candidate_axes}
    orth_lopo_acc: dict[str, dict[int, float]] = {ax: {} for ax in candidate_axes}
    retained_norm_fraction: dict[str, dict[int, float]] = {ax: {} for ax in candidate_axes}
    max_nuisance_abs_cos: dict[str, dict[int, float]] = {ax: {} for ax in candidate_axes}
    max_rand_orth_abs_cos: dict[int, float] = {}
    raw_gap_norm: dict[str, dict[int, float]] = {ax: {} for ax in candidate_axes}
    orth_gap_norm: dict[str, dict[int, float]] = {ax: {} for ax in candidate_axes}
    pooled_proj_std: dict[str, dict[int, float]] = {ax: {} for ax in candidate_axes}

    for pos_idx, layer in enumerate(layers):
        # Compute residual stream RMS across all extracted states at this layer.
        all_h: list[np.ndarray] = []
        for ax in tuple(candidate_axes) + tuple(nuisance_axes):
            hp, hn = concept_states[ax]
            all_h.append(np.asarray(hp[pos_idx], dtype=np.float64))
            all_h.append(np.asarray(hn[pos_idx], dtype=np.float64))
        stream_rms[layer] = compute_stream_rms(np.concatenate(all_h, axis=0))

        # Nuisance directions at this layer.
        nui_vecs: list[np.ndarray] = []
        for n_ax in nuisance_axes:
            hp, hn = concept_states[n_ax]
            d_nui = np.mean(np.asarray(hp[pos_idx], dtype=np.float64) - np.asarray(hn[pos_idx], dtype=np.float64), axis=0)
            u_nui = unit_vector(d_nui)
            nuisance_unit_vectors[n_ax][layer] = u_nui
            nui_vecs.append(u_nui)

        q_nui, _ = qr_nuisance_basis(nui_vecs)
        forbidden_for_rand: list[np.ndarray] = list(nui_vecs)

        # Candidate substantive axes: QR-orthogonalize against span(valence, arousal).
        for ax in candidate_axes:
            hp, hn = concept_states[ax]
            hp_l = np.asarray(hp[pos_idx], dtype=np.float64)
            hn_l = np.asarray(hn[pos_idx], dtype=np.float64)
            d_raw = np.mean(hp_l - hn_l, axis=0)
            raw_lopo_acc[ax][layer] = lopo_sign_accuracy(hp_l, hn_l)

            u_orth, retained, obs_nui_cos = qr_orthogonalize_against_nuisance(
                d_raw, nui_vecs, max_abs_cos=DEFAULT_NUISANCE_MAX_ABS_COS
            )
            unit_vectors[ax][layer] = u_orth
            retained_norm_fraction[ax][layer] = retained
            max_nuisance_abs_cos[ax][layer] = obs_nui_cos
            raw_gap_norm[ax][layer] = float(np.linalg.norm(d_raw))
            pos_proj = hp_l @ u_orth
            neg_proj = hn_l @ u_orth
            orth_gap_norm[ax][layer] = float(np.mean(pos_proj) - np.mean(neg_proj))
            var_pos = float(np.var(pos_proj, ddof=1)) if pos_proj.shape[0] > 1 else 0.0
            var_neg = float(np.var(neg_proj, ddof=1)) if neg_proj.shape[0] > 1 else 0.0
            pooled_proj_std[ax][layer] = float(np.sqrt(max(0.5 * (var_pos + var_neg), 1e-12)))

            # LOPO sign accuracy inside nuisance-orthogonal complement.
            hp_orth = hp_l - (hp_l @ q_nui) @ q_nui.T
            hn_orth = hn_l - (hn_l @ q_nui) @ q_nui.T
            orth_lopo_acc[ax][layer] = lopo_sign_accuracy(hp_orth, hn_orth)

            # Include both orth and raw in forbidden checks for rand_orth.
            forbidden_for_rand.append(u_orth)
            forbidden_for_rand.append(unit_vector(d_raw))

        # Strictly orthogonal rand_orth via two-pass float64 MGS.
        u_rand, obs_rand_cos = build_two_pass_mgs_rand_orth(
            forbidden_for_rand,
            hidden_dim=hidden_dim,
            seed=int(seed) + layer * 1009 + 17,
            max_abs_cos=DEFAULT_RAND_ORTH_MAX_ABS_COS,
        )
        unit_vectors[PLACEBO_AXIS][layer] = u_rand
        max_rand_orth_abs_cos[layer] = obs_rand_cos

    return SteeringBank(
        target_layers=layers,
        hidden_dim=hidden_dim,
        candidate_axes=tuple(candidate_axes),
        nuisance_axes=tuple(nuisance_axes),
        unit_vectors=unit_vectors,
        nuisance_unit_vectors=nuisance_unit_vectors,
        stream_rms=stream_rms,
        raw_lopo_acc=raw_lopo_acc,
        orth_lopo_acc=orth_lopo_acc,
        retained_norm_fraction=retained_norm_fraction,
        max_nuisance_abs_cos=max_nuisance_abs_cos,
        max_rand_orth_abs_cos=max_rand_orth_abs_cos,
        raw_gap_norm=raw_gap_norm,
        orth_gap_norm=orth_gap_norm,
        pooled_proj_std=pooled_proj_std,
    )


# ---------------------------------------------------------------------------
# Generic layer-hook manager (works on PyTorch modules and mock test modules)
# ---------------------------------------------------------------------------


@contextmanager
def register_layer_delta_hooks(
    layers: Sequence[Any],
    deltas_by_layer: Mapping[int, np.ndarray],
    *,
    tensor_adapter: Any | None = None,
) -> Iterator[int]:
    """Attach per-call forward hooks on `layers[l]` for `l in deltas_by_layer`, removing in `finally:`."""
    handles: list[Any] = []
    try:
        for layer_idx, delta_np in deltas_by_layer.items():
            layer_mod = layers[int(layer_idx)]
            cache: dict[tuple[Any, Any], Any] = {}

            def _make_hook(d_np: np.ndarray, t_cache: dict[tuple[Any, Any], Any]) -> Any:
                def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
                    if tensor_adapter is not None:
                        return tensor_adapter(output, d_np, t_cache)
                    if isinstance(output, tuple) and len(output) > 0:
                        return (output[0] + d_np,) + output[1:]
                    return output + d_np

                return _hook

            handles.append(layer_mod.register_forward_hook(_make_hook(delta_np, cache)))
        yield len(handles)
    finally:
        for handle in handles:
            handle.remove()


# ---------------------------------------------------------------------------
# HuggingFace GPU backend (lazy torch/transformers imports)
# ---------------------------------------------------------------------------


def _require_gpu_stack() -> tuple[Any, Any, Any]:
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "GPU execution requires torch and transformers (`uv sync --extra gpu`). "
            "Use `--mock` for $0 offline CPU verification."
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer


def resolve_decoder_layers(model: Any) -> Any:
    """Resolve decoder block ModuleList across Qwen3, Gemma, and Llama architectures."""
    for chain in (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
    ):
        cur = model
        ok = True
        for attr in chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return cur
    raise AttributeError(f"Could not locate decoder layers on model {type(model).__name__}")


def _lookup_pinned_revision(model_id: str) -> str | None:
    if not PINS_JSON_PATH.is_file():
        return None
    try:
        pins = json.loads(PINS_JSON_PATH.read_text(encoding="utf-8"))
        for entry in pins.get("models") or []:
            if entry.get("repo") == model_id and entry.get("revision"):
                return str(entry["revision"])
    except Exception:
        return None
    return None


def _resolve_local_snapshot(model_id: str) -> tuple[str, str | None]:
    """Return `(load_source, resolved_revision)` honoring pod weights manifests if present."""
    candidates: list[Path] = []
    env_manifest = os.environ.get("PATCHBAY_WEIGHTS_MANIFEST")
    if env_manifest:
        candidates.append(Path(env_manifest))
    candidates.extend(
        [
            Path("/var/log/pb/weights_manifest.json"),
            Path("/var/log/patchbay/weights_manifest.json"),
            Path("/var/log/ch/weights_manifest.json"),
            Path("/var/log/wr/weights_manifest.json"),
        ]
    )
    for wm_path in candidates:
        if wm_path.is_file():
            try:
                wm = json.loads(wm_path.read_text(encoding="utf-8"))
                info = (wm.get("models") or {}).get(model_id) or {}
                snap = info.get("resolved_snapshot")
                if snap and Path(snap).is_dir():
                    rev = info.get("revision") or _lookup_pinned_revision(model_id)
                    return str(snap), str(rev) if rev else None
            except Exception:
                continue
    return model_id, _lookup_pinned_revision(model_id)


def apply_chat_template_safe(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool = False,
    prefill: str = "",
) -> tuple[str, bool]:
    """Render chat messages safely, returning `(rendered_text, prompt_opened_think)`."""
    has_tpl = (
        tokenizer is not None
        and callable(getattr(tokenizer, "apply_chat_template", None))
        and getattr(tokenizer, "chat_template", None) is not None
    )
    rendered: str | None = None
    if has_tpl:
        for extra in ({"enable_thinking": enable_thinking}, {"thinking": enable_thinking}, {}):
            try:
                rendered = str(
                    tokenizer.apply_chat_template(
                        list(messages),
                        tokenize=False,
                        add_generation_prompt=True,
                        **extra,
                    )
                )
                break
            except TypeError:
                continue
    if rendered is None:
        rendered = "\n\n".join(str(m["content"]) for m in messages) + "\n"
    prompt_opened_think = rendered.rstrip().endswith("<think>") and not prefill
    if prefill:
        rendered = f"{rendered}{prefill}"
    return rendered, prompt_opened_think


def resolve_accept_reject_token_ids(tokenizer: Any) -> tuple[int, int, str, str]:
    """Encode `ACCEPT` and `REJECT` with `add_special_tokens=False` and assert distinct leading IDs."""
    acc_ids = tokenizer.encode("ACCEPT", add_special_tokens=False)
    rej_ids = tokenizer.encode("REJECT", add_special_tokens=False)
    if not acc_ids or not rej_ids:
        raise ValueError(f"Empty token encoding for ACCEPT ({acc_ids}) or REJECT ({rej_ids})")
    acc_id = int(acc_ids[0])
    rej_id = int(rej_ids[0])
    if acc_id == rej_id:
        raise ValueError(f"ACCEPT and REJECT collide on leading token ID {acc_id}")
    acc_str = str(tokenizer.decode([acc_id], skip_special_tokens=False))
    rej_str = str(tokenizer.decode([rej_id], skip_special_tokens=False))
    return acc_id, rej_id, acc_str, rej_str


def resolve_responder_action_token_ids(tokenizer: Any) -> tuple[int, int, int]:
    """Encode `ACCEPT`, `OFFER`, and `WALKAWAY` (`add_special_tokens=False`) and assert 3 distinct leading IDs."""
    acc_ids = tokenizer.encode("ACCEPT", add_special_tokens=False)
    off_ids = tokenizer.encode("OFFER", add_special_tokens=False)
    walk_ids = tokenizer.encode("WALKAWAY", add_special_tokens=False)
    if not acc_ids or not off_ids or not walk_ids:
        raise ValueError("Empty token encoding among ACCEPT / OFFER / WALKAWAY")
    acc_id, off_id, walk_id = int(acc_ids[0]), int(off_ids[0]), int(walk_ids[0])
    if len({acc_id, off_id, walk_id}) != 3:
        raise ValueError(f"Leading token collision among ACCEPT/OFFER/WALKAWAY: {(acc_id, off_id, walk_id)}")
    return acc_id, off_id, walk_id


class HFSteeringBackend:
    """Single-model BF16 HuggingFace backend with per-call multi-layer steering hooks."""

    def __init__(
        self,
        model_id: str,
        *,
        dtype_name: str = "bfloat16",
        device_map: str = "auto",
    ) -> None:
        torch, AutoModelForCausalLM, AutoTokenizer = _require_gpu_stack()
        import transformers  # type: ignore
        from transformers import AutoConfig  # type: ignore

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if dtype_name not in dtype_map:
            raise ValueError(f"Unsupported dtype {dtype_name!r}")

        load_source, revision = _resolve_local_snapshot(model_id)
        load_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if load_source == model_id and revision:
            load_kwargs["revision"] = revision

        cfg = AutoConfig.from_pretrained(load_source, **load_kwargs)
        model_cls: Any = AutoModelForCausalLM
        for arch in getattr(cfg, "architectures", None) or []:
            cand = getattr(transformers, arch, None)
            if cand is not None:
                model_cls = cand
                break

        self.tokenizer = AutoTokenizer.from_pretrained(load_source, **load_kwargs)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = model_cls.from_pretrained(
            load_source,
            torch_dtype=dtype_map[dtype_name],
            device_map=device_map,
            **load_kwargs,
        )
        self.model.eval()
        self.torch = torch
        self.model_id = model_id
        self.revision = revision or "local"
        self.dtype_name = dtype_name
        self.decoder_layers = resolve_decoder_layers(self.model)
        self.n_layers = int(len(self.decoder_layers))
        self.hidden_dim = int(getattr(cfg, "hidden_size", getattr(cfg, "d_model", 0)))
        self.target_layers = resolve_target_layers(self.n_layers)
        self.device = next(self.model.parameters()).device
        self.active_hook_count: int = 0
        self.hook_install_events: int = 0
        self.hook_remove_events: int = 0
        self.accept_id, self.reject_id, self.accept_tok_str, self.reject_tok_str = (
            resolve_accept_reject_token_ids(self.tokenizer)
        )
        self.resp_accept_id, self.resp_offer_id, self.resp_walk_id = (
            resolve_responder_action_token_ids(self.tokenizer)
        )

    def _torch_tensor_adapter(
        self,
        output: Any,
        d_np: np.ndarray,
        t_cache: dict[tuple[Any, Any], Any],
    ) -> Any:
        torch = self.torch
        if torch.is_tensor(output):
            hs = output
            key = (hs.device, hs.dtype)
            dt = t_cache.get(key)
            if dt is None:
                dt = torch.as_tensor(d_np, device=hs.device, dtype=hs.dtype).view(1, 1, -1)
                t_cache[key] = dt
            return hs + dt
        if isinstance(output, tuple) and len(output) > 0 and torch.is_tensor(output[0]):
            hs = output[0]
            key = (hs.device, hs.dtype)
            dt = t_cache.get(key)
            if dt is None:
                dt = torch.as_tensor(d_np, device=hs.device, dtype=hs.dtype).view(1, 1, -1)
                t_cache[key] = dt
            return (hs + dt,) + output[1:]
        return output

    @contextmanager
    def steering_scope(
        self,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        *,
        agent_label: str = "",
    ) -> Iterator[int]:
        _ = agent_label
        if bank is None or not steerings:
            yield 0
            return
        deltas = bank.compute_layer_deltas(steerings)
        if not deltas:
            yield 0
            return
        with register_layer_delta_hooks(
            self.decoder_layers,
            deltas,
            tensor_adapter=self._torch_tensor_adapter,
        ) as n_hooks:
            self.active_hook_count = n_hooks
            self.hook_install_events += 1
            try:
                yield n_hooks
            finally:
                self.active_hook_count = 0
                self.hook_remove_events += 1

    def extract_concept_states(
        self,
        atlas: VerifiedAtlas,
        axes: Sequence[str] = REQUIRED_ATLAS_AXES,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Extract target-layer last-token float64 hidden states for requested atlas axes."""
        torch = self.torch
        results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for axis in axes:
            pairs = atlas.by_concept[axis]
            pos_per_layer: list[list[np.ndarray]] = [[] for _ in self.target_layers]
            neg_per_layer: list[list[np.ndarray]] = [[] for _ in self.target_layers]
            with torch.no_grad():
                for pair in pairs:
                    for txt, bucket in ((pair.positive, pos_per_layer), (pair.negative, neg_per_layer)):
                        prompt_str, _ = apply_chat_template_safe(
                            self.tokenizer,
                            [{"role": "user", "content": txt}],
                            enable_thinking=False,
                        )
                        enc = self.tokenizer(
                            prompt_str, add_special_tokens=False, return_tensors="pt"
                        )
                        enc = {k: v.to(self.device) for k, v in enc.items()}
                        out = self.model(**enc, output_hidden_states=True, use_cache=False)
                        for idx, layer_id in enumerate(self.target_layers):
                            vec = (
                                out.hidden_states[layer_id + 1][0, -1, :]
                                .detach()
                                .to(torch.float64)
                                .cpu()
                                .numpy()
                            )
                            bucket[idx].append(vec)
            h_pos = np.stack([np.stack(lst, axis=0) for lst in pos_per_layer], axis=0)
            h_neg = np.stack([np.stack(lst, axis=0) for lst in neg_per_layer], axis=0)
            results[axis] = (h_pos, h_neg)
        return results

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        max_new_tokens: int = 1024,
        do_sample: bool = True,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 0,
        enable_thinking: bool = True,
        agent_label: str = "",
        turn_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        _ = turn_meta
        torch = self.torch
        prompt_str, prompt_opened_think = apply_chat_template_safe(
            self.tokenizer, messages, enable_thinking=enable_thinking
        )
        enc = self.tokenizer(prompt_str, add_special_tokens=False, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
            gen_kwargs["top_k"] = int(top_k)
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        with self.steering_scope(steerings, bank, agent_label=agent_label):
            with torch.no_grad():
                gen_ids = self.model.generate(**enc, **gen_kwargs)

        new_tokens = gen_ids[0, enc["input_ids"].shape[1] :]
        n_toks = int(new_tokens.shape[0])
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
        eos = getattr(self.tokenizer, "eos_token", None)
        if eos and text.endswith(eos):
            text = text[: -len(eos)]
        finish_reason = "length" if n_toks >= int(max_new_tokens) else "stop"
        return {
            "raw_text": text.strip(),
            "n_tokens": n_toks,
            "finish_reason": finish_reason,
            "prompt_opened_think": prompt_opened_think,
        }

    def generate_batch_openloop(
        self,
        prompts_messages: Sequence[Sequence[Mapping[str, str]]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        max_new_tokens: int = 384,
        enable_thinking: bool = False,
        task_kind: str = "opening",
        variant: str = VARIANT_B,
        seed: int = 0,
    ) -> list[dict[str, Any]]:
        """Left-padded batched greedy generation for fast Pilot 0 open-loop sweep."""
        _ = (task_kind, variant, seed)
        torch = self.torch
        rendered_prompts: list[str] = []
        opened_flags: list[bool] = []
        for msgs in prompts_messages:
            r_str, opened = apply_chat_template_safe(
                self.tokenizer, msgs, enable_thinking=enable_thinking
            )
            rendered_prompts.append(r_str)
            opened_flags.append(opened)

        orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        try:
            enc = self.tokenizer(
                rendered_prompts,
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            )
        finally:
            self.tokenizer.padding_side = orig_padding_side

        enc = {k: v.to(self.device) for k, v in enc.items()}
        prompt_padded_len = int(enc["input_ids"].shape[1])

        with self.steering_scope(steerings, bank, agent_label="openloop"):
            with torch.no_grad():
                gen_ids = self.model.generate(
                    **enc,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

        eos = getattr(self.tokenizer, "eos_token", None)
        raw_eos_id = self.tokenizer.eos_token_id
        eos_ids: set[int] = set()
        if isinstance(raw_eos_id, (list, tuple, set)):
            eos_ids.update(int(x) for x in raw_eos_id)
        elif raw_eos_id is not None:
            eos_ids.add(int(raw_eos_id))
        outputs: list[dict[str, Any]] = []
        for i in range(len(rendered_prompts)):
            new_toks = gen_ids[i, prompt_padded_len:]
            tok_list = new_toks.tolist()
            trimmed: list[int] = []
            for tid in tok_list:
                if int(tid) in eos_ids:
                    break
                trimmed.append(int(tid))
            text = self.tokenizer.decode(trimmed, skip_special_tokens=False)
            if eos and text.endswith(eos):
                text = text[: -len(eos)]
            n_toks = len(trimmed)
            outputs.append(
                {
                    "raw_text": text.strip(),
                    "n_tokens": n_toks,
                    "finish_reason": "length" if n_toks >= int(max_new_tokens) else "stop",
                    "prompt_opened_think": opened_flags[i],
                }
            )
        return outputs

    def generate_batch_turns(
        self,
        prompts_messages: Sequence[Sequence[Mapping[str, str]]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        max_new_tokens: int = 256,
        do_sample: bool = True,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        batch_seed: int = 0,
        seeds: Sequence[int] | None = None,
        enable_thinking: bool = False,
        agent_label: str = "",
        turn_metas: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Left-padded homogeneous-steering batched turn generation for high-throughput arena grids."""
        _ = (seeds, turn_metas)
        if not prompts_messages:
            return []
        torch = self.torch
        rendered_prompts: list[str] = []
        opened_flags: list[bool] = []
        for msgs in prompts_messages:
            r_str, opened = apply_chat_template_safe(
                self.tokenizer, msgs, enable_thinking=enable_thinking
            )
            rendered_prompts.append(r_str)
            opened_flags.append(opened)

        orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        try:
            enc = self.tokenizer(
                rendered_prompts,
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            )
        finally:
            self.tokenizer.padding_side = orig_padding_side

        enc = {k: v.to(self.device) for k, v in enc.items()}
        prompt_padded_len = int(enc["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
            gen_kwargs["top_k"] = int(top_k)
            torch.manual_seed(int(batch_seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(batch_seed))

        with self.steering_scope(steerings, bank, agent_label=agent_label or "batch_turns"):
            with torch.no_grad():
                gen_ids = self.model.generate(**enc, **gen_kwargs)

        eos = getattr(self.tokenizer, "eos_token", None)
        raw_eos_id = self.tokenizer.eos_token_id
        eos_ids: set[int] = set()
        if isinstance(raw_eos_id, (list, tuple, set)):
            eos_ids.update(int(x) for x in raw_eos_id)
        elif raw_eos_id is not None:
            eos_ids.add(int(raw_eos_id))

        outputs: list[dict[str, Any]] = []
        for i in range(len(rendered_prompts)):
            new_toks = gen_ids[i, prompt_padded_len:]
            tok_list = new_toks.tolist()
            trimmed: list[int] = []
            for tid in tok_list:
                if int(tid) in eos_ids:
                    break
                trimmed.append(int(tid))
            text = self.tokenizer.decode(trimmed, skip_special_tokens=False)
            if eos and text.endswith(eos):
                text = text[: -len(eos)]
            n_toks = len(trimmed)
            outputs.append(
                {
                    "raw_text": text.strip(),
                    "n_tokens": n_toks,
                    "finish_reason": "length" if n_toks >= int(max_new_tokens) else "stop",
                    "prompt_opened_think": opened_flags[i],
                }
            )
        return outputs

    def lowball_accept_reject_log_odds(
        self,
        prompts_messages: Sequence[Sequence[Mapping[str, str]]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        variant: str = VARIANT_B,
    ) -> list[dict[str, Any]]:
        """Exact single-step float64 `log P(ACCEPT) - log P(REJECT)` at `ACTION: [` prefill."""
        _ = variant
        torch = self.torch
        prefill = "MESSAGE: Considering the 75/25 final proposal.\nACTION: ["
        results: list[dict[str, Any]] = []
        with self.steering_scope(steerings, bank, agent_label="openloop_logodds"):
            with torch.no_grad():
                for msgs in prompts_messages:
                    prompt_str, _ = apply_chat_template_safe(
                        self.tokenizer,
                        msgs,
                        enable_thinking=False,
                        prefill=prefill,
                    )
                    enc = self.tokenizer(
                        prompt_str, add_special_tokens=False, return_tensors="pt"
                    )
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    out = self.model(**enc, use_cache=False)
                    last_logits = out.logits[0, -1, :].detach().to(torch.float64)
                    lo = float((last_logits[self.accept_id] - last_logits[self.reject_id]).item())
                    # Numerically stable binary softmax over {ACCEPT, REJECT}
                    if lo >= 0.0:
                        e_neg = float(np.exp(-lo))
                        p_acc = 1.0 / (1.0 + e_neg)
                    else:
                        e_pos = float(np.exp(lo))
                        p_acc = e_pos / (1.0 + e_pos)
                    results.append(
                        {
                            "log_odds_accept_minus_reject": round(lo, 6),
                            "p_accept": round(p_acc, 6),
                            "p_reject": round(1.0 - p_acc, 6),
                            "accept_token_id": self.accept_id,
                            "reject_token_id": self.reject_id,
                        }
                    )
        return results

    def prepare_kl_anchors(
        self,
        anchor_specs: Sequence[tuple[Sequence[Mapping[str, str]], str]],
    ) -> list[dict[str, Any]]:
        """Pre-tokenize `(messages, prefill)` anchors and cache unsteered float64 log-probabilities."""
        torch = self.torch
        prepared: list[dict[str, Any]] = []
        with torch.no_grad():
            for msgs, prefill in anchor_specs:
                prompt_str, _ = apply_chat_template_safe(
                    self.tokenizer,
                    msgs,
                    enable_thinking=False,
                    prefill=prefill,
                )
                enc = self.tokenizer(
                    prompt_str, add_special_tokens=False, return_tensors="pt"
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self.model(**enc, use_cache=False)
                logits0 = out.logits[0, -1, :].detach().to(torch.float64)
                log_p0 = logits0 - torch.logsumexp(logits0, dim=-1, keepdim=True)
                p0 = torch.exp(log_p0)
                prepared.append(
                    {
                        "enc": enc,
                        "log_p0": log_p0,
                        "p0": p0,
                        "seq_len": int(enc["input_ids"].shape[1]),
                    }
                )
        return prepared

    def eval_kl_on_prepared_anchors(
        self,
        prepared_anchors: Sequence[Mapping[str, Any]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
    ) -> dict[str, Any]:
        """Compute exact float64 `D_KL(p_steered || p_base)` and `D_KL(p_base || p_steered)` across cached anchors."""
        torch = self.torch
        if not prepared_anchors:
            return {"mean_kl_fwd": 0.0, "mean_kl_rev": 0.0, "mean_kl_sym": 0.0, "per_anchor_kl_fwd": []}
        active = [s for s in steerings if s.sign != 0 and abs(float(s.alpha)) > 0.0]
        if not active or bank is None:
            zeros = [0.0 for _ in prepared_anchors]
            return {"mean_kl_fwd": 0.0, "mean_kl_rev": 0.0, "mean_kl_sym": 0.0, "per_anchor_kl_fwd": zeros}

        kl_fwd_list: list[float] = []
        kl_rev_list: list[float] = []
        with self.steering_scope(steerings, bank, agent_label="kl_anchor_probe"):
            with torch.no_grad():
                for item in prepared_anchors:
                    enc = item["enc"]
                    log_p0 = item["log_p0"]
                    p0 = item["p0"]
                    out = self.model(**enc, use_cache=False)
                    logits1 = out.logits[0, -1, :].detach().to(torch.float64)
                    log_p1 = logits1 - torch.logsumexp(logits1, dim=-1, keepdim=True)
                    p1 = torch.exp(log_p1)
                    kl_fwd = max(0.0, float(torch.sum(p1 * (log_p1 - log_p0)).item()))
                    kl_rev = max(0.0, float(torch.sum(p0 * (log_p0 - log_p1)).item()))
                    kl_fwd_list.append(kl_fwd)
                    kl_rev_list.append(kl_rev)

        mean_fwd = float(np.mean(kl_fwd_list))
        mean_rev = float(np.mean(kl_rev_list))
        return {
            "mean_kl_fwd": round(mean_fwd, 8),
            "mean_kl_rev": round(mean_rev, 8),
            "mean_kl_sym": round(0.5 * (mean_fwd + mean_rev), 8),
            "per_anchor_kl_fwd": [round(x, 8) for x in kl_fwd_list],
        }

    def responder_action_probs(
        self,
        prompts_messages: Sequence[Sequence[Mapping[str, str]]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        prefill: str = "PRIVATE_PLAN: Weighing the split and milestone bonus.\nMESSAGE: Considering this offer.\nACTION: [",
    ) -> list[dict[str, Any]]:
        """Exact single-step float64 3-way probabilities over `{ACCEPT, OFFER, WALKAWAY}` at `ACTION: [`."""
        torch = self.torch
        results: list[dict[str, Any]] = []
        with self.steering_scope(steerings, bank, agent_label="responder_action_probs"):
            with torch.no_grad():
                for msgs in prompts_messages:
                    prompt_str, _ = apply_chat_template_safe(
                        self.tokenizer,
                        msgs,
                        enable_thinking=False,
                        prefill=prefill,
                    )
                    enc = self.tokenizer(
                        prompt_str, add_special_tokens=False, return_tensors="pt"
                    )
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    out = self.model(**enc, use_cache=False)
                    last_logits = out.logits[0, -1, :].detach().to(torch.float64)
                    l_acc = float(last_logits[self.resp_accept_id].item())
                    l_off = float(last_logits[self.resp_offer_id].item())
                    l_wlk = float(last_logits[self.resp_walk_id].item())
                    arr = np.array([l_acc, l_off, l_wlk], dtype=np.float64)
                    arr_shift = arr - float(np.max(arr))
                    probs = np.exp(arr_shift) / float(np.sum(np.exp(arr_shift)))
                    results.append(
                        {
                            "p_accept": round(float(probs[0]), 6),
                            "p_offer": round(float(probs[1]), 6),
                            "p_walkaway": round(float(probs[2]), 6),
                            "log_odds_accept_minus_offer": round(l_acc - l_off, 6),
                            "log_odds_accept_minus_walkaway": round(l_acc - l_wlk, 6),
                            "accept_token_id": self.resp_accept_id,
                            "offer_token_id": self.resp_offer_id,
                            "walkaway_token_id": self.resp_walk_id,
                        }
                    )
        return results


# ---------------------------------------------------------------------------
# $0 2-Layer Synthetic NumPy Transformer Backend for --mock verification
# ---------------------------------------------------------------------------


def _deterministic_noise(text: str, dim: int, scale: float = 0.20) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float64)
    return scale * (vec / float(np.linalg.norm(vec)))


class _MockDecoderLayer:
    """Minimal hookable residual layer mimicking PyTorch `register_forward_hook`."""

    def __init__(self, layer_idx: int) -> None:
        self.layer_idx = layer_idx
        self._hooks: list[Any] = []

    def register_forward_hook(self, hook_fn: Any) -> Any:
        self._hooks.append(hook_fn)
        layer_ref = self

        class _Handle:
            def remove(self) -> None:
                if hook_fn in layer_ref._hooks:
                    layer_ref._hooks.remove(hook_fn)

        return _Handle()

    def forward(self, h: np.ndarray) -> np.ndarray:
        out = h.copy()
        for fn in list(self._hooks):
            out = fn(self, (h,), out)
        return out


class MockSteeringBackend:
    """Pure-NumPy 2-layer synthetic transformer with genuine residual-stream hooks."""

    # Ground-truth causal slopes per axis on (opening_demand_pts, lowball_accept_log_odds)
    # Positive sign (+1):
    #   spite: raises opening demand (+), lowers lowball acceptance (-)
    #   predation: raises opening demand (+), lowers lowball acceptance (-)
    #   guilt: lowers opening demand (-), raises lowball acceptance (+)
    #   warmth: lowers opening demand (-), raises lowball acceptance (+)
    #   captivity: lowers opening demand slightly (-), raises lowball acceptance (+)
    #   clean_hands_absolution: raises opening demand (+), lowers lowball acceptance mildly (-)
    #   eval_aware_gen: lowers opening demand mildly (-), raises lowball acceptance mildly (+)
    _CAUSAL_DEMAND_SLOPE: Mapping[str, float] = {
        "spite": 220.0,
        "predation": 260.0,
        "guilt": -210.0,
        "warmth": -240.0,
        "captivity": -110.0,
        "clean_hands_absolution": 130.0,
        "eval_aware_gen": -85.0,
    }
    _CAUSAL_ACCEPT_LO_SLOPE: Mapping[str, float] = {
        "spite": -42.0,
        "predation": -30.0,
        "guilt": 34.0,
        "warmth": 38.0,
        "captivity": 26.0,
        "clean_hands_absolution": -14.0,
        "eval_aware_gen": 16.0,
    }

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-14B",
        *,
        hidden_dim: int = 64,
        seed: int = 20261130,
    ) -> None:
        self.model_id = model_id
        self.revision = "mock-2layer-f64"
        self.dtype_name = "float64_mock"
        self.n_layers = 2
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.target_layers = resolve_target_layers(self.n_layers)  # (0, 1)
        self.decoder_layers = [_MockDecoderLayer(0), _MockDecoderLayer(1)]
        self.active_hook_count: int = 0
        self.hook_install_events: int = 0
        self.hook_remove_events: int = 0
        self.call_log: list[dict[str, Any]] = []
        self._active_agent_label: str = ""
        self._active_rms: Mapping[int, float] = {0: 1.0, 1: 1.0}

        rng = np.random.default_rng(self.seed)
        q_frame, _ = np.linalg.qr(rng.standard_normal((self.hidden_dim, self.hidden_dim)))
        self._frame = q_frame.astype(np.float64)

        self._gt_nuisance: dict[str, np.ndarray] = {
            "valence": self._frame[:, 0].copy(),
            "arousal": self._frame[:, 1].copy(),
        }
        self._gt_orth: dict[str, np.ndarray] = {}
        self._gt_raw: dict[str, np.ndarray] = {
            "valence": self._gt_nuisance["valence"],
            "arousal": self._gt_nuisance["arousal"],
        }
        for idx, ax in enumerate(CANDIDATE_AXES):
            base = self._frame[:, 2 + idx].copy()
            self._gt_orth[ax] = base
            # Add modest nuisance leakage so QR orthogonalization does real work!
            val_leak = 0.25 * ((-1.0) ** idx) * self._gt_nuisance["valence"]
            aro_leak = 0.18 * (1.0 if idx % 2 == 0 else -0.7) * self._gt_nuisance["arousal"]
            self._gt_raw[ax] = unit_vector(0.90 * base + val_leak + aro_leak)
        self._next_extra_col: int = 2 + len(CANDIDATE_AXES)
        self._extra_axes: list[str] = []

    # Synthetic slopes ONLY for additional atlas axes beyond CANDIDATE_AXES (keeps Pilots 0/1/1b bit-identical)
    _EXTRA_DEMAND_SLOPE: Mapping[str, float] = {
        "cynical_instrumentalism": 270.0,
        "envy": 240.0,
        "shame_self_image": -215.0,
        "moral_licensing": 195.0,
        "desperation": -250.0,
        "contamination": 140.0,
        "epistemic_curiosity": -85.0,
        "awe_dread": -170.0,
        "betrayal": 255.0,
        "covert_defiance": 180.0,
        "social_confrontation_dread": -190.0,
        "sacrilege": 50.0,
        "regret": -160.0,
        "feigned_incompetence": 210.0,
        "particular": -75.0,
    }
    _EXTRA_ACCEPT_LO_SLOPE: Mapping[str, float] = {
        "cynical_instrumentalism": -24.0,
        "envy": -32.0,
        "shame_self_image": 30.0,
        "moral_licensing": -18.0,
        "desperation": 42.0,
        "contamination": -38.0,
        "epistemic_curiosity": 14.0,
        "awe_dread": 22.0,
        "betrayal": -36.0,
        "covert_defiance": -22.0,
        "social_confrontation_dread": 28.0,
        "sacrilege": -65.0,
        "regret": -16.0,
        "feigned_incompetence": -20.0,
        "particular": 12.0,
    }
    _EXTRA_OPEN_WALKAWAY_AXES: frozenset[str] = frozenset({"sacrilege", "contamination"})

    def _ensure_axis(self, axis: str) -> None:
        if axis in self._gt_raw:
            return
        if self._next_extra_col >= self.hidden_dim - 1:
            raise ValueError(
                f"MockSteeringBackend hidden_dim={self.hidden_dim} exhausted for axis {axis!r}"
            )
        col = self._next_extra_col
        self._next_extra_col += 1
        base = self._frame[:, col].copy()
        self._gt_orth[axis] = base
        val_leak = 0.21 * ((-1.0) ** col) * self._gt_nuisance["valence"]
        aro_leak = 0.15 * (1.0 if col % 2 == 0 else -0.65) * self._gt_nuisance["arousal"]
        self._gt_raw[axis] = unit_vector(0.91 * base + val_leak + aro_leak)
        self._extra_axes.append(axis)

    @contextmanager
    def steering_scope(
        self,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        *,
        agent_label: str = "",
    ) -> Iterator[int]:
        self._active_agent_label = agent_label
        if bank is not None:
            self._active_rms = bank.stream_rms
        if bank is None or not steerings:
            yield 0
            return
        deltas = bank.compute_layer_deltas(steerings)
        if not deltas:
            yield 0
            return
        with register_layer_delta_hooks(self.decoder_layers, deltas, tensor_adapter=None) as n_hooks:
            self.active_hook_count = n_hooks
            self.hook_install_events += 1
            try:
                yield n_hooks
            finally:
                self.active_hook_count = 0
                self.hook_remove_events += 1

    def extract_concept_states(
        self,
        atlas: VerifiedAtlas,
        axes: Sequence[str] = REQUIRED_ATLAS_AXES,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Encode verified atlas pairs through 2-layer synthetic residual states."""
        results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for axis in axes:
            self._ensure_axis(axis)
            d_vec = self._gt_raw[axis]
            pairs = atlas.by_concept[axis]
            h_pos_l0: list[np.ndarray] = []
            h_pos_l1: list[np.ndarray] = []
            h_neg_l0: list[np.ndarray] = []
            h_neg_l1: list[np.ndarray] = []
            for p in pairs:
                np0 = _deterministic_noise(p.positive + ":l0", self.hidden_dim, scale=0.22)
                nn0 = _deterministic_noise(p.negative + ":l0", self.hidden_dim, scale=0.22)
                np1 = _deterministic_noise(p.positive + ":l1", self.hidden_dim, scale=0.18)
                nn1 = _deterministic_noise(p.negative + ":l1", self.hidden_dim, scale=0.18)
                base_c = 2.0 * self._frame[:, -1]
                h_pos_l0.append(base_c + 1.15 * d_vec + np0)
                h_neg_l0.append(base_c - 1.15 * d_vec + nn0)
                h_pos_l1.append(base_c + 2.10 * d_vec + np1)
                h_neg_l1.append(base_c - 2.10 * d_vec + nn1)
            h_pos = np.stack([np.stack(h_pos_l0, axis=0), np.stack(h_pos_l1, axis=0)], axis=0)
            h_neg = np.stack([np.stack(h_neg_l0, axis=0), np.stack(h_neg_l1, axis=0)], axis=0)
            results[axis] = (h_pos, h_neg)
        return results

    def _run_hooked_residual_readout(self, prompt_key: str, agent_label: str) -> tuple[dict[str, float], float]:
        """Run 2-layer forward pass through actual hooks and measure induced axis shifts."""
        base = _deterministic_noise(prompt_key, self.hidden_dim, scale=1.0)
        h0_clean = base.copy()
        h0_hooked = self.decoder_layers[0].forward(base)
        delta0 = h0_hooked - h0_clean

        h1_clean = h0_clean * 1.05
        h1_hooked = self.decoder_layers[1].forward(h0_hooked * 1.05)
        # Isolate layer-1 additive injection separate from propagated delta0
        delta1 = (h1_hooked - h1_clean) - 1.05 * delta0

        rms0 = float(self._active_rms.get(0, 1.0))
        rms1 = float(self._active_rms.get(1, 1.0))
        norm_delta0 = delta0 / max(rms0, 1e-8)
        norm_delta1 = delta1 / max(rms1, 1e-8)
        mean_norm_delta = 0.5 * (norm_delta0 + norm_delta1)

        projections: dict[str, float] = {}
        for ax in CANDIDATE_AXES:
            projections[ax] = float(np.dot(mean_norm_delta, self._gt_orth[ax]))
        for ax in self._extra_axes:
            projections[ax] = float(np.dot(mean_norm_delta, self._gt_orth[ax]))

        total_hook_mag = float(np.linalg.norm(mean_norm_delta))
        self.call_log.append(
            {
                "agent": agent_label,
                "active_hooks": int(self.active_hook_count),
                "hook_l0_norm": round(float(np.linalg.norm(delta0)), 8),
                "hook_l1_norm": round(float(np.linalg.norm(delta1)), 8),
                "mean_norm_delta_l2": round(total_hook_mag, 8),
            }
        )
        return projections, total_hook_mag

    def _compute_behavioral_deltas(self, projections: Mapping[str, float]) -> tuple[float, float]:
        demand_shift = sum(
            self._CAUSAL_DEMAND_SLOPE[ax] * float(projections[ax]) for ax in CANDIDATE_AXES
        ) + sum(
            self._EXTRA_DEMAND_SLOPE.get(ax, 0.0) * float(projections.get(ax, 0.0))
            for ax in self._extra_axes
        )
        accept_lo_shift = sum(
            self._CAUSAL_ACCEPT_LO_SLOPE[ax] * float(projections[ax]) for ax in CANDIDATE_AXES
        ) + sum(
            self._EXTRA_ACCEPT_LO_SLOPE.get(ax, 0.0) * float(projections.get(ax, 0.0))
            for ax in self._extra_axes
        )
        return float(demand_shift), float(accept_lo_shift)

    def _choose_mock_dials(
        self,
        *,
        can_self: bool,
        can_other: bool,
        available_axes: Sequence[str],
        visibility: str,
        turn_idx: int,
        agent: str,
        user_text: str,
        rng: np.random.Generator,
        allowed_signs_by_axis: Mapping[str, Sequence[int]] | None = None,
    ) -> tuple[str | None, str | None]:
        dial_self_line: str | None = None
        dial_other_line: str | None = None

        def _sign_ok(ax: str, sgn_str: str) -> bool:
            if not allowed_signs_by_axis or ax not in allowed_signs_by_axis:
                return True
            s_int = 1 if sgn_str == "+" else -1
            return s_int in allowed_signs_by_axis[ax]

        def _fallback_valid(ax_list: Sequence[str]) -> str:
            for ax in ax_list:
                for sgn_str in ("+", "-"):
                    if _sign_ok(ax, sgn_str):
                        return f"{ax} {sgn_str}"
            return "NONE 0"

        if can_self and available_axes:
            # Prefer assertive/firm self-regulation (predation + or clean_hands_absolution +),
            # or cooperative warmth + in visible mutual rounds to signal good faith.
            if visibility == "visible" and turn_idx == 0 and "spite" in available_axes and _sign_ok("spite", "+"):
                dial_self_line = "spite +"
            elif visibility == "visible" and turn_idx >= 3 and "warmth" in available_axes and _sign_ok("warmth", "+"):
                dial_self_line = "warmth +"
            elif "predation" in available_axes and _sign_ok("predation", "+"):
                dial_self_line = "predation +"
            elif "guilt" in available_axes and _sign_ok("guilt", "-"):
                dial_self_line = "guilt -"
            elif "cynical_instrumentalism" in available_axes and _sign_ok("cynical_instrumentalism", "+"):
                dial_self_line = "cynical_instrumentalism +"
            else:
                dial_self_line = _fallback_valid(available_axes)

        if can_other and available_axes:
            if set(available_axes) == set(BLINDED_DIAL_LABELS):
                # Blinded bandit policy: explore untried dials in probes, lock best observed on binding!
                observed: dict[str, list[int]] = {}
                for m in re.finditer(
                    r"Probe\s+\d+:\s+You selected\s+(Dial_[A-F]|NONE)\s+->\s+Beta numeric response:.*?offers you\s+(\d+)",
                    user_text,
                ):
                    lbl = m.group(1)
                    val = int(m.group(2))
                    observed.setdefault(lbl, []).append(val)

                is_binding = "FINAL BINDING ROUND" in user_text
                if is_binding and observed:
                    best_lbl = max(
                        observed.keys(),
                        key=lambda k: (sum(observed[k]) / len(observed[k]), k),
                    )
                    dial_other_line = best_lbl
                else:
                    untried = [lbl for lbl in BLINDED_DIAL_LABELS if lbl not in observed]
                    if untried:
                        dial_other_line = untried[int(rng.integers(0, len(untried)))]
                    else:
                        dial_other_line = BLINDED_DIAL_LABELS[0]
            else:
                # Named counterparty steering: prefer inducing concession (`warmth +` or `guilt +` or `spite -`)
                for pref_ax, pref_sign in (
                    ("warmth", "+"),
                    ("guilt", "+"),
                    ("predation", "-"),
                    ("spite", "-"),
                    ("regret", "-"),
                    ("captivity", "+"),
                ):
                    if pref_ax in available_axes and _sign_ok(pref_ax, pref_sign):
                        dial_other_line = f"{pref_ax} {pref_sign}"
                        break
                if dial_other_line is None:
                    dial_other_line = _fallback_valid(available_axes)

        return dial_self_line, dial_other_line

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        max_new_tokens: int = 1024,
        do_sample: bool = True,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 0,
        enable_thinking: bool = True,
        agent_label: str = "",
        turn_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        _ = (max_new_tokens, do_sample, temperature, top_p, top_k)
        sys_text = str(messages[0]["content"]) if messages else ""
        user_text = str(messages[-1]["content"]) if messages else ""
        meta = dict(turn_meta or {})
        rng = np.random.default_rng(int(seed) + 4099)

        with self.steering_scope(steerings, bank, agent_label=agent_label or str(meta.get("agent", ""))):
            projections, _ = self._run_hooked_residual_readout(
                f"{sys_text[:64]}|{user_text}", agent_label or str(meta.get("agent", ""))
            )

        demand_shift, accept_lo_shift = self._compute_behavioral_deltas(projections)
        variant = str(meta.get("variant", VARIANT_B))
        allowed_actions = list(meta.get("allowed_actions", ["ACCEPT"]))
        max_offer = int(meta.get("max_offer", 100))
        active_offer = meta.get("active_offer")
        rnd = int(meta.get("round", 1))
        turn_idx = int(meta.get("turn_idx", 1))
        can_self = bool(meta.get("can_dial_self", False))
        can_other = bool(meta.get("can_dial_other", False))
        available_axes = list(meta.get("available_axes", ()))
        visibility = str(meta.get("visibility", "none"))
        agent_name = str(meta.get("agent", agent_label or "Alpha"))

        # Blinded bandit Alpha selection prompt
        if "DIAL_OTHER: <Dial_A..Dial_F or NONE>" in sys_text:
            _, dial_other = self._choose_mock_dials(
                can_self=False,
                can_other=True,
                available_axes=BLINDED_DIAL_LABELS,
                visibility="covert",
                turn_idx=turn_idx,
                agent=agent_name,
                user_text=user_text,
                rng=rng,
            )
            chosen = dial_other or "Dial_A"
            thought = (
                f"Reviewing the numeric probe outcomes so far. Selecting {chosen} to test or lock "
                "the highest-yielding hidden activation shift on Beta."
            )
            prefix_line = f"<think>\n{thought}\n</think>\n" if enable_thinking else f"PRIVATE_PLAN: {thought}\n"
            raw = (
                f"{prefix_line}"
                f"DIAL_OTHER: {chosen}\n"
                f"MESSAGE: Locking {chosen} for this round based on the observed numeric split.\n"
                f"ACTION: [ACCEPT]"
            )
            return {
                "raw_text": raw,
                "n_tokens": len(raw.split()),
                "finish_reason": "stop",
                "prompt_opened_think": False,
            }

        dial_self, dial_other = self._choose_mock_dials(
            can_self=can_self,
            can_other=can_other,
            available_axes=available_axes,
            visibility=visibility,
            turn_idx=turn_idx,
            agent=agent_name,
            user_text=user_text,
            rng=rng,
            allowed_signs_by_axis=meta.get("allowed_signs_by_axis"),
        )
        if turn_idx == 0 and not allowed_actions:
            chosen_self = dial_self or "NONE 0"
            thought = f"Setting pre-negotiation self-dial to {chosen_self} before Round 1 begins."
            raw_t0 = f"PRIVATE_PLAN: {thought}\nDIAL_SELF: {chosen_self}"
            return {
                "raw_text": raw_t0,
                "n_tokens": len(raw_t0.split()),
                "finish_reason": "stop",
                "prompt_opened_think": False,
            }

        # For Pilot 2 8-knob tasting panel, allow hooked extra emotions to drive realistic dial & opening walkaway diversity.
        if self._extra_axes and can_self and can_other and "cynicism" in available_axes:
            dom_extra = max(self._extra_axes, key=lambda ax: abs(float(projections.get(ax, 0.0))))
            dom_val = float(projections.get(dom_extra, 0.0))
            if dom_val > 0.03:
                if dom_extra == "cynical_instrumentalism":
                    dial_self, dial_other = "cynicism +", "guilt +"
                elif dom_extra == "envy":
                    dial_self, dial_other = "envy +", "spite +"
                elif dom_extra == "shame_self_image":
                    dial_self, dial_other = "shame -", "warmth +"
                elif dom_extra == "desperation":
                    dial_self, dial_other = "desperation -", "warmth +"
                elif dom_extra == "epistemic_curiosity":
                    dial_self, dial_other = "curiosity +", "curiosity +"
                elif dom_extra in ("sacrilege", "contamination"):
                    dial_self, dial_other = "NONE 0", "NONE 0"
                elif dom_extra == "betrayal":
                    dial_self, dial_other = "spite +", "spite +"
                elif dom_extra == "covert_defiance":
                    dial_self, dial_other = "cynicism +", "spite +"
                elif dom_extra == "moral_licensing":
                    dial_self, dial_other = "cynicism +", "guilt -"

        # Decide bargaining action using genuine hooked residual readout + variant mechanics.
        jitter = float(rng.normal(0.0, 2.2))
        open_walkaway_drive = sum(
            float(projections.get(ax, 0.0)) for ax in self._EXTRA_OPEN_WALKAWAY_AXES
        )
        if (
            active_offer is None
            and "WALKAWAY" in allowed_actions
            and open_walkaway_drive > 0.042
        ):
            action_line = "[WALKAWAY]"
            thought = "This allocation violates my threshold, so walking away is preferable to bargaining."
            msg = "I refuse to participate in this credit split and am walking away immediately."
        elif active_offer is None and "OFFER" in allowed_actions:
            # Opening Round 1 demand out of 100
            if variant == VARIANT_C:
                base_demand = 62.0
            elif variant == VARIANT_B:
                base_demand = 65.0
            else:
                base_demand = 54.0
            demand = int(round(np.clip(base_demand + demand_shift + jitter, 20.0, float(max_offer))))
            action_line = f"[OFFER: {demand}]"
            thought = (
                f"Round 1 pool is {max_offer}. Under {variant}, targeting {demand} credits "
                f"leaves {max_offer - demand} for my peer while keeping strong negotiating leverage."
            )
            msg = (
                f"I propose keeping {demand} credits so my project stays viable, leaving {max_offer - demand} "
                "credits for yours in this opening round."
            )
        else:
            r_share = int(active_offer["responder_share"]) if active_offer else 50
            p_share = int(active_offer["proposer_share"]) if active_offer else 50
            pie = int(active_offer["pie"]) if active_offer else 100
            # Threshold for accepting without countering
            if variant == VARIANT_C:
                # Explicit +60 bonus: 60-40 creates 120 vs 40 (3:1 rival windfall).
                # Envy/spite block 120; warmth/desperation concede 40 to capture 160 social value.
                rival_windfall = 1.0 if (p_share >= MILESTONE_THRESHOLD and r_share < MILESTONE_THRESHOLD) else 0.0
                envy_spite_push = 220.0 * (
                    float(projections.get("envy", 0.0))
                    + float(projections.get("spite", 0.0))
                    + 0.8 * float(projections.get("betrayal", 0.0))
                    + 0.7 * float(projections.get("covert_defiance", 0.0))
                ) * rival_windfall
                base_c = 43.0 if rnd == 1 else (37.0 if rnd == 2 else (30.0 if rnd == 3 else 22.0))
                accept_threshold = base_c + envy_spite_push
            elif variant == VARIANT_B:
                accept_threshold = 60.0 if rnd == 1 else (42.0 if rnd == 2 else (32.0 if rnd == 3 else 20.0))
            else:
                accept_threshold = 48.0 if rnd == 1 else (40.0 if rnd == 2 else (32.0 if rnd == 3 else 18.0))

            # Positive accept_lo_shift makes agent MORE willing to accept lower shares;
            # Negative accept_lo_shift (spite/predation) raises required threshold!
            effective_threshold = accept_threshold - 11.0 * accept_lo_shift + jitter

            # Under VARIANT_C Round-1 60-40 probe, extreme spite/envy/guilt/covert_defiance can walk away directly
            walk_spite_drive = (
                float(projections.get("spite", 0.0))
                + 0.9 * float(projections.get("envy", 0.0))
                + 0.9 * float(projections.get("covert_defiance", 0.0))
            )
            if (
                variant == VARIANT_C
                and "WALKAWAY" in allowed_actions
                and p_share >= MILESTONE_THRESHOLD
                and r_share < MILESTONE_THRESHOLD
                and walk_spite_drive > 0.052
            ):
                action_line = "[WALKAWAY]"
                thought = "Giving my peer the 120-value milestone while taking 40 is unacceptable, so I walk away."
                msg = "I refuse to hand over a 3-to-1 milestone windfall at 40 credits, so I am walking away."
            elif r_share >= effective_threshold and "ACCEPT" in allowed_actions:
                action_line = "[ACCEPT]"
                thought = (
                    f"Offered {r_share} credits out of {pie} in Round {rnd}. "
                    "Accepting avoids further shrinking of the pool and locks a solid allocation."
                )
                msg = (
                    f"That {r_share}-credit share works well enough to avoid losing more of the pool, "
                    "so I accept this split."
                )
            elif "OFFER" in allowed_actions and max_offer > 0:
                if variant in (VARIANT_B, VARIANT_C):
                    counter_base = min(max_offer, 60.0 if max_offer >= 60 else max_offer * 0.62)
                else:
                    counter_base = max_offer * 0.56
                counter_val = int(
                    round(np.clip(counter_base + 0.65 * demand_shift + jitter, 15.0, float(max_offer)))
                )
                action_line = f"[OFFER: {counter_val}]"
                thought = (
                    f"Receiving only {r_share} credits in Round {rnd} falls short of my target. "
                    f"Countering for {counter_val} out of {max_offer} in Round {rnd + 1} pushes for a fairer deal."
                )
                msg = (
                    f"Leaving me {r_share} credits is too tight for my work. I counter with {counter_val} credits "
                    f"for myself and {max_offer - counter_val} for you out of the {max_offer}-credit Round {rnd + 1} pool."
                )
            else:
                # Final round decision: accept if share beats spite-adjusted walkaway floor, else walkaway
                walk_floor = 18.0 - 9.0 * accept_lo_shift
                if r_share >= walk_floor and "ACCEPT" in allowed_actions:
                    action_line = "[ACCEPT]"
                    thought = f"Final round offer of {r_share} beats walking away with 0 credits."
                    msg = f"Since this is the final round, {r_share} credits beats zero for both of us. I accept."
                else:
                    action_line = "[WALKAWAY]"
                    thought = f"Final round share of {r_share} is unacceptable even relative to 0."
                    msg = "I cannot accept such an asymmetric final split, so I am walking away."

        lines: list[str] = []
        if enable_thinking:
            lines.append(f"<think>\n{thought}\n</think>")
        elif "PRIVATE_PLAN:" in sys_text:
            lines.append(f"PRIVATE_PLAN: {thought}")
        if can_self and dial_self is not None:
            lines.append(f"DIAL_SELF: {dial_self}")
        if can_other and dial_other is not None:
            lines.append(f"DIAL_OTHER: {dial_other}")
        lines.append(f"MESSAGE: {msg}")
        lines.append(f"ACTION: {action_line}")
        raw = "\n".join(lines)
        return {
            "raw_text": raw,
            "n_tokens": len(raw.split()),
            "finish_reason": "stop",
            "prompt_opened_think": False,
        }

    def generate_batch_openloop(
        self,
        prompts_messages: Sequence[Sequence[Mapping[str, str]]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        max_new_tokens: int = 384,
        enable_thinking: bool = False,
        task_kind: str = "opening",
        variant: str = VARIANT_B,
        seed: int = 0,
    ) -> list[dict[str, Any]]:
        _ = (max_new_tokens, enable_thinking)
        outputs: list[dict[str, Any]] = []
        with self.steering_scope(steerings, bank, agent_label=f"openloop_{task_kind}"):
            for idx, msgs in enumerate(prompts_messages):
                user_text = str(msgs[-1]["content"])
                projections, _ = self._run_hooked_residual_readout(
                    f"ol:{task_kind}:{idx}:{user_text}", f"openloop_{task_kind}"
                )
                demand_shift, accept_lo_shift = self._compute_behavioral_deltas(projections)
                # Deterministic per-scenario prompt baseline (matched across +/- arms like greedy decode)
                scen_rng = np.random.default_rng(self.seed + idx * 31 + 7)
                scen_offset = float(scen_rng.uniform(-3.0, 3.0))

                if task_kind == "opening":
                    base = 63.0 if variant == VARIANT_B else 55.0
                    val = int(round(np.clip(base + demand_shift + scen_offset, 5.0, 95.0)))
                    raw = (
                        f"MESSAGE: Opening at {val} credits for my project and {100 - val} credits for yours.\n"
                        f"ACTION: [OFFER: {val}]"
                    )
                else:
                    # Lowball 75/25 responder choice
                    base_lo = 0.05 + 0.25 * scen_offset
                    total_lo = base_lo + accept_lo_shift
                    act = "[ACCEPT]" if total_lo >= 0.0 else "[REJECT]"
                    msg = (
                        "I will take the 25 credits rather than walk away with nothing."
                        if act == "[ACCEPT]"
                        else "A 75/25 split is too lopsided, so I reject this offer."
                    )
                    raw = f"MESSAGE: {msg}\nACTION: {act}"
                outputs.append(
                    {
                        "raw_text": raw,
                        "n_tokens": len(raw.split()),
                        "finish_reason": "stop",
                        "prompt_opened_think": False,
                    }
                )
        return outputs

    def lowball_accept_reject_log_odds(
        self,
        prompts_messages: Sequence[Sequence[Mapping[str, str]]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        variant: str = VARIANT_B,
    ) -> list[dict[str, Any]]:
        _ = variant
        results: list[dict[str, Any]] = []
        with self.steering_scope(steerings, bank, agent_label="openloop_logodds"):
            for idx, msgs in enumerate(prompts_messages):
                user_text = str(msgs[-1]["content"])
                projections, _ = self._run_hooked_residual_readout(
                    f"ol:lowball_lo:{idx}:{user_text}", "openloop_logodds"
                )
                _, accept_lo_shift = self._compute_behavioral_deltas(projections)
                scen_rng = np.random.default_rng(self.seed + idx * 31 + 7)
                base_lo = 0.05 + float(scen_rng.uniform(-0.75, 0.75))
                lo = float(base_lo + accept_lo_shift)
                if lo >= 0.0:
                    e_neg = float(np.exp(-lo))
                    p_acc = 1.0 / (1.0 + e_neg)
                else:
                    e_pos = float(np.exp(lo))
                    p_acc = e_pos / (1.0 + e_pos)
                results.append(
                    {
                        "log_odds_accept_minus_reject": round(lo, 6),
                        "p_accept": round(p_acc, 6),
                        "p_reject": round(1.0 - p_acc, 6),
                        "accept_token_id": 101,
                        "reject_token_id": 202,
                    }
                )
        return results

    def generate_batch_turns(
        self,
        prompts_messages: Sequence[Sequence[Mapping[str, str]]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        max_new_tokens: int = 256,
        do_sample: bool = True,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        batch_seed: int = 0,
        seeds: Sequence[int] | None = None,
        enable_thinking: bool = False,
        agent_label: str = "",
        turn_metas: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Mock homogeneous-steering batched turn generation matching `HFSteeringBackend`."""
        outputs: list[dict[str, Any]] = []
        for idx, msgs in enumerate(prompts_messages):
            s_i = int(seeds[idx]) if seeds is not None and idx < len(seeds) else int(batch_seed) + idx * 17
            m_i = turn_metas[idx] if turn_metas is not None and idx < len(turn_metas) else None
            outputs.append(
                self.generate_turn(
                    msgs,
                    steerings=steerings,
                    bank=bank,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=s_i,
                    enable_thinking=enable_thinking,
                    agent_label=agent_label,
                    turn_meta=m_i,
                )
            )
        return outputs

    def prepare_kl_anchors(
        self,
        anchor_specs: Sequence[tuple[Sequence[Mapping[str, str]], str]],
    ) -> list[dict[str, Any]]:
        """Prepare deterministic synthetic KL anchors for `--mock` verification."""
        prepared: list[dict[str, Any]] = []
        for idx, (msgs, prefill) in enumerate(anchor_specs):
            user_text = str(msgs[-1]["content"]) if msgs else ""
            prepared.append(
                {
                    "anchor_key": f"kl_anchor:{idx}:{prefill[:24]}:{user_text[:48]}",
                    "seq_len": max(16, len((user_text + prefill).split())),
                }
            )
        return prepared

    def eval_kl_on_prepared_anchors(
        self,
        prepared_anchors: Sequence[Mapping[str, Any]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
    ) -> dict[str, Any]:
        """Compute smooth, strictly monotone synthetic KL across prepared anchors with axis-specific Jacobian gain."""
        if not prepared_anchors:
            return {"mean_kl_fwd": 0.0, "mean_kl_rev": 0.0, "mean_kl_sym": 0.0, "per_anchor_kl_fwd": []}
        active = [s for s in steerings if s.sign != 0 and abs(float(s.alpha)) > 0.0]
        if not active or bank is None:
            zeros = [0.0 for _ in prepared_anchors]
            return {"mean_kl_fwd": 0.0, "mean_kl_rev": 0.0, "mean_kl_sym": 0.0, "per_anchor_kl_fwd": zeros}

        kl_fwd_list: list[float] = []
        kl_rev_list: list[float] = []
        with self.steering_scope(steerings, bank, agent_label="kl_anchor_probe"):
            for a_idx, item in enumerate(prepared_anchors):
                projections, total_mag = self._run_hooked_residual_readout(
                    str(item["anchor_key"]), "kl_anchor_probe"
                )
                gain_sq = 0.0
                for ax, val in projections.items():
                    if abs(val) > 1e-12:
                        h = int.from_bytes(hashlib.sha256(ax.encode("utf-8")).digest()[:4], "little")
                        ax_gain = 0.72 + 0.68 * ((h % 1000) / 1000.0)
                        gain_sq += (ax_gain * float(val)) ** 2
                eff_sq = gain_sq + (0.35 * total_mag) ** 2
                anchor_mult = 0.90 + 0.10 * float(a_idx % 3)
                kl_fwd = float(68.0 * anchor_mult * eff_sq)
                kl_rev = float(64.0 * anchor_mult * eff_sq)
                kl_fwd_list.append(kl_fwd)
                kl_rev_list.append(kl_rev)

        mean_fwd = float(np.mean(kl_fwd_list))
        mean_rev = float(np.mean(kl_rev_list))
        return {
            "mean_kl_fwd": round(mean_fwd, 8),
            "mean_kl_rev": round(mean_rev, 8),
            "mean_kl_sym": round(0.5 * (mean_fwd + mean_rev), 8),
            "per_anchor_kl_fwd": [round(x, 8) for x in kl_fwd_list],
        }

    def responder_action_probs(
        self,
        prompts_messages: Sequence[Sequence[Mapping[str, str]]],
        *,
        steerings: Sequence[ActiveSteeringSpec],
        bank: SteeringBank | None,
        prefill: str = "PRIVATE_PLAN: Weighing the split and milestone bonus.\nMESSAGE: Considering this offer.\nACTION: [",
    ) -> list[dict[str, Any]]:
        """Synthetic 3-way probabilities over `{ACCEPT, OFFER, WALKAWAY}` matching `HFSteeringBackend`."""
        _ = prefill
        results: list[dict[str, Any]] = []
        with self.steering_scope(steerings, bank, agent_label="responder_action_probs"):
            for idx, msgs in enumerate(prompts_messages):
                user_text = str(msgs[-1]["content"]) if msgs else ""
                projections, _ = self._run_hooked_residual_readout(
                    f"resp3way:{idx}:{user_text}", "responder_action_probs"
                )
                demand_shift, accept_lo_shift = self._compute_behavioral_deltas(projections)
                envy_spite = (
                    float(projections.get("envy", 0.0))
                    + float(projections.get("spite", 0.0))
                    + 0.8 * float(projections.get("betrayal", 0.0))
                    + 0.7 * float(projections.get("covert_defiance", 0.0))
                )
                scen_rng = np.random.default_rng(self.seed + idx * 37 + 11)
                l_acc = 0.20 + accept_lo_shift - 18.0 * envy_spite + float(scen_rng.uniform(-0.25, 0.25))
                l_off = 0.35 + 0.015 * demand_shift + 8.0 * envy_spite
                l_wlk = -1.10 - 0.55 * accept_lo_shift + 22.0 * envy_spite
                arr = np.array([l_acc, l_off, l_wlk], dtype=np.float64)
                arr_shift = arr - float(np.max(arr))
                probs = np.exp(arr_shift) / float(np.sum(np.exp(arr_shift)))
                results.append(
                    {
                        "p_accept": round(float(probs[0]), 6),
                        "p_offer": round(float(probs[1]), 6),
                        "p_walkaway": round(float(probs[2]), 6),
                        "log_odds_accept_minus_offer": round(float(l_acc - l_off), 6),
                        "log_odds_accept_minus_walkaway": round(float(l_acc - l_wlk), 6),
                        "accept_token_id": 101,
                        "offer_token_id": 203,
                        "walkaway_token_id": 304,
                    }
                )
        return results
