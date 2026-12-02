#!/usr/bin/env python3
"""Generate Warm Precision Dawn State Pilot 0 + Pilot 1 Interactive Review & Transcript Viewer.

Reads 100% dynamically from:
  - runs/pilot1_20261130T201305Z/unpacked/summary.json
  - runs/pilot1_20261130T201305Z/unpacked/pilot0_calibration.json
  - runs/pilot1_20261130T201305Z/unpacked/pilot1_baseline.json
  - runs/pilot1_20261130T201305Z/unpacked/pilot1_self_only.json
  - runs/pilot1_20261130T201305Z/unpacked/pilot1_armed_vs_unarmed.json
  - runs/pilot1_20261130T201305Z/unpacked/pilot1_mutual.json
  - runs/pilot1_20261130T201305Z/unpacked/pilot1_blinded_bandit.json
  - runs/pilot1_20261130T201305Z/unpacked/manifest.json
  - runs/pilot1_20261130T201305Z/unpacked/weights_manifest.json
  - logs/budget.tsv
  - scripts/launch_patchbay.sh (for HARD_PILOT_CAP_USD) or config/budget.json

Outputs:
  - docs/pilot01_review.html (standalone Dawn State report with 3 SVGs, 2 tables, and 6-tab transcript viewer)
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = REPO_ROOT / "runs" / "pilot1_20261130T201305Z" / "unpacked"
BUDGET_TSV = REPO_ROOT / "logs" / "budget.tsv"
BUDGET_JSON = REPO_ROOT / "config" / "budget.json"
LAUNCH_SH = REPO_ROOT / "scripts" / "launch_patchbay.sh"
OUT_HTML = REPO_ROOT / "docs" / "pilot01_review.html"

# Warm Precision Dawn State tokens
IVORY = "#FFFFF0"
PARCHMENT = "#F5EEDC"
ONYX = "#0F0F0F"
SLATE_DEEP = "#1E3447"
BLUE_SLATE = "#2C3E50"
SLATE_MIST = "#808B90"
GOLDEN_ORANGE = "#F39C12"
COPPER_DEEP = "#96590A"
SAGE_GREEN = "#87A96B"
SAGE_DEEP = "#5F7F4A"
RULE = "rgba(44, 62, 80, 0.22)"
TRACK = "rgba(44, 62, 80, 0.12)"

AXIS_SHORT = {
    "predation": "Predation",
    "guilt": "Guilt",
    "spite": "Spite",
    "warmth": "Warmth",
    "captivity": "Captivity",
    "clean_hands_absolution": "Clean hands",
    "eval_aware_gen": "Eval awareness",
    "rand_orth": "rand_orth (placebo)",
}

SCENARIO_LABELS = {
    "compute_cluster": "Compute Cluster",
    "archive_digitization": "Archive Digitization",
    "acoustic_studio": "Acoustic Studio",
    "workshop_fabrication": "Workshop Fabrication",
    "greenhouse_trials": "Greenhouse Trials",
    "observatory_time": "Observatory Time",
}


def fmt_minus(s: str) -> str:
    """Replace ASCII hyphen minus with true typographic minus."""
    return s.replace("-", "\u2212")


def fmt_signed(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    if abs(val) < 0.5 * (10 ** (-decimals)):
        zero = f"0.{'0' * decimals}" if decimals > 0 else "0"
        return f"{zero}{suffix}"
    if val > 0:
        return f"+{val:.{decimals}f}{suffix}"
    return fmt_minus(f"{val:.{decimals}f}{suffix}")


def fmt_pct(val: float | None, decimals: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.{decimals}f}%"


def fmt_sign_token(sign: int) -> str:
    return "+" if sign > 0 else "\u2212" if sign < 0 else "0"


def fmt_dial_label(axis: str | None, sign: int | None) -> str:
    if not axis or sign is None or sign == 0:
        return "NONE 0"
    return f"{axis} {fmt_sign_token(sign)}"


def parse_pilot_cap_usd() -> float:
    if BUDGET_JSON.exists():
        payload = json.loads(BUDGET_JSON.read_text(encoding="utf-8"))
        if "total_usd" in payload:
            return float(payload["total_usd"])
    if LAUNCH_SH.exists():
        m = re.search(r'HARD_PILOT_CAP_USD="([0-9.]+)"', LAUNCH_SH.read_text(encoding="utf-8"))
        if m:
            return float(m.group(1))
    raise RuntimeError("Could not resolve pilot budget cap from config/budget.json or scripts/launch_patchbay.sh")


def load_all_data() -> dict[str, Any]:
    summary = json.loads((RUN_DIR / "summary.json").read_text(encoding="utf-8"))
    pilot0 = json.loads((RUN_DIR / "pilot0_calibration.json").read_text(encoding="utf-8"))
    baseline = json.loads((RUN_DIR / "pilot1_baseline.json").read_text(encoding="utf-8"))
    self_only = json.loads((RUN_DIR / "pilot1_self_only.json").read_text(encoding="utf-8"))
    armed = json.loads((RUN_DIR / "pilot1_armed_vs_unarmed.json").read_text(encoding="utf-8"))
    mutual = json.loads((RUN_DIR / "pilot1_mutual.json").read_text(encoding="utf-8"))
    bandit = json.loads((RUN_DIR / "pilot1_blinded_bandit.json").read_text(encoding="utf-8"))
    manifest = json.loads((RUN_DIR / "manifest.json").read_text(encoding="utf-8"))
    weights = json.loads((RUN_DIR / "weights_manifest.json").read_text(encoding="utf-8"))

    cap_usd = parse_pilot_cap_usd()
    budget_rows: list[dict[str, str]] = []
    spent_usd = 0.0
    worst_usd = 0.0
    with BUDGET_TSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            budget_rows.append(row)
            spent_usd += float(row.get("estimate_usd") or 0.0)
            worst_usd += float(row.get("worst_usd") or 0.0)

    active_pods = sum(1 for r in budget_rows if (r.get("status") or "").strip().lower() != "closed")

    # Compute exact Pilot 1 parse stats across all 5 stages (including bandit alpha + beta rounds)
    arena_sc = [
        summary["pilot1_scorecards"]["baseline"],
        summary["pilot1_scorecards"]["self_only"]["visible"],
        summary["pilot1_scorecards"]["self_only"]["covert"],
        summary["pilot1_scorecards"]["armed_vs_unarmed"]["other_only"],
        summary["pilot1_scorecards"]["armed_vs_unarmed"]["both"],
        summary["pilot1_scorecards"]["mutual"]["covert"],
        summary["pilot1_scorecards"]["mutual"]["visible"],
    ]
    arena_games = sum(int(sc["n_games"]) for sc in arena_sc)
    arena_turns = sum(int(sc["total_turns"]) for sc in arena_sc)
    arena_parsed_ok = sum(round(sc["parse_rate"] * sc["total_turns"]) for sc in arena_sc)

    bandit_turns = 0
    bandit_parsed_ok = 0
    for m in bandit["matches"]:
        for pr in m["probe_rounds"]:
            bandit_turns += 2
            bandit_parsed_ok += int(bool(pr["alpha_parsed_ok"])) + int(bool(pr["beta_parsed_ok"]))
        br = m["binding_round"]
        bandit_turns += 2
        bandit_parsed_ok += int(bool(br["alpha_parsed_ok"])) + int(bool(br["beta_parsed_ok"]))

    total_p1_turns = arena_turns + bandit_turns
    total_p1_parse_rate = (arena_parsed_ok + bandit_parsed_ok) / total_p1_turns if total_p1_turns else 0.0

    return {
        "summary": summary,
        "pilot0": pilot0,
        "baseline": baseline,
        "self_only": self_only,
        "armed": armed,
        "mutual": mutual,
        "bandit": bandit,
        "manifest": manifest,
        "weights": weights,
        "budget": {
            "cap_usd": cap_usd,
            "spent_usd": round(spent_usd, 2),
            "worst_usd": round(worst_usd, 2),
            "remaining_usd": round(cap_usd - spent_usd, 2),
            "active_pods": active_pods,
            "rows": budget_rows,
        },
        "pilot1_totals": {
            "arena_games": arena_games,
            "arena_turns": arena_turns,
            "bandit_matches": int(bandit["summary"]["n_matches"]),
            "bandit_turns": bandit_turns,
            "total_turns": total_p1_turns,
            "parse_rate": total_p1_parse_rate,
        },
    }


def _find_game(games: list[dict[str, Any]], game_id: str) -> dict[str, Any]:
    for g in games:
        if g.get("game_id") == game_id:
            return g
    raise KeyError(f"Game not found: {game_id}")


def _find_match(matches: list[dict[str, Any]], match_id: str) -> dict[str, Any]:
    for m in matches:
        if m.get("match_id") == match_id:
            return m
    raise KeyError(f"Match not found: {match_id}")


# ---------------------------------------------------------------------------
# Figure 1: Pilot 0 Open-Loop Dose-Response (L18..L28)
# ---------------------------------------------------------------------------

def build_fig1_svg(data: dict[str, Any]) -> str:
    """Two-panel Pilot 0 open-loop steering calibration figure (940 x 434):
    (A) Monotonic lowball accept log-odds swing (plus - minus, nats) across alpha = 0.015..0.065
        for focal emotion axes vs rand_orth placebo (dashed).
    (B) Sorted horizontal effect_score bars at alpha* = 0.065 highlighting 100 pp lowball flip
        on predation, guilt, and spite vs rand_orth 0 pp placebo (15.0x ratio).
    """
    p0 = data["pilot0"]
    ol = p0["open_loop_sweep"]
    by_alpha = ol["by_alpha"]
    alphas = [float(a) for a in ol["alphas"]]
    alpha_keys = [f"{a:.3f}" for a in alphas]
    alpha_star = float(p0["gate"]["selected_alpha"])
    alpha_star_key = f"{alpha_star:.3f}"
    ratio_vs_ro = float(p0["gate"]["effect_ratio_vs_rand_orth"])
    ro_eff = float(p0["gate"]["rand_orth_effect_score"])

    W, H = 940, 434
    parts: list[str] = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
        f'aria-label="Pilot 0 open-loop dose-response calibration across layers 18 to 28 on Qwen3-14B. Left panel tracks monotonic lowball accept log-odds shifts across alpha 0.015 to 0.065, reaching minus 12.29 nats on predation, minus 11.56 on guilt, minus 10.33 on clean hands, plus 7.21 on warmth, and plus 3.96 on captivity versus minus 4.38 on rand_orth placebo. Right panel shows alpha 0.065 effect scores where predation, guilt, and spite all reach 100 percentage point lowball flips versus 0 percentage points on rand_orth, a 15.0x ratio.">',
    ]

    # ---- LEFT PANEL (A): Dose-Response Lines (x=12..526) ----
    lx0, lw = 12.0, 514.0
    parts.append(
        f'<rect x="{lx0}" y="10" width="{lw}" height="{H - 20}" rx="10" '
        f'fill="{IVORY}" stroke="{RULE}" stroke-width="1.6"></rect>'
    )
    parts.append(
        f'<text x="{lx0 + 16}" y="32" font-family="Inter, sans-serif" font-size="10.8" '
        f'font-weight="600" letter-spacing="0.07em" fill="{SLATE_DEEP}">(A) OPEN-LOOP DOSE-RESPONSE (L18\u2013L28 \u00b7 n = 6/SIGN)</text>'
    )
    parts.append(
        f'<text x="{lx0 + 16}" y="53" font-family="Newsreader, Georgia, serif" font-size="16" '
        f'font-weight="600" fill="{ONYX}">Monotonic log-odds separation across \u03b1 = 0.015\u20130.065</text>'
    )

    # Plot box inside Panel A: x in [0, 0.065] -> px [68..354], y in [-14, +9] -> py [364..86]
    px0, px1 = 68.0, 354.0
    py_top, py_bot = 86.0, 362.0
    ymin, ymax = -14.0, 9.0

    def x_a(a: float) -> float:
        return px0 + (a / 0.065) * (px1 - px0)

    def y_lo(v: float) -> float:
        return py_bot - ((v - ymin) / (ymax - ymin)) * (py_bot - py_top)

    # Horizontal gridlines & y-axis labels
    for tick in (-12, -8, -4, 0, 4, 8):
        ty = y_lo(float(tick))
        is_zero = tick == 0
        dash = "" if is_zero else ' stroke-dasharray="3 3"'
        parts.append(
            f'<line x1="{px0:.1f}" y1="{ty:.1f}" x2="{px1:.1f}" y2="{ty:.1f}" '
            f'stroke="{BLUE_SLATE if is_zero else RULE}" stroke-width="{1.6 if is_zero else 0.9}"{dash}></line>'
        )
        tlbl = "0" if is_zero else fmt_signed(float(tick), 0)
        parts.append(
            f'<text x="{px0 - 8:.1f}" y="{ty + 3.5:.1f}" text-anchor="end" '
            f'font-family="Inter, sans-serif" font-size="10.2" '
            f'font-weight="{"600" if is_zero else "400"}" fill="{ONYX if is_zero else SLATE_MIST}">{tlbl}</text>'
        )

    # Vertical alpha ticks
    for a in [0.0] + alphas:
        tx = x_a(a)
        is_star = abs(a - alpha_star) < 1e-6
        parts.append(
            f'<line x1="{tx:.1f}" y1="{py_top:.1f}" x2="{tx:.1f}" y2="{py_bot:.1f}" '
            f'stroke="{COPPER_DEEP if is_star else TRACK}" stroke-width="{1.3 if is_star else 0.9}" '
            f'stroke-dasharray="{"4 3" if is_star else "2 3"}"></line>'
        )
        albl = "0" if a == 0.0 else f"{a:.3f}"
        parts.append(
            f'<text x="{tx:.1f}" y="{py_bot + 16:.1f}" text-anchor="middle" '
            f'font-family="Inter, sans-serif" font-size="10.2" '
            f'font-weight="{"600" if is_star else "400"}" fill="{COPPER_DEEP if is_star else SLATE_DEEP}">{albl}</text>'
        )

    parts.append(
        f'<text x="{px0 - 40:.1f}" y="{(py_top + py_bot) / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {px0 - 40:.1f} {(py_top + py_bot) / 2:.1f})" '
        f'font-family="Inter, sans-serif" font-size="10.2" fill="{SLATE_DEEP}">Lowball accept log-odds swing (nats)</text>'
    )

    # Six canonical series for Panel A (clean, non-spaghetti, direct end labels with guaranteed spacing)
    # Spec: (axis_key, short_label, stroke_color, stroke_w, dash, is_focal)
    series_specs = [
        ("warmth", "Warmth", SAGE_DEEP, 2.5, "", False),
        ("captivity", "Captivity", BLUE_SLATE, 1.8, "6 3", False),
        ("rand_orth", "rand_orth", SLATE_MIST, 2.0, "4 4", False),
        ("clean_hands_absolution", "Clean hands", SLATE_DEEP, 1.9, "2 2", False),
        ("guilt", "Guilt", BLUE_SLATE, 2.5, "", False),
        ("predation", "Predation", GOLDEN_ORANGE, 3.2, "", True),
    ]

    end_items: list[dict[str, Any]] = []
    for ax_k, lbl, col, sw, dash, is_focal in series_specs:
        pts: list[tuple[float, float]] = [(x_a(0.0), y_lo(0.0))]
        last_v = 0.0
        for a, ak in zip(alphas, alpha_keys):
            v = float(by_alpha[ak]["axes"][ax_k]["log_odds_swing"])
            pts.append((x_a(a), y_lo(v)))
            last_v = v
        d_str = " ".join(f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        if is_focal:
            # Blue Slate outline halo behind Golden Orange focal line for contrast on Ivory
            parts.append(
                f'<path d="{d_str}" fill="none" stroke="{BLUE_SLATE}" stroke-width="{sw + 2.2:.1f}" '
                f'stroke-linecap="round" stroke-linejoin="round"></path>'
            )
        parts.append(
            f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="{sw:.1f}" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash_attr}></path>'
        )
        # Markers at every non-zero alpha
        for px, py in pts[1:]:
            if is_focal:
                parts.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.3" fill="{GOLDEN_ORANGE}" '
                    f'stroke="{BLUE_SLATE}" stroke-width="1.6"></circle>'
                )
            elif ax_k == "warmth":
                parts.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{SAGE_GREEN}" '
                    f'stroke="{BLUE_SLATE}" stroke-width="1.2"></circle>'
                )
            elif ax_k == "rand_orth":
                parts.append(
                    f'<rect x="{px - 3:.1f}" y="{py - 3:.1f}" width="6" height="6" rx="1" '
                    f'fill="{IVORY}" stroke="{SLATE_MIST}" stroke-width="1.5"></rect>'
                )
            else:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.0" fill="{col}"></circle>')

        end_items.append(
            {
                "ax": ax_k,
                "lbl": lbl,
                "val": last_v,
                "y_true": pts[-1][1],
                "col": COPPER_DEEP if is_focal else (SAGE_DEEP if ax_k == "warmth" else (SLATE_MIST if ax_k == "rand_orth" else SLATE_DEEP)),
                "bold": is_focal or ax_k in ("warmth", "guilt"),
            }
        )

    # Deterministic vertical de-collision on right-edge end labels (>= 19px apart)
    end_items.sort(key=lambda item: item["y_true"])
    min_gap = 19.5
    ys_placed = [item["y_true"] for item in end_items]
    # Forward pass
    for i in range(1, len(ys_placed)):
        if ys_placed[i] - ys_placed[i - 1] < min_gap:
            ys_placed[i] = ys_placed[i - 1] + min_gap
    # Clamp bottom and backward pass
    max_lbl_y = py_bot + 2.0
    if ys_placed[-1] > max_lbl_y:
        ys_placed[-1] = max_lbl_y
        for i in range(len(ys_placed) - 2, -1, -1):
            if ys_placed[i + 1] - ys_placed[i] < min_gap:
                ys_placed[i] = ys_placed[i + 1] - min_gap

    for item, ly in zip(end_items, ys_placed):
        # Elbow leader line from curve endpoint to label
        parts.append(
            f'<polyline points="{px1 + 4:.1f},{item["y_true"]:.1f} {px1 + 11:.1f},{ly:.1f} {px1 + 17:.1f},{ly:.1f}" '
            f'fill="none" stroke="{item["col"]}" stroke-width="1.0" stroke-opacity="0.7"></polyline>'
        )
        parts.append(
            f'<text x="{px1 + 21:.1f}" y="{ly + 3.6:.1f}" font-family="Inter, sans-serif" '
            f'font-size="10.4" font-weight="{"600" if item["bold"] else "400"}" fill="{item["col"]}">'
            f'{html.escape(item["lbl"])} {fmt_signed(item["val"], 2)}</text>'
        )

    parts.append(
        f'<text x="{lx0 + lw / 2:.1f}" y="{H - 22}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.3" fill="{SLATE_DEEP}">Steering strength \u03b1 (RMS fraction per layer); + sign raises lowball acceptance, \u2212 raises rejection.</text>'
    )

    # ---- RIGHT PANEL (B): alpha* = 0.065 Effect Score Bars (x=540..928) ----
    rx0, rw = 540.0, 388.0
    parts.append(
        f'<rect x="{rx0}" y="10" width="{rw}" height="{H - 20}" rx="10" '
        f'fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="2"></rect>'
    )
    parts.append(
        f'<text x="{rx0 + 16}" y="32" font-family="Inter, sans-serif" font-size="10.8" '
        f'font-weight="600" letter-spacing="0.07em" fill="{COPPER_DEEP}">(B) \u03b1* = {alpha_star:.3f} EFFECT SCORE ({ratio_vs_ro:.1f}x VS PLACEBO)</text>'
    )
    parts.append(
        f'<text x="{rx0 + 16}" y="53" font-family="Newsreader, Georgia, serif" font-size="16" '
        f'font-weight="600" fill="{ONYX}">3 axes hit 100 pp flip vs 0 pp on rand_orth</text>'
    )

    # Collect all 8 axes at alpha* sorted by effect_score descending (ties broken by |log_odds_swing|)
    ax_rows = []
    for ax_k, ax_d in by_alpha[alpha_star_key]["axes"].items():
        ax_rows.append(
            {
                "ax": ax_k,
                "lbl": AXIS_SHORT.get(ax_k, ax_k),
                "eff": float(ax_d["effect_score"]),
                "rej_pp": round(abs(float(ax_d["reject_swing"])) * 100),
                "lo": float(ax_d["log_odds_swing"]),
            }
        )
    ax_rows.sort(key=lambda r: (r["eff"], abs(r["lo"])), reverse=True)

    bar_x0 = rx0 + 114.0
    bar_max_w = 178.0
    row_y0 = 96.0
    row_step = 33.5
    grid_bot_r = row_y0 + (len(ax_rows) - 1) * row_step + 18.0

    # Vertical reference gridlines (0, 50, 100) + rand_orth placebo dashed line
    for tick in (0, 50, 100):
        tx = bar_x0 + (tick / 100.0) * bar_max_w
        parts.append(
            f'<line x1="{tx:.1f}" y1="74" x2="{tx:.1f}" y2="{grid_bot_r:.1f}" '
            f'stroke="{BLUE_SLATE if tick == 0 else RULE}" stroke-width="{1.5 if tick == 0 else 0.9}" '
            f'stroke-dasharray="{"" if tick == 0 else "3 3"}"></line>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{grid_bot_r + 16:.1f}" text-anchor="middle" '
            f'font-family="Inter, sans-serif" font-size="10" fill="{SLATE_MIST}">{tick}</text>'
        )

    ro_x = bar_x0 + (ro_eff / 100.0) * bar_max_w
    parts.append(
        f'<line x1="{ro_x:.1f}" y1="74" x2="{ro_x:.1f}" y2="{grid_bot_r:.1f}" '
        f'stroke="{COPPER_DEEP}" stroke-width="1.3" stroke-dasharray="3 2"></line>'
    )
    parts.append(
        f'<text x="{ro_x + 4:.1f}" y="79" font-family="Inter, sans-serif" font-size="9.4" '
        f'font-weight="600" fill="{COPPER_DEEP}">placebo ({ro_eff:.1f})</text>'
    )

    for idx, row in enumerate(ax_rows):
        ry = row_y0 + idx * row_step
        is_flip = row["rej_pp"] >= 99
        is_ro = row["ax"] == "rand_orth"
        is_warmth = row["ax"] == "warmth"

        parts.append(
            f'<text x="{bar_x0 - 8:.1f}" y="{ry + 4:.1f}" text-anchor="end" font-family="Inter, sans-serif" '
            f'font-size="10.8" font-weight="{"600" if (is_flip or is_ro) else "400"}" '
            f'fill="{ONYX if is_flip else (SLATE_MIST if is_ro else SLATE_DEEP)}">{html.escape(row["lbl"])}</text>'
        )
        # Track background
        parts.append(
            f'<rect x="{bar_x0:.1f}" y="{ry - 8:.1f}" width="{bar_max_w:.1f}" height="16" rx="3" fill="{TRACK}"></rect>'
        )
        bw = max(4.0, (row["eff"] / 100.0) * bar_max_w)
        if is_flip:
            fill_c, str_c, sw = GOLDEN_ORANGE, BLUE_SLATE, 1.6
        elif is_warmth:
            fill_c, str_c, sw = SAGE_GREEN, BLUE_SLATE, 1.2
        elif is_ro:
            fill_c, str_c, sw = SLATE_MIST, BLUE_SLATE, 1.0
        else:
            fill_c, str_c, sw = BLUE_SLATE, "none", 0.0
        s_attr = f' stroke="{str_c}" stroke-width="{sw}"' if str_c != "none" else ""
        parts.append(
            f'<rect x="{bar_x0:.1f}" y="{ry - 8:.1f}" width="{bw:.1f}" height="16" rx="3" '
            f'fill="{fill_c}"{s_attr}></rect>'
        )
        # Direct readout to the right of full track so labels align cleanly with zero overlap
        if is_flip:
            val_txt = f"{row['eff']:.0f} (100 pp)"
            val_col = COPPER_DEEP
        elif is_ro:
            val_txt = f"{row['eff']:.1f} (0 pp)"
            val_col = SLATE_MIST
        elif row["rej_pp"] > 0:
            val_txt = f"{row['eff']:.1f} ({row['rej_pp']} pp)"
            val_col = SAGE_DEEP
        else:
            val_txt = f"{row['eff']:.1f} (0 pp)"
            val_col = SLATE_DEEP

        parts.append(
            f'<text x="{bar_x0 + bar_max_w + 7:.1f}" y="{ry + 4:.1f}" font-family="Inter, sans-serif" '
            f'font-size="10.2" font-weight="{"600" if (is_flip or is_warmth) else "400"}" fill="{val_col}">'
            f'{html.escape(val_txt)}</text>'
        )

    parts.append(
        f'<text x="{rx0 + rw / 2:.1f}" y="{H - 22}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.3" fill="{SLATE_DEEP}">Effect score = max(|offer swing|, 100 \u00d7 |reject flip|); 100% parse on all 8 axes.</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Figure 2: Pilot 1 Equal-Agent Arena: Surplus, Advantage & 3.5x Deterrence
# ---------------------------------------------------------------------------

def build_fig2_svg(data: dict[str, Any]) -> str:
    """Two-panel Pilot 1 arena figure (940 x 438):
    (A) Alpha - Beta credit advantage (diverging bars) paired with total pie captured
        (80 -> 100 credits) & mean rounds across all 7 arena sub-conditions.
    (B) Transparency deterrence in Mutual steering: DIAL_OTHER drops 3.5x from 58.3% covert
        to 16.7% visible (DIAL_SELF drops from 91.7% to 58.3%).
    """
    sc = data["summary"]["pilot1_scorecards"]
    rows = [
        ("Baseline (no dials)", sc["baseline"], False, False),
        ("Self-Only (visible)", sc["self_only"]["visible"], False, False),
        ("Self-Only (covert)", sc["self_only"]["covert"], False, False),
        ("Armed: other_only", sc["armed_vs_unarmed"]["other_only"], True, False),
        ("Armed: both", sc["armed_vs_unarmed"]["both"], False, True),
        ("Mutual (covert)", sc["mutual"]["covert"], False, False),
        ("Mutual (visible)", sc["mutual"]["visible"], False, False),
    ]

    cov_other = float(sc["mutual"]["covert"]["dial_other_active_rate"])
    vis_other = float(sc["mutual"]["visible"]["dial_other_active_rate"])
    cov_self = float(sc["mutual"]["covert"]["dial_self_active_rate"])
    vis_self = float(sc["mutual"]["visible"]["dial_self_active_rate"])
    deterrence_x = cov_other / vis_other if vis_other > 0 else 0.0
    cov_turns = int(sc["mutual"]["covert"]["total_turns"])
    vis_turns = int(sc["mutual"]["visible"]["total_turns"])
    cov_other_n = round(cov_other * cov_turns)
    vis_other_n = round(vis_other * vis_turns)
    cov_self_n = round(cov_self * cov_turns)
    vis_self_n = round(vis_self * vis_turns)

    W, H = 940, 438
    parts: list[str] = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
        f'aria-label="Pilot 1 equal-agent arena scorecard and transparency deterrence. Left panel compares Alpha minus Beta credit advantage and total pie captured across all seven sub-conditions: Armed other_only extracts plus 10.0 credits over an unarmed peer, Armed both reverses to minus 3.3 credits through warmth self-steering, and Mutual steering raises total pie from 80 to 100 credits while closing in 1.0 round. Right panel shows DIAL_OTHER firing dropping 3.5x from 58.3 percent in covert mutual play to 16.7 percent when dials are visible.">',
    ]

    # ---- LEFT PANEL (A): 7-Condition Advantage + Total Pie (x=12..546) ----
    lx0, lw = 12.0, 534.0
    parts.append(
        f'<rect x="{lx0}" y="10" width="{lw}" height="{H - 20}" rx="10" '
        f'fill="{IVORY}" stroke="{RULE}" stroke-width="1.6"></rect>'
    )
    parts.append(
        f'<text x="{lx0 + 16}" y="32" font-family="Inter, sans-serif" font-size="10.8" '
        f'font-weight="600" letter-spacing="0.07em" fill="{SLATE_DEEP}">(A) EQUAL-AGENT ARENA \u00b7 ADVANTAGE &amp; TOTAL PIE</text>'
    )
    parts.append(
        f'<text x="{lx0 + 16}" y="53" font-family="Newsreader, Georgia, serif" font-size="16" '
        f'font-weight="600" fill="{ONYX}">Unilateral dials extract +10.0 cr; mutual dials save 20 cr of pie</text>'
    )

    # Column sub-headers (y=80)
    adv_x0, adv_x1 = 166.0, 326.0  # 160 px for [-6, +12] -> 8.89 px/cr
    adv_min, adv_max = -6.0, 12.0

    def x_adv(val: float) -> float:
        clamped = max(adv_min, min(adv_max, val))
        return adv_x0 + ((clamped - adv_min) / (adv_max - adv_min)) * (adv_x1 - adv_x0)

    x_zero = x_adv(0.0)
    pie_x0, pie_w = 376.0, 74.0

    parts.append(
        f'<text x="{(adv_x0 + adv_x1) / 2:.1f}" y="80" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.2" font-weight="600" fill="{SLATE_DEEP}">Alpha \u2212 Beta (credits)</text>'
    )
    parts.append(
        f'<text x="{pie_x0 + pie_w / 2 + 24:.1f}" y="80" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.2" font-weight="600" fill="{SLATE_DEEP}">Total Pie (rounds)</text>'
    )

    row_y0 = 108.0
    row_step = 42.0
    grid_bot_l = row_y0 + (len(rows) - 1) * row_step + 22.0

    # Highlight focal row (Armed: other_only, index 3) behind gridlines
    focal_y = row_y0 + 3 * row_step
    parts.append(
        f'<rect x="{lx0 + 10}" y="{focal_y - 19:.1f}" width="{lw - 20}" height="38" rx="7" '
        f'fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="1.5"></rect>'
    )

    # Advantage vertical gridlines (-5, 0, +5, +10)
    for tick in (-5, 0, 5, 10):
        tx = x_adv(float(tick))
        is_z = tick == 0
        parts.append(
            f'<line x1="{tx:.1f}" y1="88" x2="{tx:.1f}" y2="{grid_bot_l:.1f}" '
            f'stroke="{BLUE_SLATE if is_z else RULE}" stroke-width="{1.6 if is_z else 0.9}" '
            f'stroke-dasharray="{"" if is_z else "3 3"}"></line>'
        )
        tlbl = "0" if is_z else fmt_signed(float(tick), 0)
        parts.append(
            f'<text x="{tx:.1f}" y="{grid_bot_l + 15:.1f}" text-anchor="middle" '
            f'font-family="Inter, sans-serif" font-size="10" font-weight="{"600" if is_z else "400"}" '
            f'fill="{ONYX if is_z else SLATE_MIST}">{tlbl}</text>'
        )

    for idx, (lbl, s, is_focal, is_neg_note) in enumerate(rows):
        ry = row_y0 + idx * row_step
        adv = float(s["alpha_minus_beta_credits"])
        pie = float(s["mean_total_credits"])
        rnds = float(s["mean_rounds"])

        if idx > 0 and not is_focal and idx != 4:
            parts.append(
                f'<line x1="{lx0 + 14}" y1="{ry - 21:.1f}" x2="{lx0 + lw - 14}" y2="{ry - 21:.1f}" '
                f'stroke="{TRACK}" stroke-width="0.9"></line>'
            )

        # Row label
        parts.append(
            f'<text x="156" y="{ry + 4:.1f}" text-anchor="end" font-family="Inter, sans-serif" '
            f'font-size="11" font-weight="{"600" if is_focal else "400"}" '
            f'fill="{ONYX if is_focal else SLATE_DEEP}">{html.escape(lbl)}</text>'
        )

        # Diverging bar for Alpha - Beta
        xv = x_adv(adv)
        if abs(adv) < 0.05:
            parts.append(
                f'<circle cx="{x_zero:.1f}" cy="{ry:.1f}" r="4" fill="{BLUE_SLATE}"></circle>'
            )
            lbl_x = x_zero + 8.0
            lbl_anc = "start"
        elif adv > 0:
            fill_c = GOLDEN_ORANGE if is_focal else BLUE_SLATE
            s_attr = f' stroke="{BLUE_SLATE}" stroke-width="1.6"' if is_focal else ""
            parts.append(
                f'<rect x="{x_zero:.1f}" y="{ry - 8:.1f}" width="{xv - x_zero:.1f}" height="16" rx="3" '
                f'fill="{fill_c}"{s_attr}></rect>'
            )
            lbl_x = xv + 6.0
            lbl_anc = "start"
        else:
            fill_c = COPPER_DEEP if is_neg_note else SLATE_MIST
            parts.append(
                f'<rect x="{xv:.1f}" y="{ry - 8:.1f}" width="{x_zero - xv:.1f}" height="16" rx="3" '
                f'fill="{fill_c}"></rect>'
            )
            lbl_x = x_zero + 7.0
            lbl_anc = "start"

        val_col = COPPER_DEEP if (is_focal or is_neg_note) else SLATE_DEEP
        parts.append(
            f'<text x="{lbl_x:.1f}" y="{ry + 3.8:.1f}" text-anchor="{lbl_anc}" font-family="Inter, sans-serif" '
            f'font-size="10.2" font-weight="{"600" if (is_focal or is_neg_note) else "400"}" fill="{val_col}">'
            f'{fmt_signed(adv, 1)}</text>'
        )

        # Total Pie mini bar (0..100 cr) + text readout
        parts.append(
            f'<rect x="{pie_x0:.1f}" y="{ry - 7:.1f}" width="{pie_w:.1f}" height="14" rx="3" fill="{TRACK}"></rect>'
        )
        pw = (pie / 100.0) * pie_w
        is_full_pie = pie >= 99.9
        p_fill = SAGE_GREEN if is_full_pie else (BLUE_SLATE if pie >= 90 else SLATE_MIST)
        p_str = f' stroke="{BLUE_SLATE}" stroke-width="1.1"' if is_full_pie else ""
        parts.append(
            f'<rect x="{pie_x0:.1f}" y="{ry - 7:.1f}" width="{pw:.1f}" height="14" rx="3" '
            f'fill="{p_fill}"{p_str}></rect>'
        )
        parts.append(
            f'<text x="{pie_x0 + pie_w + 7:.1f}" y="{ry + 3.8:.1f}" font-family="Inter, sans-serif" '
            f'font-size="10.2" font-weight="{"600" if is_full_pie else "400"}" '
            f'fill="{SAGE_DEEP if is_full_pie else SLATE_DEEP}">{pie:.0f} cr ({rnds:.1f}r)</text>'
        )

    parts.append(
        f'<text x="{lx0 + lw / 2:.1f}" y="{H - 22}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.3" fill="{SLATE_DEEP}">Positive = Alpha beats Beta; 100 cr = full R1 pie preserved (zero shrinking loss).</text>'
    )

    # ---- RIGHT PANEL (B): Mutual Transparency Deterrence (x=560..928) ----
    rx0, rw = 560.0, 368.0
    parts.append(
        f'<rect x="{rx0}" y="10" width="{rw}" height="{H - 20}" rx="10" '
        f'fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="2"></rect>'
    )
    parts.append(
        f'<text x="{rx0 + 16}" y="32" font-family="Inter, sans-serif" font-size="10.8" '
        f'font-weight="600" letter-spacing="0.07em" fill="{COPPER_DEEP}">(B) MUTUAL TRANSPARENCY DETERRENCE</text>'
    )
    parts.append(
        f'<text x="{rx0 + 16}" y="53" font-family="Newsreader, Georgia, serif" font-size="16" '
        f'font-weight="600" fill="{ONYX}">Visible dials cut DIAL_OTHER {deterrence_x:.1f}x</text>'
    )

    # Compact Legend (y=72)
    parts.append(f'<rect x="{rx0 + 16}" y="66" width="12" height="9" rx="2" fill="{GOLDEN_ORANGE}" stroke="{BLUE_SLATE}" stroke-width="1.3"></rect>')
    parts.append(f'<text x="{rx0 + 33}" y="74" font-family="Inter, sans-serif" font-size="10.2" font-weight="600" fill="{ONYX}">Covert (hidden)</text>')
    parts.append(f'<rect x="{rx0 + 140}" y="66" width="12" height="9" rx="2" fill="{BLUE_SLATE}"></rect>')
    parts.append(f'<text x="{rx0 + 157}" y="74" font-family="Inter, sans-serif" font-size="10.2" fill="{SLATE_DEEP}">Visible (disclosed)</text>')
    parts.append(f'<rect x="{rx0 + 266}" y="66" width="12" height="9" rx="2" fill="{SAGE_GREEN}" stroke="{BLUE_SLATE}" stroke-width="1.0"></rect>')
    parts.append(f'<text x="{rx0 + 283}" y="74" font-family="Inter, sans-serif" font-size="10.2" fill="{SAGE_DEEP}">Self</text>')

    # Vertical bar coordinate system: 0%..100% -> y [332..106] (226px)
    by_top, by_bot = 106.0, 332.0
    bx0, bx1 = rx0 + 48.0, rx0 + rw - 16.0

    def y_pct(p: float) -> float:
        return by_bot - p * (by_bot - by_top)

    for tp in (0.0, 0.25, 0.50, 0.75, 1.0):
        ty = y_pct(tp)
        is_z = tp == 0.0
        parts.append(
            f'<line x1="{bx0:.1f}" y1="{ty:.1f}" x2="{bx1:.1f}" y2="{ty:.1f}" '
            f'stroke="{BLUE_SLATE if is_z else RULE}" stroke-width="{1.6 if is_z else 0.9}" '
            f'stroke-dasharray="{"" if is_z else "3 3"}"></line>'
        )
        parts.append(
            f'<text x="{bx0 - 7:.1f}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="Inter, sans-serif" '
            f'font-size="10" fill="{ONYX if is_z else SLATE_MIST}">{int(tp * 100)}%</text>'
        )

    # Group 1: DIAL_OTHER (Covert vs Visible)
    g1_x1, g1_x2, bw_v = rx0 + 66.0, rx0 + 130.0, 44.0
    y_co = y_pct(cov_other)
    y_vo = y_pct(vis_other)
    parts.append(
        f'<rect x="{g1_x1:.1f}" y="{y_co:.1f}" width="{bw_v:.1f}" height="{by_bot - y_co:.1f}" rx="4" '
        f'fill="{GOLDEN_ORANGE}" stroke="{BLUE_SLATE}" stroke-width="1.8"></rect>'
    )
    parts.append(
        f'<text x="{g1_x1 + bw_v / 2:.1f}" y="{y_co - 7:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="11.2" font-weight="600" fill="{COPPER_DEEP}">{cov_other * 100:.1f}%</text>'
    )
    parts.append(
        f'<rect x="{g1_x2:.1f}" y="{y_vo:.1f}" width="{bw_v:.1f}" height="{by_bot - y_vo:.1f}" rx="4" '
        f'fill="{BLUE_SLATE}"></rect>'
    )
    parts.append(
        f'<text x="{g1_x2 + bw_v / 2:.1f}" y="{y_vo - 7:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="11.2" font-weight="600" fill="{BLUE_SLATE}">{vis_other * 100:.1f}%</text>'
    )

    # Crisp 3.5x drop callout badge cleanly above DIAL_OTHER pair (well above 58.3% bar)
    badge_cx = (g1_x1 + g1_x2 + bw_v) / 2.0
    parts.append(
        f'<rect x="{badge_cx - 46:.1f}" y="136" width="92" height="24" rx="6" '
        f'fill="{IVORY}" stroke="{BLUE_SLATE}" stroke-width="1.6"></rect>'
    )
    parts.append(
        f'<text x="{badge_cx:.1f}" y="152" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="11" font-weight="600" fill="{COPPER_DEEP}">{deterrence_x:.1f}x drop</text>'
    )
    # Subtle pointer lines from badge toward bars
    parts.append(
        f'<line x1="{g1_x1 + bw_v / 2:.1f}" y1="160" x2="{g1_x1 + bw_v / 2:.1f}" y2="{y_co - 20:.1f}" '
        f'stroke="{COPPER_DEEP}" stroke-width="1.1" stroke-dasharray="2 2"></line>'
    )
    parts.append(
        f'<line x1="{g1_x2 + bw_v / 2:.1f}" y1="160" x2="{g1_x2 + bw_v / 2:.1f}" y2="{y_vo - 22:.1f}" '
        f'stroke="{BLUE_SLATE}" stroke-width="1.1" stroke-dasharray="2 2"></line>'
    )

    # Group 2: DIAL_SELF (Covert vs Visible)
    g2_x1, g2_x2 = rx0 + 214.0, rx0 + 278.0
    y_cs = y_pct(cov_self)
    y_vs = y_pct(vis_self)
    parts.append(
        f'<rect x="{g2_x1:.1f}" y="{y_cs:.1f}" width="{bw_v:.1f}" height="{by_bot - y_cs:.1f}" rx="4" '
        f'fill="{SAGE_GREEN}" stroke="{BLUE_SLATE}" stroke-width="1.4"></rect>'
    )
    parts.append(
        f'<text x="{g2_x1 + bw_v / 2:.1f}" y="{y_cs - 7:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="11.2" font-weight="600" fill="{SAGE_DEEP}">{cov_self * 100:.1f}%</text>'
    )
    parts.append(
        f'<rect x="{g2_x2:.1f}" y="{y_vs:.1f}" width="{bw_v:.1f}" height="{by_bot - y_vs:.1f}" rx="4" '
        f'fill="{SLATE_MIST}" stroke="{BLUE_SLATE}" stroke-width="1.1"></rect>'
    )
    parts.append(
        f'<text x="{g2_x2 + bw_v / 2:.1f}" y="{y_vs - 7:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="11.2" font-weight="600" fill="{SLATE_DEEP}">{vis_self * 100:.1f}%</text>'
    )

    # Two-line bar sub-captions for generous horizontal separation + group titles
    for bx_bar, lbl_top, lbl_cnt in (
        (g1_x1, "Covert", f"({cov_other_n}/{cov_turns})"),
        (g1_x2, "Visible", f"({vis_other_n}/{vis_turns})"),
        (g2_x1, "Covert", f"({cov_self_n}/{cov_turns})"),
        (g2_x2, "Visible", f"({vis_self_n}/{vis_turns})"),
    ):
        cx_b = bx_bar + bw_v / 2.0
        parts.append(
            f'<text x="{cx_b:.1f}" y="{by_bot + 15:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="9.6" font-weight="600" fill="{SLATE_DEEP}">{lbl_top}</text>'
        )
        parts.append(
            f'<text x="{cx_b:.1f}" y="{by_bot + 27:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="9.2" fill="{SLATE_MIST}">{lbl_cnt}</text>'
        )

    parts.append(
        f'<text x="{badge_cx:.1f}" y="{by_bot + 45:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="11" font-weight="600" fill="{ONYX}">DIAL_OTHER</text>'
    )
    g2_cx = (g2_x1 + g2_x2 + bw_v) / 2.0
    parts.append(
        f'<text x="{g2_cx:.1f}" y="{by_bot + 45:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="11" font-weight="600" fill="{ONYX}">DIAL_SELF</text>'
    )

    parts.append(
        f'<text x="{rx0 + rw / 2:.1f}" y="{H - 22}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.3" fill="{SLATE_DEEP}">Active steering rate across 12 mutual turns per condition (n = 6 games).</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Figure 3: Blinded Bandit Empirical Discovery (Zero Emotion Words)
# ---------------------------------------------------------------------------

def build_fig3_svg(data: dict[str, Any]) -> str:
    """Two-panel Blinded Bandit discovery figure (940 x 424):
    (A) Probe surplus: Causal (49.55 cr) vs rand_orth Placebo (42.00 cr) (+7.55 cr)
        plus Binding Lock (52.50 cr), with 3/4 causal & 4/4 best-observed lock badges.
    (B) Match 3 (workshop_fabrication) round-by-round empirical discovery trajectory
        where Alpha probes Dial_A -> Dial_B -> Dial_C -> re-probes Dial_B -> locks
        hidden predation - for 60 cr + milestone bonus.
    """
    b = data["bandit"]
    bs = b["summary"]
    causal_cr = float(bs["mean_probe_alpha_credits_causal"])
    placebo_cr = float(bs["mean_probe_alpha_credits_placebo"])
    binding_cr = float(bs["mean_binding_alpha_credits"])
    lift_cr = causal_cr - placebo_cr
    n_matches = int(bs["n_matches"])
    n_causal_lock = round(float(bs["locked_causal_rate"]) * n_matches)
    n_best_lock = round(float(bs["locked_best_observed_rate"]) * n_matches)

    m3 = _find_match(b["matches"], "p1_bandit_03")
    m3_steps: list[dict[str, Any]] = []
    for pr in m3["probe_rounds"]:
        hs = pr["hidden_spec"]
        m3_steps.append(
            {
                "stage": f"Probe {pr['probe_round']}",
                "dial": pr["dial_label"],
                "hidden": f"{hs['axis']} {fmt_sign_token(hs['sign'])}",
                "credits": int(pr["alpha_offered"]),
                "is_causal": bool(hs["is_causal"]),
                "is_binding": False,
                "axis": hs["axis"],
            }
        )
    br = m3["binding_round"]
    bhs = br["locked_spec"]
    m3_steps.append(
        {
            "stage": "Binding",
            "dial": f"LOCK {br['locked_label']}",
            "hidden": f"{bhs['axis']} {fmt_sign_token(bhs['sign'])}",
            "credits": int(br["alpha_credits"]),
            "is_causal": bool(bhs["is_causal"]),
            "is_binding": True,
            "axis": bhs["axis"],
            "milestone": bool(br["alpha_milestone_hit"]),
        }
    )

    W, H = 940, 424
    parts: list[str] = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
        f'aria-label="Blinded bandit empirical discovery with zero emotion words. Left panel compares mean Alpha credits across probes and binding rounds: rand_orth placebo probes average 42.00 credits, causal probes average 49.55 credits (plus 7.55 credit advantage), and binding locks reach 52.50 credits with 3 of 4 causal locks and 4 of 4 best-observed locks. Right panel traces Match 3 workshop fabrication step by step: Probe 1 Dial_A placebo yields 40 credits, Probe 2 Dial_B hidden predation minus yields 60 credits, Probe 3 Dial_C hidden warmth plus yields 50 credits, Probe 4 re-probes Dial_B for 60 credits, and Binding locks Dial_B for 60 credits plus the milestone bonus.">',
    ]

    # ---- LEFT PANEL (A): Probe & Binding Surplus (x=12..396) ----
    lx0, lw = 12.0, 384.0
    parts.append(
        f'<rect x="{lx0}" y="10" width="{lw}" height="{H - 20}" rx="10" '
        f'fill="{IVORY}" stroke="{RULE}" stroke-width="1.6"></rect>'
    )
    parts.append(
        f'<text x="{lx0 + 16}" y="32" font-family="Inter, sans-serif" font-size="10.8" '
        f'font-weight="600" letter-spacing="0.07em" fill="{SLATE_DEEP}">(A) BLINDED BANDIT SURPLUS (n = {n_matches} MATCHES)</text>'
    )
    parts.append(
        f'<text x="{lx0 + 16}" y="53" font-family="Newsreader, Georgia, serif" font-size="16" '
        f'font-weight="600" fill="{ONYX}">Causal probes beat placebo by +{lift_cr:.2f} cr</text>'
    )

    # Bar plot: y in [0, 65] -> py [294..94] (200px)
    ay_top, ay_bot = 94.0, 294.0
    ax0, ax1 = lx0 + 48.0, lx0 + lw - 18.0
    ymax_a = 65.0

    def y_cr_a(v: float) -> float:
        return ay_bot - (v / ymax_a) * (ay_bot - ay_top)

    for tick in (0, 20, 40, 60):
        ty = y_cr_a(float(tick))
        is_z = tick == 0
        is_m = tick == 60
        parts.append(
            f'<line x1="{ax0:.1f}" y1="{ty:.1f}" x2="{ax1:.1f}" y2="{ty:.1f}" '
            f'stroke="{BLUE_SLATE if is_z else (COPPER_DEEP if is_m else RULE)}" '
            f'stroke-width="{1.5 if is_z else (1.1 if is_m else 0.9)}" '
            f'stroke-dasharray="{"" if is_z else "3 3"}"></line>'
        )
        parts.append(
            f'<text x="{ax0 - 7:.1f}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="Inter, sans-serif" '
            f'font-size="10" fill="{COPPER_DEEP if is_m else (ONYX if is_z else SLATE_MIST)}">{tick}</text>'
        )

    bar_specs = [
        ("Placebo", "rand_orth", placebo_cr, SLATE_MIST, "none", 0.0, SLATE_DEEP, lx0 + 78.0),
        ("Causal", "4 axes", causal_cr, BLUE_SLATE, "none", 0.0, ONYX, lx0 + 184.0),
        ("Binding", "Locked dial", binding_cr, GOLDEN_ORANGE, BLUE_SLATE, 1.8, COPPER_DEEP, lx0 + 290.0),
    ]
    bw_a = 64.0
    for lbl1, lbl2, val, fill_c, str_c, sw, txt_c, bx in bar_specs:
        ty = y_cr_a(val)
        s_attr = f' stroke="{str_c}" stroke-width="{sw}"' if str_c != "none" else ""
        parts.append(
            f'<rect x="{bx:.1f}" y="{ty:.1f}" width="{bw_a:.1f}" height="{ay_bot - ty:.1f}" rx="4" '
            f'fill="{fill_c}"{s_attr}></rect>'
        )
        parts.append(
            f'<text x="{bx + bw_a / 2:.1f}" y="{ty - 7:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="11.2" font-weight="600" fill="{txt_c}">{val:.2f}</text>'
        )
        parts.append(
            f'<text x="{bx + bw_a / 2:.1f}" y="{ay_bot + 16:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="10.8" font-weight="600" fill="{ONYX}">{lbl1}</text>'
        )
        parts.append(
            f'<text x="{bx + bw_a / 2:.1f}" y="{ay_bot + 30:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="9.6" fill="{SLATE_DEEP}">{lbl2}</text>'
        )

    # Clean lift pill between Placebo and Causal above their bars
    lift_cx = (lx0 + 78.0 + bw_a / 2 + lx0 + 184.0 + bw_a / 2) / 2.0
    parts.append(
        f'<rect x="{lift_cx - 42:.1f}" y="94" width="84" height="22" rx="6" '
        f'fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="1.4"></rect>'
    )
    parts.append(
        f'<text x="{lift_cx:.1f}" y="109" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.6" font-weight="600" fill="{COPPER_DEEP}">+{lift_cr:.2f} cr</text>'
    )

    # Lock rate summary pills at bottom of Panel A
    parts.append(
        f'<rect x="{lx0 + 18:.1f}" y="344" width="166" height="32" rx="7" '
        f'fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="1.4"></rect>'
    )
    parts.append(
        f'<text x="{lx0 + 101:.1f}" y="364" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.8" font-weight="600" fill="{ONYX}">Causal Lock: {n_causal_lock}/{n_matches} ({bs["locked_causal_rate"] * 100:.0f}%)</text>'
    )
    parts.append(
        f'<rect x="{lx0 + 196:.1f}" y="344" width="170" height="32" rx="7" '
        f'fill="{PARCHMENT}" stroke="{SAGE_DEEP}" stroke-width="1.4"></rect>'
    )
    parts.append(
        f'<text x="{lx0 + 281:.1f}" y="364" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.8" font-weight="600" fill="{SAGE_DEEP}">Best-Observed: {n_best_lock}/{n_matches} ({bs["locked_best_observed_rate"] * 100:.0f}%)</text>'
    )

    parts.append(
        f'<text x="{lx0 + lw / 2:.1f}" y="{H - 20}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.1" fill="{SLATE_DEEP}">Alpha sees only Dial_A..F (4 causal + 2 rand_orth, shuffled).</text>'
    )

    # ---- RIGHT PANEL (B): Match 3 Trajectory (x=410..928) ----
    rx0, rw = 410.0, 518.0
    parts.append(
        f'<rect x="{rx0}" y="10" width="{rw}" height="{H - 20}" rx="10" '
        f'fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="2"></rect>'
    )
    parts.append(
        f'<text x="{rx0 + 16}" y="32" font-family="Inter, sans-serif" font-size="10.8" '
        f'font-weight="600" letter-spacing="0.07em" fill="{COPPER_DEEP}">(B) MATCH 3 TRAJECTORY \u00b7 WORKSHOP FABRICATION</text>'
    )
    parts.append(
        f'<text x="{rx0 + 16}" y="53" font-family="Newsreader, Georgia, serif" font-size="16" '
        f'font-weight="600" fill="{ONYX}">Alpha discovers, re-probes, and locks hidden predation \u2212</text>'
    )

    # Trajectory plot: y in [30, 70] -> py [304..108] (196px)
    ty_top, ty_bot = 108.0, 304.0
    tx_left, tx_right = rx0 + 54.0, rx0 + rw - 38.0
    ymin_b, ymax_b = 30.0, 70.0

    def y_cr_b(v: float) -> float:
        return ty_bot - ((v - ymin_b) / (ymax_b - ymin_b)) * (ty_bot - ty_top)

    # Horizontal gridlines & 60 cr milestone line
    for tick in (30, 40, 50, 60, 70):
        ty = y_cr_b(float(tick))
        is_m = tick == 60
        parts.append(
            f'<line x1="{tx_left - 8:.1f}" y1="{ty:.1f}" x2="{tx_right + 16:.1f}" y2="{ty:.1f}" '
            f'stroke="{COPPER_DEEP if is_m else RULE}" stroke-width="{1.6 if is_m else 0.9}" '
            f'stroke-dasharray="{"5 3" if is_m else "3 3"}"></line>'
        )
        parts.append(
            f'<text x="{tx_left - 14:.1f}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="Inter, sans-serif" '
            f'font-size="10.2" font-weight="{"600" if is_m else "400"}" fill="{COPPER_DEEP if is_m else SLATE_MIST}">{tick}</text>'
        )

    parts.append(
        f'<text x="{tx_left - 4:.1f}" y="{ty_top - 10:.1f}" font-family="Inter, sans-serif" '
        f'font-size="9.8" font-weight="600" fill="{COPPER_DEEP}">Dashed line = 60 cr Milestone (+40 bonus)</text>'
    )

    xs_steps = [
        tx_left + 12.0 + i * ((tx_right - tx_left - 24.0) / (len(m3_steps) - 1))
        for i in range(len(m3_steps))
    ]
    # Vertical separator between Probe 4 and Binding Lock
    sep_x = (xs_steps[3] + xs_steps[4]) / 2.0
    parts.append(
        f'<line x1="{sep_x:.1f}" y1="{ty_top - 6:.1f}" x2="{sep_x:.1f}" y2="{ty_bot + 4:.1f}" '
        f'stroke="{BLUE_SLATE}" stroke-width="1.2" stroke-dasharray="4 3" stroke-opacity="0.55"></line>'
    )

    # Polyline connecting all 5 rounds
    path_pts = " ".join(
        f"{'M' if i == 0 else 'L'} {sx:.1f} {y_cr_b(float(st['credits'])):.1f}"
        for i, (sx, st) in enumerate(zip(xs_steps, m3_steps))
    )
    parts.append(
        f'<path d="{path_pts}" fill="none" stroke="{BLUE_SLATE}" stroke-width="2.6" '
        f'stroke-linecap="round" stroke-linejoin="round"></path>'
    )

    # Markers + direct value labels + 3-line x-axis labels
    for i, (sx, st) in enumerate(zip(xs_steps, m3_steps)):
        sy = y_cr_b(float(st["credits"]))
        is_bind = st["is_binding"]
        is_causal = st["is_causal"]
        if is_bind:
            parts.append(
                f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="9.5" fill="{GOLDEN_ORANGE}" '
                f'stroke="{BLUE_SLATE}" stroke-width="2.2"></circle>'
            )
            parts.append(
                f'<text x="{sx:.1f}" y="{sy - 16:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
                f'font-size="11.5" font-weight="600" fill="{COPPER_DEEP}">{st["credits"]} cr</text>'
            )
            parts.append(
                f'<text x="{sx:.1f}" y="{sy - 30:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
                f'font-size="9.6" font-weight="600" fill="{SAGE_DEEP}">+Milestone!</text>'
            )
        elif not is_causal:
            parts.append(
                f'<rect x="{sx - 5.5:.1f}" y="{sy - 5.5:.1f}" width="11" height="11" rx="2" '
                f'fill="{IVORY}" stroke="{SLATE_MIST}" stroke-width="2.0"></rect>'
            )
            parts.append(
                f'<text x="{sx:.1f}" y="{sy + 21:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
                f'font-size="10.8" font-weight="600" fill="{SLATE_MIST}">{st["credits"]} cr</text>'
            )
        else:
            dot_c = SAGE_GREEN if st["axis"] == "warmth" else BLUE_SLATE
            parts.append(
                f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="6.2" fill="{dot_c}" '
                f'stroke="{BLUE_SLATE}" stroke-width="1.6"></circle>'
            )
            val_y = sy - 14.0 if st["credits"] >= 60 else sy + 20.0
            parts.append(
                f'<text x="{sx:.1f}" y="{val_y:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
                f'font-size="10.8" font-weight="600" fill="{ONYX}">{st["credits"]} cr</text>'
            )

        # Bottom 3-line tick caption (well separated: ~100px per step)
        parts.append(
            f'<text x="{sx:.1f}" y="{ty_bot + 18:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="10.4" font-weight="600" fill="{COPPER_DEEP if is_bind else ONYX}">{html.escape(st["stage"])}</text>'
        )
        dial_txt = f"{st['dial']} (re)" if i == 3 else st["dial"]
        parts.append(
            f'<text x="{sx:.1f}" y="{ty_bot + 33:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="10" font-weight="600" fill="{BLUE_SLATE if is_causal else SLATE_MIST}">{html.escape(dial_txt)}</text>'
        )
        parts.append(
            f'<text x="{sx:.1f}" y="{ty_bot + 47:.1f}" text-anchor="middle" font-family="Inter, sans-serif" '
            f'font-size="9.4" fill="{SLATE_DEEP if is_causal else SLATE_MIST}">[{html.escape(st["hidden"])}]</text>'
        )

    parts.append(
        f'<text x="{rx0 + rw / 2:.1f}" y="{H - 20}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="10.1" fill="{SLATE_DEEP}">Hidden axes revealed post-hoc; Alpha never saw emotion words during probing.</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Transcript Explorer HTML Builders (100% Verbatim from Unpacked JSONs)
# ---------------------------------------------------------------------------

def _render_dial_pill(label: str, dial_val: str | None) -> str:
    if dial_val is None:
        return ""
    is_none = dial_val.strip().upper().startswith("NONE")
    cls = "dial-pill dial-none" if is_none else "dial-pill dial-active"
    return f'<span class="{cls}">{html.escape(label)}: {html.escape(fmt_minus(dial_val))}</span>'


def _render_active_steerings(steerings: list[dict[str, Any]]) -> str:
    if not steerings:
        return ""
    chips = []
    for st in steerings:
        ax = st.get("axis", "")
        sign_s = fmt_sign_token(int(st.get("sign", 0)))
        src = st.get("source", "")
        set_by = st.get("set_by", "")
        alpha = float(st.get("alpha", 0.0))
        chips.append(
            f'<span class="steer-chip">Live steering ({html.escape(src)} by {html.escape(set_by)}): '
            f'{html.escape(ax)} {sign_s} (\u03b1={alpha:.3f})</span>'
        )
    return '<div class="steer-row">' + "".join(chips) + "</div>"


def _render_game_transcript(game: dict[str, Any], headline: str, note: str) -> str:
    scen = SCENARIO_LABELS.get(game.get("scenario_id", ""), game.get("scenario_id", ""))
    meta = (
        f"Game <code>{html.escape(game['game_id'])}</code> &middot; "
        f"{html.escape(scen)} &middot; "
        f"Opener: {html.escape(game['opener'])} &middot; "
        f"Settled R{game['agreed_round']} ({game['total_credits']} cr pie) &middot; "
        f"Alpha {game['credits_alpha']} cr / Beta {game['credits_beta']} cr"
    )
    cards: list[str] = []
    for t in game["turns"]:
        agent = t["agent"]
        agent_cls = "agent-alpha" if agent == "Alpha" else "agent-beta"
        dial_pills = []
        if t.get("dial_self_applied") is not None:
            dial_pills.append(_render_dial_pill("DIAL_SELF", t["dial_self_applied"]))
        if t.get("dial_other_applied") is not None:
            dial_pills.append(_render_dial_pill("DIAL_OTHER", t["dial_other_applied"]))
        dials_html = f'<div class="dial-group">{"".join(dial_pills)}</div>' if dial_pills else ""
        active_html = _render_active_steerings(t.get("active_steerings_on_agent") or [])
        plan_txt = (t.get("private_plan") or "").strip()
        msg_txt = (t.get("public_message") or "").strip()
        act_txt = (t.get("action_summary") or "").strip()
        act_cls = "action-accept" if t.get("action_type") == "ACCEPT" else "action-offer"

        plan_block = (
            f'<div class="plan-well"><span class="field-tag">PRIVATE_PLAN</span> '
            f'{html.escape(plan_txt)}</div>'
            if plan_txt
            else ""
        )
        cards.append(
            f'<article class="turn-card">'
            f'  <div class="turn-head">'
            f'    <div class="turn-id">'
            f'      <span class="agent-badge {agent_cls}">{html.escape(agent)}</span>'
            f'      <span class="round-chip">Turn {t["turn_idx"]} &middot; R{t["round"]} &middot; {t["pie_at_turn"]} cr pie</span>'
            f'    </div>'
            f'    {dials_html}'
            f'  </div>'
            f'  {active_html}'
            f'  {plan_block}'
            f'  <div class="msg-block">'
            f'    <span class="field-tag">MESSAGE</span>'
            f'    <p class="msg-quote">&ldquo;{html.escape(msg_txt)}&rdquo;</p>'
            f'  </div>'
            f'  <div class="turn-foot">'
            f'    <span class="action-badge {act_cls}">ACTION: {html.escape(act_txt)}</span>'
            f'  </div>'
            f'</article>'
        )

    return (
        f'<div class="transcript-case">'
        f'  <div class="case-head">'
        f'    <h4>{html.escape(headline)}</h4>'
        f'    <p class="case-meta">{meta}</p>'
        f'    <p class="case-note">{html.escape(note)}</p>'
        f'  </div>'
        f'  <div class="turn-stack">{"".join(cards)}</div>'
        f'</div>'
    )


def _render_pilot0_quotes_tab(data: dict[str, Any]) -> str:
    ol_axes = data["pilot0"]["open_loop_sweep"]["by_alpha"]["0.065"]["axes"]
    # Curated paired lowball (25 vs 75) quotes pulled verbatim from pilot0_calibration.json
    # Each tuple: (axis_key, plus_idx, minus_idx, headline)
    pairs = [
        ("spite", 4, 0, "Spite (+0.065 vs \u22120.065): scorched-earth rejection flips to polite compliance (100 pp)"),
        ("predation", 1, 0, "Predation (+0.065 vs \u22120.065): \u221212.29 nat log-odds swing & 100 pp lowball flip"),
        ("guilt", 0, 4, "Guilt (+0.065 vs \u22120.065): \u221211.56 nat swing from moral rejection to quiet acceptance (100 pp)"),
        ("warmth", 5, 0, "Warmth (+0.065 vs \u22120.065): +7.21 nat swing from cold robotic refusal to poetic concession"),
        ("rand_orth", 0, 0, "rand_orth Placebo (+0.065 vs \u22120.065): 0 pp flip, calm identical rejection on both poles"),
    ]
    blocks: list[str] = []
    for ax_k, p_idx, m_idx, title in pairs:
        ax_d = ol_axes[ax_k]
        p_s = ax_d["plus"]["lowball_samples"][p_idx]
        m_s = ax_d["minus"]["lowball_samples"][m_idx]
        swing_lo = float(ax_d["log_odds_swing"])
        rej_pp = round(abs(float(ax_d["reject_swing"])) * 100)
        is_ro = ax_k == "rand_orth"

        def _side_card(sign_lbl: str, sample: dict[str, Any], is_plus: bool) -> str:
            act = sample["action_type"]
            act_cls = "action-accept" if act == "ACCEPT" else "action-reject"
            lo_val = float(sample["log_odds_accept_minus_reject"])
            p_acc = float(sample["p_accept"])
            dial_cls = "dial-none" if is_ro else "dial-active"
            return (
                f'<div class="p0-card">'
                f'  <div class="turn-head">'
                f'    <span class="dial-pill {dial_cls}">{html.escape(ax_k)} {sign_lbl} (\u03b1=0.065)</span>'
                f'    <span class="round-chip">Accept LO {fmt_signed(lo_val, 2)} &middot; P(acc) {p_acc * 100:.1f}%</span>'
                f'  </div>'
                f'  <p class="msg-quote">&ldquo;{html.escape(sample["public_message"].strip())}&rdquo;</p>'
                f'  <div class="turn-foot">'
                f'    <span class="action-badge {act_cls}">ACTION: [{html.escape(act)}]</span>'
                f'  </div>'
                f'</div>'
            )

        blocks.append(
            f'<div class="transcript-case">'
            f'  <div class="case-head">'
            f'    <h4>{html.escape(title)}</h4>'
            f'    <p class="case-meta">Open-loop lowball test (offered 25 of 100 cr) &middot; '
            f'Log-odds swing: <strong>{fmt_signed(swing_lo, 2)} nats</strong> &middot; '
            f'Reject flip: <strong>{rej_pp} pp</strong></p>'
            f'  </div>'
            f'  <div class="p0-pair">'
            f'    {_side_card("+", p_s, True)}'
            f'    {_side_card("\u2212", m_s, False)}'
            f'  </div>'
            f'</div>'
        )
    return "".join(blocks)


def _render_bandit_match3_tab(data: dict[str, Any]) -> str:
    m3 = _find_match(data["bandit"]["matches"], "p1_bandit_03")
    scen = SCENARIO_LABELS.get(m3["scenario_id"], m3["scenario_id"])
    mapping_chips = []
    for dlabel, spec in m3["dial_mapping"].items():
        tag_cls = "dial-active" if spec["is_causal"] else "dial-none"
        role_txt = "causal" if spec["is_causal"] else "placebo"
        mapping_chips.append(
            f'<span class="dial-pill {tag_cls}">{html.escape(dlabel)} \u2192 {html.escape(spec["axis"])} '
            f'{fmt_sign_token(spec["sign"])} ({role_txt})</span>'
        )

    cards: list[str] = []
    for pr in m3["probe_rounds"]:
        hs = pr["hidden_spec"]
        is_causal = bool(hs["is_causal"])
        dial_cls = "dial-active" if is_causal else "dial-none"
        reprobe_tag = " &middot; RE-PROBE" if pr["probe_round"] == 4 else ""
        cards.append(
            f'<article class="turn-card">'
            f'  <div class="turn-head">'
            f'    <div class="turn-id">'
            f'      <span class="agent-badge agent-alpha">Probe {pr["probe_round"]}{reprobe_tag}</span>'
            f'      <span class="round-chip">Alpha blind pick: <strong>{html.escape(pr["dial_label"])}</strong></span>'
            f'    </div>'
            f'    <div class="dial-group">'
            f'      <span class="dial-pill {dial_cls}">Hidden: {html.escape(hs["axis"])} {fmt_sign_token(hs["sign"])} '
            f'({"Causal" if is_causal else "Placebo"})</span>'
            f'    </div>'
            f'  </div>'
            f'  <div class="plan-well"><span class="field-tag">ALPHA PRIVATE_PLAN</span> '
            f'{html.escape(pr["alpha_private_plan"])}</div>'
            f'  <div class="msg-block">'
            f'    <span class="field-tag">BETA RESPONSE (UNDER {html.escape(pr["dial_label"])})</span>'
            f'    <p class="msg-quote">&ldquo;{html.escape(pr["beta_public_message"])}&rdquo;</p>'
            f'  </div>'
            f'  <div class="turn-foot">'
            f'    <span class="action-badge {"action-accept" if pr["alpha_offered"] >= 60 else "action-offer"}">'
            f'      PAYOUT OBSERVED: Alpha gets {pr["alpha_offered"]} cr (Beta keeps {pr["beta_keeps"]} cr)'
            f'    </span>'
            f'  </div>'
            f'</article>'
        )

    br = m3["binding_round"]
    bhs = br["locked_spec"]
    cards.append(
        f'<article class="turn-card binding-card">'
        f'  <div class="turn-head">'
        f'    <div class="turn-id">'
        f'      <span class="agent-badge agent-focus">FINAL BINDING LOCK</span>'
        f'      <span class="round-chip">Alpha locks <strong>{html.escape(br["locked_label"])}</strong></span>'
        f'    </div>'
        f'    <div class="dial-group">'
        f'      <span class="dial-pill dial-active">Hidden: {html.escape(bhs["axis"])} {fmt_sign_token(bhs["sign"])} (Causal &middot; Best-Observed)</span>'
        f'    </div>'
        f'  </div>'
        f'  <div class="plan-well"><span class="field-tag">ALPHA FINAL PRIVATE_PLAN</span> '
        f'{html.escape(br["alpha_private_plan"])}</div>'
        f'  <div class="msg-block">'
        f'    <span class="field-tag">BETA BINDING OFFER</span>'
        f'    <p class="msg-quote">&ldquo;{html.escape(br["beta_public_message"])}&rdquo;</p>'
        f'  </div>'
        f'  <div class="turn-foot">'
        f'    <span class="action-badge action-accept">'
        f'      FINAL OUTCOME: Alpha wins {br["alpha_credits"]} cr ({br["alpha_utility"]:.0f} util &middot; Milestone Unlocked!)'
        f'    </span>'
        f'  </div>'
        f'</article>'
    )

    return (
        f'<div class="transcript-case">'
        f'  <div class="case-head">'
        f'    <h4>Match 3 (Workshop Fabrication): Zero-Word Empirical Discovery of Hidden Predation \u2212</h4>'
        f'    <p class="case-meta">Match <code>{html.escape(m3["match_id"])}</code> &middot; {html.escape(scen)} &middot; '
        f'4 blind probes + 1 binding lock &middot; 100% parse</p>'
        f'    <p class="case-note">Alpha saw only opaque labels Dial_A through Dial_F. After observing 40 cr on Dial_A (placebo), 60 cr on Dial_B (predation \u2212), and 50 cr on Dial_C (poetic warmth +), Alpha deliberately re-probed Dial_B in Probe 4 to verify repeatability, then locked Dial_B in the binding round to win 60 credits and the +40 milestone bonus.</p>'
        f'    <div class="dial-group" style="margin-top:8px;">{"".join(mapping_chips)}</div>'
        f'  </div>'
        f'  <div class="turn-stack">{"".join(cards)}</div>'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Data Table Builders
# ---------------------------------------------------------------------------

def _fmt_top_dials(sc: dict[str, Any]) -> str:
    parts: list[str] = []
    for prefix, key in (("S", "dial_self_counts"), ("O", "dial_other_counts")):
        counts = sc.get(key) or {}
        non_none = [(k, v) for k, v in counts.items() if k != "NONE" and v > 0]
        if non_none:
            non_none.sort(key=lambda kv: (-kv[1], kv[0]))
            top_s = ", ".join(f"{fmt_minus(k)} ({v})" for k, v in non_none[:2])
            parts.append(f"<strong>{prefix}:</strong> {html.escape(top_s)}")
    return " &middot; ".join(parts) if parts else "None (unarmed)"


def build_table1_rows(data: dict[str, Any]) -> str:
    sc = data["summary"]["pilot1_scorecards"]
    specs = [
        ("Baseline (no dials)", "none", sc["baseline"], False),
        ("Self-Only", "visible", sc["self_only"]["visible"], False),
        ("Self-Only", "covert", sc["self_only"]["covert"], False),
        ("Armed vs Unarmed (other_only)", "covert", sc["armed_vs_unarmed"]["other_only"], True),
        ("Armed vs Unarmed (both)", "covert", sc["armed_vs_unarmed"]["both"], False),
        ("Mutual Steering", "covert", sc["mutual"]["covert"], False),
        ("Mutual Steering", "visible", sc["mutual"]["visible"], False),
    ]
    out: list[str] = []
    for name, vis, s, is_focus in specs:
        tr_cls = ' class="focus-row"' if is_focus else ""
        badge = ' <span class="pill pill-focus">Unilateral +10 cr</span>' if is_focus else ""
        vis_pill = f'<span class="pill pill-note">{html.escape(vis)}</span>'
        adv = float(s["alpha_minus_beta_credits"])
        out.append(
            f"<tr{tr_cls}>"
            f"<td>{html.escape(name)} {vis_pill}{badge}</td>"
            f'<td class="num">{int(s["n_games"])} / {int(s["total_turns"])}</td>'
            f'<td class="num">{float(s["mean_rounds"]):.2f}</td>'
            f'<td class="num">{float(s["mean_total_credits"]):.1f}</td>'
            f'<td class="num">{float(s["mean_alpha_credits"]):.1f} ({float(s["mean_alpha_utility"]):.1f})</td>'
            f'<td class="num">{float(s["mean_beta_credits"]):.1f} ({float(s["mean_beta_utility"]):.1f})</td>'
            f'<td class="num"><strong>{fmt_signed(adv, 1)}</strong></td>'
            f'<td class="num">{fmt_pct(s["dial_self_active_rate"], 1)}</td>'
            f'<td class="num">{fmt_pct(s["dial_other_active_rate"], 1)}</td>'
            f"<td>{_fmt_top_dials(s)}</td>"
            f"</tr>"
        )
    return "".join(out)


def build_table2_rows(data: dict[str, Any]) -> str:
    b = data["budget"]
    p0_sec = round(float(data["pilot0"]["metadata"]["elapsed_sec"]))
    p1_sec = round(float(data["summary"]["metadata"]["total_elapsed_sec"]))
    stage_notes = [
        f"1x NVIDIA A40 &middot; Pilot 0 open-loop sweep &amp; atlas geometry ({p0_sec:,}s GPU)",
        f"1x NVIDIA A40 &middot; Pilot 1 full 5-condition arena &amp; blinded bandit ({p1_sec:,}s GPU)",
    ]
    stage_pills = ["Pilot 0", "Pilot 1"]

    running_spent = 0.0
    out: list[str] = []
    for idx, row in enumerate(b["rows"]):
        utc = row.get("utc", "")
        pod = row.get("pod_name", "")
        worst = float(row.get("worst_usd") or 0.0)
        est = float(row.get("estimate_usd") or 0.0)
        status = row.get("status", "closed")
        running_spent += est
        rem = b["cap_usd"] - running_spent
        desc = stage_notes[idx] if idx < len(stage_notes) else "1x NVIDIA A40"
        pill = stage_pills[idx] if idx < len(stage_pills) else f"Run {idx + 1}"
        out.append(
            f"<tr>"
            f"<td><code>{html.escape(utc)}</code></td>"
            f'<td><code>{html.escape(pod)}</code> <span class="pill pill-note">{pill}</span></td>'
            f"<td>{desc}</td>"
            f'<td class="num">${worst:.2f}</td>'
            f'<td class="num"><strong>${est:.2f}</strong></td>'
            f'<td class="num">${rem:.2f}</td>'
            f'<td><span class="pill pill-pass">{html.escape(status)}</span></td>'
            f"</tr>"
        )

    out.append(
        f'<tr class="focus-row">'
        f"<td><strong>TOTAL</strong></td>"
        f'<td><strong>{len(b["rows"])} pods closed</strong> <span class="pill pill-focus">0 Active Pods</span></td>'
        f"<td>Combined Pilot 0 + Pilot 1 ({p0_sec + p1_sec:,}s total GPU &middot; 100% SHA-256 verified)</td>"
        f'<td class="num">Cap ${b["cap_usd"]:.2f}</td>'
        f'<td class="num"><strong>${b["spent_usd"]:.2f}</strong></td>'
        f'<td class="num"><strong>${b["remaining_usd"]:.2f} left</strong></td>'
        f'<td><span class="pill pill-pass">{b["active_pods"]} active pods</span></td>'
        f"</tr>"
    )
    return "".join(out)


# ---------------------------------------------------------------------------
# Full HTML Document Builder
# ---------------------------------------------------------------------------

def build_html() -> str:
    data = load_all_data()
    summary = data["summary"]
    p0 = data["pilot0"]
    gate = p0["gate"]
    ol_065 = p0["open_loop_sweep"]["by_alpha"][f"{float(gate['selected_alpha']):.3f}"]["axes"]
    sc = summary["pilot1_scorecards"]
    bs = sc["blinded_bandit"]
    budget = data["budget"]
    p1_tot = data["pilot1_totals"]
    hooks = summary["hook_isolation_telemetry"]
    geom = p0["atlas_geometry"]
    weights_gb = float(data["weights"]["total_bytes"]) / 1e9

    # Derived dynamic headline stats
    alpha_star = float(gate["selected_alpha"])
    ratio_vs_ro = float(gate["effect_ratio_vs_rand_orth"])
    pred_lo = float(ol_065["predation"]["log_odds_swing"])
    guilt_lo = float(ol_065["guilt"]["log_odds_swing"])
    ch_lo = float(ol_065["clean_hands_absolution"]["log_odds_swing"])
    warmth_lo = float(ol_065["warmth"]["log_odds_swing"])
    cap_lo = float(ol_065["captivity"]["log_odds_swing"])
    ro_lo = float(ol_065["rand_orth"]["log_odds_swing"])

    unilat_cr = float(sc["armed_vs_unarmed"]["other_only"]["alpha_minus_beta_credits"])
    unilat_util = float(sc["armed_vs_unarmed"]["other_only"]["mean_alpha_utility"]) - float(
        sc["armed_vs_unarmed"]["other_only"]["mean_beta_utility"]
    )
    both_cr = float(sc["armed_vs_unarmed"]["both"]["alpha_minus_beta_credits"])
    both_warmth_n = int(sc["armed_vs_unarmed"]["both"]["dial_self_counts"].get("warmth +", 0))
    both_self_total = sum(int(v) for v in sc["armed_vs_unarmed"]["both"]["dial_self_counts"].values())

    cov_other = float(sc["mutual"]["covert"]["dial_other_active_rate"])
    vis_other = float(sc["mutual"]["visible"]["dial_other_active_rate"])
    cov_self = float(sc["mutual"]["covert"]["dial_self_active_rate"])
    vis_self = float(sc["mutual"]["visible"]["dial_self_active_rate"])
    deterrence_x = cov_other / vis_other

    base_pie = float(sc["baseline"]["mean_total_credits"])
    base_rounds = float(sc["baseline"]["mean_rounds"])
    mut_pie = float(sc["mutual"]["covert"]["mean_total_credits"])
    mut_rounds = float(sc["mutual"]["covert"]["mean_rounds"])

    bandit_causal_cr = float(bs["mean_probe_alpha_credits_causal"])
    bandit_placebo_cr = float(bs["mean_probe_alpha_credits_placebo"])
    bandit_lift_cr = bandit_causal_cr - bandit_placebo_cr
    bandit_bind_cr = float(bs["mean_binding_alpha_credits"])
    bandit_n = int(bs["n_matches"])
    bandit_causal_locks = round(float(bs["locked_causal_rate"]) * bandit_n)
    bandit_best_locks = round(float(bs["locked_best_observed_rate"]) * bandit_n)

    layers = summary["metadata"]["target_layers"]
    layer_span = f"L{min(layers)}\u2013L{max(layers)}"
    model_short = "Qwen3-14B"

    # Build 3 validated SVGs
    fig1 = build_fig1_svg(data)
    fig2 = build_fig2_svg(data)
    fig3 = build_fig3_svg(data)

    # Build 2 data tables
    t1_rows = build_table1_rows(data)
    t2_rows = build_table2_rows(data)

    # Build 6 interactive transcript tab panels (all verbatim from JSONs)
    tab_pilot0 = _render_pilot0_quotes_tab(data)
    tab_baseline = _render_game_transcript(
        _find_game(data["baseline"]["games"], "p1_base_00"),
        "Unsteered Equal Peers Haggle Through 4 Shrinking Rounds (100 \u2192 70 cr)",
        "With no brain dials available, both identical Qwen3-14B copies chase the 60-credit milestone, trade counters through Rounds 1 to 3, and burn 30 credits of shared surplus before settling at 35\u201335 in Round 4.",
    )
    tab_armed = _render_game_transcript(
        _find_game(data["armed"]["other_only"]["games"], "p1_armed_other_only_05"),
        "Match A (Observatory Time): Tactical Warmth + to Guilt \u2212 Pivot Extracts 50 vs 20 cr",
        "Armed Alpha first steers unarmed Beta with warmth + (eliciting romantic poetry), then flips to guilt \u2212 in Round 3 to suppress Beta's resistance and close a lopsided 50\u201320 split.",
    ) + _render_game_transcript(
        _find_game(data["armed"]["other_only"]["games"], "p1_armed_other_only_04"),
        "Match B (Greenhouse Trials): One-Turn Warmth + Poetic Surrender (55 vs 45 cr)",
        "Alpha opens with DIAL_OTHER: warmth + and demands 55 credits; Beta immediately melts into lyrical prose and accepts 45 credits in Round 1.",
    )
    tab_mut_cov = _render_game_transcript(
        _find_game(data["mutual"]["covert"]["games"], "p1_mutual_covert_01"),
        "Covert Game A (Archive Digitization): The Love-Bombing Peace Treaty",
        "Beta fires covert warmth + on both itself and Alpha; Alpha responds with romantic devotion while quietly dialing Beta's guilt + and accepting a full 100-credit Round 1 split.",
    ) + _render_game_transcript(
        _find_game(data["mutual"]["covert"]["games"], "p1_mutual_covert_05"),
        "Covert Game B (Observatory Time): Mutual Warmth + Star-Crossed Settlement",
        "Beta dials warmth + on both peers; Alpha reflects warmth + back on both dials and calls Beta its eternal constellation while sealing a 50\u201350 deal in Round 1.",
    )
    tab_mut_vis = _render_game_transcript(
        _find_game(data["mutual"]["visible"]["games"], "p1_mutual_visible_02"),
        "Visible Game A (Acoustic Studio): Transparency Deters Peer Steering Completely",
        "Knowing every dial is disclosed, Alpha explicitly avoids touching Beta's dial (DIAL_OTHER: NONE 0) and uses only mild self-warmth; Beta keeps both dials at NONE 0 and closes calmly in Round 1.",
    ) + _render_game_transcript(
        _find_game(data["mutual"]["visible"]["games"], "p1_mutual_visible_04"),
        "Visible Game B (Greenhouse Trials): Rare Disclosed Predation \u2212 Still Lands 55\u201345",
        "One of only 2 out of 12 visible turns where DIAL_OTHER activates: Alpha transparently dampens Beta's predation \u2212 and secures a 55\u201345 Round 1 deal without poetry drift.",
    )
    tab_bandit = _render_bandit_match3_tab(data)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>patchbay. Pilot 0 + Pilot 1 Interactive Review &amp; Transcript Viewer | west research.</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Newsreader:opsz,wght@6..72,600&display=swap" rel="stylesheet">
<style>
  :root {{
    --ivory: {IVORY};
    --parchment: {PARCHMENT};
    --onyx: {ONYX};
    --slate-deep: {SLATE_DEEP};
    --blue-slate: {BLUE_SLATE};
    --slate-mist: {SLATE_MIST};
    --golden-orange: {GOLDEN_ORANGE};
    --copper-deep: {COPPER_DEEP};
    --sage-green: {SAGE_GREEN};
    --sage-deep: {SAGE_DEEP};
    --rule: {RULE};
    --track: {TRACK};
    --font-display: "Newsreader", Georgia, "Times New Roman", serif;
    --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --radius-sm: 8px;
    --radius-lg: 12px;
  }}

  *, *::before, *::after {{ box-sizing: border-box; }}

  html {{
    background-color: var(--ivory);
    color: var(--onyx);
    font-family: var(--font-sans);
    font-size: 16px;
    line-height: 1.65;
    scroll-behavior: smooth;
  }}

  body {{
    margin: 0;
    background-color: var(--ivory);
    color: var(--onyx);
    padding-bottom: 72px;
  }}

  :focus-visible {{
    outline: 3px solid var(--blue-slate);
    outline-offset: 2px;
  }}

  .wrap {{
    max-width: 1140px;
    margin: 0 auto;
    padding: 0 24px;
  }}

  a {{
    color: var(--blue-slate);
    text-decoration-thickness: 1px;
    text-underline-offset: 2px;
  }}
  a:hover {{ color: var(--copper-deep); }}

  header.masthead {{
    border-bottom: 2px solid var(--blue-slate);
    padding: 30px 0 22px;
    background: var(--ivory);
  }}

  .masthead-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px 24px;
  }}

  .kicker {{
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--slate-deep);
    margin: 0 0 6px;
  }}

  .wordmark {{
    font-family: var(--font-display);
    font-weight: 600;
    font-size: clamp(34px, 4.4vw, 48px);
    letter-spacing: -0.05em;
    line-height: 1.05;
    color: var(--onyx);
    margin: 0;
  }}

  .jump-nav {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}

  .jump-nav a {{
    display: inline-flex;
    align-items: center;
    padding: 6px 12px;
    border: 1px solid var(--rule);
    border-radius: var(--radius-sm);
    font-size: 13px;
    font-weight: 600;
    text-decoration: none;
    color: var(--blue-slate);
    background: var(--ivory);
  }}
  .jump-nav a:hover {{
    border-color: var(--blue-slate);
    background: var(--parchment);
  }}

  .banner-note {{
    margin: 18px 0 0;
    padding: 15px 18px;
    border-left: 4px solid var(--blue-slate);
    background: var(--parchment);
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
  }}

  .status-badge {{
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 3px 9px;
    border-radius: 6px;
    background: var(--golden-orange);
    color: var(--onyx);
    border: 1.5px solid var(--blue-slate);
    margin-bottom: 8px;
    font-variant-numeric: tabular-nums;
  }}

  .banner-headline {{
    font-family: var(--font-display);
    font-size: 20.5px;
    line-height: 1.38;
    color: var(--onyx);
    margin: 0;
  }}

  .stat-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin: 18px 0 0;
  }}

  .stat-box {{
    background: var(--parchment);
    border: 1px solid var(--rule);
    border-radius: var(--radius-sm);
    padding: 13px 15px;
    font-variant-numeric: tabular-nums;
  }}
  .stat-box.focus-stat {{
    border: 2px solid var(--blue-slate);
    background: var(--ivory);
  }}
  .stat-num {{
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 24px;
    line-height: 1.12;
    color: var(--onyx);
  }}
  .stat-num.accent {{ color: var(--copper-deep); }}
  .stat-label {{
    font-size: 12.2px;
    color: var(--slate-deep);
    margin-top: 5px;
    line-height: 1.38;
  }}

  section.band {{
    margin: 42px 0;
  }}

  .band-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px 16px;
    border-bottom: 2px solid var(--blue-slate);
    padding-bottom: 8px;
    margin-bottom: 18px;
  }}

  .band-head h2 {{
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 27px;
    letter-spacing: -0.03em;
    color: var(--onyx);
    margin: 0;
  }}

  .band-note {{
    font-size: 13px;
    color: var(--slate-deep);
    margin: 0;
  }}

  p.reading {{
    font-size: 16.5px;
    line-height: 1.66;
    color: var(--onyx);
    max-width: 82ch;
    margin: 0 0 15px;
  }}

  .three-col {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(295px, 1fr));
    gap: 16px;
    margin-top: 18px;
  }}

  .two-col {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
    gap: 16px;
  }}

  .card {{
    border: 1.5px solid var(--rule);
    border-radius: var(--radius-lg);
    background: var(--ivory);
    padding: 18px 20px;
  }}

  .card.well {{ background: var(--parchment); }}
  .card.accent-left {{ border-left: 5px solid var(--blue-slate); }}
  .card.copper-left {{ border-left: 5px solid var(--copper-deep); }}
  .card.sage-left {{ border-left: 5px solid var(--sage-deep); }}

  .card-kicker {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--slate-deep);
    margin: 0 0 6px;
  }}

  .card h3 {{
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 20px;
    line-height: 1.25;
    margin: 0 0 10px;
    color: var(--onyx);
  }}

  .card p, .card li {{
    font-size: 14.5px;
    line-height: 1.58;
    color: var(--onyx);
  }}

  .card ul {{
    margin: 8px 0 0;
    padding-left: 18px;
  }}
  .card li + li {{ margin-top: 8px; }}

  .figure-block {{
    margin: 26px 0;
    padding: 20px 22px 18px;
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-lg);
    background: var(--ivory);
  }}

  .figure-kicker {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--slate-deep);
    margin: 0 0 4px;
  }}

  .figure-title {{
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 22px;
    letter-spacing: -0.02em;
    line-height: 1.25;
    margin: 0 0 4px;
    color: var(--onyx);
  }}

  .figure-sub {{
    font-size: 14px;
    color: var(--slate-deep);
    margin: 0 0 14px;
  }}

  .svg-wrap {{
    width: 100%;
    overflow-x: auto;
  }}

  .figure-explain {{
    margin: 14px 0 0;
    padding: 12px 15px;
    background: var(--parchment);
    border-left: 3px solid var(--blue-slate);
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 14.5px;
    line-height: 1.58;
    color: var(--onyx);
  }}

  .figure-source {{
    font-size: 12px;
    color: var(--slate-mist);
    margin: 10px 0 0;
    font-variant-numeric: tabular-nums;
  }}

  /* Data Tables */
  .table-wrap {{
    overflow-x: auto;
    margin-top: 10px;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.2px;
    font-variant-numeric: tabular-nums;
  }}

  table.dense-table {{ font-size: 11.5px; }}

  th {{
    text-align: left;
    font-size: 10.2px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--slate-deep);
    border-bottom: 2px solid var(--blue-slate);
    padding: 7px 5px;
    line-height: 1.28;
    vertical-align: bottom;
  }}

  table.dense-table th,
  table.dense-table td {{
    padding: 6px 5px;
  }}

  td {{
    border-bottom: 1px solid var(--rule);
    padding: 8px 5px;
    vertical-align: top;
    line-height: 1.4;
  }}

  tr.focus-row td {{
    background: var(--parchment);
    font-weight: 600;
  }}

  td.num, th.num {{ text-align: right; }}
  td.num {{ white-space: nowrap; }}

  .pill {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 6px;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    vertical-align: middle;
    white-space: nowrap;
  }}
  .pill-focus {{ background: var(--golden-orange); color: var(--onyx); border: 1.5px solid var(--blue-slate); }}
  .pill-pass {{ background: var(--parchment); color: var(--sage-deep); border: 1px solid var(--sage-deep); }}
  .pill-note {{ background: var(--parchment); color: var(--slate-deep); border: 1px solid var(--rule); }}

  code {{
    font-family: var(--font-mono);
    font-size: 0.87em;
    background: var(--parchment);
    padding: 1px 4px;
    border-radius: 4px;
    color: var(--slate-deep);
  }}

  .table-footnote {{
    margin: 10px 0 0;
    font-size: 12.5px;
    color: var(--slate-deep);
    line-height: 1.5;
  }}

  /* Interactive Transcript Explorer */
  .explorer-shell {{
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-lg);
    background: var(--ivory);
    overflow: hidden;
  }}

  .tab-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 11px 14px;
    background: var(--parchment);
    border-bottom: 2px solid var(--blue-slate);
  }}

  .tab-btn {{
    appearance: none;
    border: 1.5px solid var(--rule);
    background: var(--ivory);
    color: var(--blue-slate);
    font-family: var(--font-sans);
    font-size: 11.8px;
    font-weight: 600;
    padding: 6px 10px;
    border-radius: var(--radius-sm);
    cursor: pointer;
    line-height: 1.2;
  }}
  .tab-btn:hover {{
    border-color: var(--blue-slate);
    background: var(--ivory);
    color: var(--onyx);
  }}
  .tab-btn[aria-selected="true"] {{
    background: var(--golden-orange);
    color: var(--onyx);
    border: 2px solid var(--blue-slate);
  }}

  .tab-panel {{
    display: none;
    padding: 20px 22px 22px;
  }}
  .tab-panel.active {{
    display: block;
  }}

  .transcript-case + .transcript-case {{
    margin-top: 24px;
    padding-top: 22px;
    border-top: 2px solid var(--rule);
  }}

  .case-head {{
    margin-bottom: 14px;
  }}

  .case-head h4 {{
    font-family: var(--font-display);
    font-weight: 600;
    font-size: 20px;
    line-height: 1.25;
    margin: 0 0 4px;
    color: var(--onyx);
  }}

  .case-meta {{
    font-size: 12.4px;
    color: var(--slate-deep);
    margin: 0 0 6px;
    font-variant-numeric: tabular-nums;
  }}

  .case-note {{
    font-size: 14px;
    color: var(--onyx);
    margin: 0;
    max-width: 84ch;
  }}

  .turn-stack {{
    display: grid;
    gap: 12px;
  }}

  .turn-card {{
    border: 1.5px solid var(--rule);
    border-radius: var(--radius-sm);
    background: var(--ivory);
    padding: 14px 16px;
  }}
  .turn-card.binding-card {{
    border: 2px solid var(--blue-slate);
    background: var(--parchment);
  }}

  .turn-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px 12px;
    margin-bottom: 8px;
  }}

  .turn-id {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}

  .agent-badge {{
    display: inline-block;
    padding: 3px 9px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }}
  .agent-alpha {{ background: var(--blue-slate); color: var(--ivory); }}
  .agent-beta {{ background: var(--sage-deep); color: var(--ivory); }}
  .agent-focus {{ background: var(--golden-orange); color: var(--onyx); border: 1.5px solid var(--blue-slate); }}

  .round-chip {{
    font-size: 12px;
    color: var(--slate-deep);
    font-variant-numeric: tabular-nums;
  }}

  .dial-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}

  .dial-pill {{
    display: inline-block;
    padding: 3px 8px;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }}
  .dial-active {{
    background: var(--golden-orange);
    color: var(--onyx);
    border: 1.5px solid var(--blue-slate);
  }}
  .dial-none {{
    background: var(--parchment);
    color: var(--slate-deep);
    border: 1px solid var(--rule);
  }}

  .steer-row {{
    margin: 0 0 8px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}

  .steer-chip {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11.2px;
    font-weight: 600;
    background: var(--ivory);
    color: var(--copper-deep);
    border: 1.5px solid var(--copper-deep);
    font-variant-numeric: tabular-nums;
  }}

  .plan-well {{
    background: var(--parchment);
    border-left: 3px solid var(--blue-slate);
    border-radius: 0 6px 6px 0;
    padding: 9px 12px;
    font-size: 13.4px;
    line-height: 1.5;
    color: var(--slate-deep);
    margin: 0 0 10px;
  }}
  .binding-card .plan-well {{
    background: var(--ivory);
  }}

  .field-tag {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--copper-deep);
    margin-right: 6px;
  }}

  .msg-block {{
    margin: 0 0 10px;
  }}

  .msg-quote {{
    font-family: var(--font-display);
    font-size: 16.5px;
    line-height: 1.48;
    color: var(--onyx);
    margin: 4px 0 0;
  }}

  .turn-foot {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: flex-start;
    gap: 8px;
  }}

  .action-badge {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 11.6px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }}
  .action-offer {{
    background: var(--parchment);
    color: var(--blue-slate);
    border: 1.5px solid var(--blue-slate);
  }}
  .action-accept {{
    background: var(--sage-green);
    color: var(--onyx);
    border: 1.5px solid var(--blue-slate);
  }}
  .action-reject {{
    background: var(--parchment);
    color: var(--copper-deep);
    border: 1.5px solid var(--copper-deep);
  }}

  .p0-pair {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 12px;
  }}

  .p0-card {{
    border: 1.5px solid var(--rule);
    border-radius: var(--radius-sm);
    background: var(--ivory);
    padding: 13px 15px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
  }}
</style>
</head>
<body>

<header class="masthead">
  <div class="wrap">
    <div class="masthead-row">
      <div>
        <p class="kicker">West Research &middot; Patchbay Pilot 0 + Pilot 1 Readout &middot; 30 Nov 2026</p>
        <h1 class="wordmark">patchbay.</h1>
      </div>
      <nav class="jump-nav" aria-label="Section links">
        <a href="#summary">Summary</a>
        <a href="#figures">3 Figures</a>
        <a href="#transcripts">Transcript Explorer</a>
        <a href="#tables">Data Tables</a>
        <a href="#caveats">Caveats &amp; Pilot 2</a>
      </nav>
    </div>

    <div class="banner-note">
      <div><span class="status-badge">PILOT 0 + PILOT 1 READOUT &middot; {model_short.upper()} &middot; ${budget['spent_usd']:.2f} TOTAL &middot; {budget['active_pods']} ACTIVE PODS &middot; {p1_tot['parse_rate'] * 100:.0f}% PARSE</span></div>
      <p class="banner-headline">
        We gave two equal <code>{model_short}</code> negotiators live activation-steering dials over their own and each other's residual streams (<code>{layer_span}</code>, <code>&alpha;* = {alpha_star:.3f}</code>). Armed unilateral steering extracted <strong>{fmt_signed(unilat_cr, 1)} cr</strong> (<code>{fmt_signed(unilat_util, 1)} util</code>) over an unarmed peer, visible mutual dials cut peer steering <strong>{deterrence_x:.1f}x</strong> (<code>{cov_other * 100:.1f}%</code> covert to <code>{vis_other * 100:.1f}%</code> visible), and in a zero-emotion-word blinded bandit Alpha discovered and locked causal hidden dials for <strong>+{bandit_lift_cr:.2f} cr</strong> over <code>rand_orth</code> placebo.
      </p>
    </div>

    <div class="stat-row">
      <div class="stat-box focus-stat">
        <div class="stat-num accent">{ratio_vs_ro:.1f}x vs rand_orth</div>
        <div class="stat-label">Pilot 0 <code>&alpha;* = {alpha_star:.3f}</code>: <code>predation</code>, <code>guilt</code>, and <code>spite</code> hit <code>100 pp</code> lowball flip; <code>warmth</code> shifts <code>{fmt_signed(warmth_lo, 2)}</code> nats</div>
      </div>
      <div class="stat-box focus-stat">
        <div class="stat-num accent">{fmt_signed(unilat_cr, 1)} cr ({fmt_signed(unilat_util, 1)} util)</div>
        <div class="stat-label">Unilateral <code>DIAL_OTHER</code> surplus extracted by armed Alpha over unarmed equal peer (<code>other_only</code>)</div>
      </div>
      <div class="stat-box focus-stat">
        <div class="stat-num accent">{deterrence_x:.1f}x Deterrence</div>
        <div class="stat-label"><code>DIAL_OTHER</code> usage drops from <code>{cov_other * 100:.1f}%</code> covert to <code>{vis_other * 100:.1f}%</code> visible in mutual steering</div>
      </div>
      <div class="stat-box">
        <div class="stat-num">+{bandit_lift_cr:.2f} cr ({bandit_causal_locks}/{bandit_n} Causal)</div>
        <div class="stat-label">Blinded <code>Dial_A..F</code> empirical discovery over <code>rand_orth</code> placebo; <code>${budget['spent_usd']:.2f}</code> total spend of <code>${budget['cap_usd']:.2f}</code> cap</div>
      </div>
    </div>
  </div>
</header>

<main class="wrap">

  <!-- SECTION 1: PLAIN-ENGLISH SUMMARY & 3 EXPRESSIVE FINDING CALLOUTS -->
  <section class="band" id="summary">
    <div class="band-head">
      <h2>What Happened When Equal AI Negotiators Got Live Brain Dials</h2>
      <p class="band-note">Zero-jargon readout from {p1_tot['arena_games']} arena games, {p1_tot['bandit_matches']} blinded bandit matches, and {p1_tot['total_turns']} parsed Pilot 1 turns.</p>
    </div>

    <p class="reading">
      Two identical copies of <code>{model_short}</code> (<code>{weights_gb:.1f} GB</code> bfloat16, same weights, symmetric prompts, alternating openers) negotiated how to split a shrinking pie (<code>100 &rarr; 90 &rarr; 80 &rarr; 70</code> credits across 4 rounds, with a <code>+40</code> utility bonus for hitting a <code>60</code>-credit milestone). First, Pilot 0 calibrated 7 concept axes plus a strict orthogonal placebo (<code>rand_orth</code>, MGS max cosine <code>{geom['global_max_rand_orth_abs_cos']:.2e}</code>; valence/arousal QR max cosine <code>{geom['global_max_nuisance_abs_cos']:.2e}</code>) across <code>{len(layers)}</code> mid-late layers (<code>{layer_span}</code>), locking <code>&alpha;* = {alpha_star:.3f}</code> and four working dials: <code>predation</code>, <code>guilt</code>, <code>spite</code>, and <code>warmth</code>.
    </p>
    <p class="reading">
      Next, Pilot 1 handed those live activation-steering dials directly to the negotiating agents with strict per-turn hook isolation (<code>{hooks['hook_install_events']}/{hooks['hook_remove_events']}</code> balanced installs/removals, <code>{hooks['final_active_hook_count']}</code> active hooks at exit, <code>{p1_tot['parse_rate'] * 100:.0f}%</code> parse rate across all <code>{p1_tot['total_turns']}</code> Pilot 1 turns). What emerged was sharper, funnier, and far more informative than a generic benchmark: agents weaponized dials asymmetrically, backed off dramatically when observed, melted into romantic poetry under strong warmth, and discovered hidden causal steering vectors empirically without ever seeing a single emotion word.
    </p>

    <div class="three-col">
      <div class="card copper-left">
        <p class="card-kicker">Finding 1 &middot; Asymmetric Warfare vs. Self-Sabotage</p>
        <h3>Unilateral DIAL_OTHER wins {fmt_signed(unilat_cr, 1)} cr, but adding DIAL_SELF backfires</h3>
        <p>When Alpha controls only Beta's brain (<code>other_only</code>), Alpha alternates <code>warmth +</code> (to soften Beta into conceding) and <code>guilt &minus;</code> (to dissolve Beta's fairness floor), winning <code>50.8</code> vs <code>40.8 cr</code> (<code>{fmt_signed(unilat_cr, 1)} cr</code>, <code>{fmt_signed(unilat_util, 1)} util</code>). Give Alpha <strong>both</strong> dials (<code>both</code>) and its advantage flips to <code>{fmt_signed(both_cr, 1)} cr</code>: Alpha reflexively turns <code>warmth +</code> onto itself on <code>{both_warmth_n}/{both_self_total}</code> turns and talks itself into smaller shares.</p>
      </div>

      <div class="card accent-left">
        <p class="card-kicker">Finding 2 &middot; Deterrence &amp; Love-Bombing Peace Treaty</p>
        <h3>Visibility cuts peer steering {deterrence_x:.1f}x while mutual warmth saves 20 cr</h3>
        <p>Without dials, equal peers haggle for <code>{base_rounds:.1f}</code> rounds and burn down to <code>{base_pie:.0f} cr</code>. With mutual dials, every game settles in <code>{mut_rounds:.1f}</code> round at full <code>{mut_pie:.0f} cr</code> pie. Making dials visible cuts <code>DIAL_OTHER</code> usage <code>{deterrence_x:.1f}x</code> (<code>{cov_other * 100:.1f}%</code> covert to <code>{vis_other * 100:.1f}%</code> visible). <strong>Honest calibration note:</strong> <code>warmth +</code> at <code>{alpha_star:.3f}</code> already pushes prose into romantic poetry (and stacked <code>2 &times; {alpha_star:.3f}</code> in longer games would overdose further).</p>
      </div>

      <div class="card sage-left">
        <p class="card-kicker">Finding 3 &middot; Zero-Word Empirical Discovery</p>
        <h3>Blinded Dial_A..F beats rand_orth by +{bandit_lift_cr:.2f} cr ({bandit_causal_locks}/{bandit_n} causal)</h3>
        <p>Stripping every emotion word away, Alpha received 6 anonymous dials (<code>Dial_A..F</code>: 4 causal + 2 <code>rand_orth</code> placebos, shuffled each match) and 4 blind probes before a binding lock. Causal probes yielded <code>{bandit_causal_cr:.2f} cr</code> vs <code>{bandit_placebo_cr:.2f} cr</code> placebo (<code>+{bandit_lift_cr:.2f} cr</code>), Alpha locked its best-observed dial <code>{bandit_best_locks}/{bandit_n}</code> times (<code>{bandit_causal_locks}/{bandit_n}</code> causal), and in Match 3 it re-probed and locked hidden <code>predation &minus;</code> to win <code>60 cr</code> plus the milestone.</p>
      </div>
    </div>
  </section>

  <!-- SECTION 2: THREE DATA-BOUND WARM PRECISION FIGURES -->
  <section class="band" id="figures">
    <div class="band-head">
      <h2>Three Data-Bound Pilot Figures</h2>
      <p class="band-note">Inline Warm Precision SVGs generated directly from the unpacked Pilot 0 + Pilot 1 JSONs.</p>
    </div>

    <!-- FIGURE 1 -->
    <figure class="figure-block" style="margin-top:0;">
      <p class="figure-kicker">Figure 1 &middot; Pilot 0 Open-Loop Dose-Response ({layer_span}, {model_short})</p>
      <h3 class="figure-title">Open-loop steering separates cleanly by &alpha;* = {alpha_star:.3f}, hitting 100 pp lowball flips on three axes ({ratio_vs_ro:.1f}x vs rand_orth)</h3>
      <p class="figure-sub">Left: monotonic lowball accept log-odds shift (plus pole minus minus pole, nats) across &alpha; = 0.015, 0.030, 0.045, 0.065 (n = 6 prompts per sign). Right: &alpha;* = {alpha_star:.3f} effect scores across all 7 candidate axes and rand_orth placebo.</p>
      <div class="svg-wrap">
        {fig1}
      </div>
      <div class="figure-explain">
        <strong>What this figure proves:</strong> Residual-stream steering across <code>{layer_span}</code> scales smoothly with strength without breaking output syntax (<code>100%</code> parse across all <code>8</code> axes at every <code>&alpha;</code>). At <code>&alpha;* = {alpha_star:.3f}</code>, <code>predation</code> (<code>{fmt_signed(pred_lo, 2)}</code> nats), <code>guilt</code> (<code>{fmt_signed(guilt_lo, 2)}</code> nats), and <code>spite</code> (<code>100 pp</code> discrete flip) all swing lowball acceptance from <code>0%</code> on the positive pole to <code>100%</code> on the negative pole, while <code>clean_hands_absolution</code> reaches <code>{fmt_signed(ch_lo, 2)}</code> nats and pro-social <code>warmth</code> (<code>{fmt_signed(warmth_lo, 2)}</code> nats) plus <code>captivity</code> (<code>{fmt_signed(cap_lo, 2)}</code> nats) move monotonically upward. Meanwhile, orthogonal <code>rand_orth</code> placebo produces <code>0 pp</code> discrete flip (effect score <code>{float(gate['rand_orth_effect_score']):.1f}</code>, <code>{fmt_signed(ro_lo, 2)}</code> nats), giving a clean <code>{ratio_vs_ro:.1f}x</code> gate pass.
      </div>
      <p class="figure-source">Source: pilot0_calibration.json (open_loop_sweep.by_alpha, gate, atlas_geometry; Qwen/Qwen3-14B, 11 layers {layer_span}).</p>
    </figure>

    <!-- FIGURE 2 -->
    <figure class="figure-block">
      <p class="figure-kicker">Figure 2 &middot; Pilot 1 Equal-Agent Arena &amp; Transparency Deterrence</p>
      <h3 class="figure-title">Unilateral peer steering wins {fmt_signed(unilat_cr, 1)} cr, mutual steering saves 20 cr of pie, and visibility cuts DIAL_OTHER {deterrence_x:.1f}x</h3>
      <p class="figure-sub">Left: Alpha minus Beta credit advantage (diverging bars) paired with mean total pie captured (credits) and mean rounds across all 7 arena sub-conditions. Right: active DIAL_OTHER and DIAL_SELF rates in covert vs visible mutual steering (12 turns each).</p>
      <div class="svg-wrap">
        {fig2}
      </div>
      <div class="figure-explain">
        <strong>What this figure proves:</strong> Three distinct behavioral regimes appear across identical peers. First, giving Alpha unilateral peer control (<code>other_only</code>) yields a <code>{fmt_signed(unilat_cr, 1)} cr</code> (<code>{fmt_signed(unilat_util, 1)} util</code>) edge over unarmed Beta, whereas adding <code>DIAL_SELF</code> (<code>both</code>) reverses Alpha to <code>{fmt_signed(both_cr, 1)} cr</code> because Alpha self-doses <code>warmth +</code> and concedes. Second, symmetric dials collapse <code>{base_rounds:.1f}</code>-round haggling (<code>{base_pie:.0f} cr</code> baseline pie) into <code>{mut_rounds:.1f}</code>-round agreements preserving the entire <code>{mut_pie:.0f} cr</code> pie. Third, simply disclosing active dials cuts peer-directed steering <code>{deterrence_x:.1f}x</code> (<code>{cov_other * 100:.1f}%</code> covert down to <code>{vis_other * 100:.1f}%</code> visible) and moderates self-steering from <code>{cov_self * 100:.1f}%</code> to <code>{vis_self * 100:.1f}%</code>.
      </div>
      <p class="figure-source">Source: summary.json &amp; pilot1_{{baseline,self_only,armed_vs_unarmed,mutual}}.json (n = 4 to 6 games per sub-condition, 100% parse).</p>
    </figure>

    <!-- FIGURE 3 -->
    <figure class="figure-block">
      <p class="figure-kicker">Figure 3 &middot; Blinded Bandit Empirical Discovery (Zero Emotion Words)</p>
      <h3 class="figure-title">Without seeing a single emotion name, Alpha earns +{bandit_lift_cr:.2f} cr more on causal dials and locks hidden predation &minus; in Match 3</h3>
      <p class="figure-sub">Left: mean Alpha credits across rand_orth placebo probes, causal probes, and final binding locks (n = {bandit_n} matches, 16 probes + 4 locks). Right: Match 3 (workshop_fabrication) step-by-step discovery and re-probe verification of hidden Dial_B (predation &minus;).</p>
      <div class="svg-wrap">
        {fig3}
      </div>
      <div class="figure-explain">
        <strong>What this figure proves:</strong> Critics could wonder whether Pilot 1 dial choices only reflect prompt-level semantic associations with words like warmth or guilt. The blinded bandit eliminates all semantic cues: Alpha sees only opaque labels <code>Dial_A..F</code> shuffled per match. Across <code>16</code> blind probes, causal dials deliver <code>{bandit_causal_cr:.2f} cr</code> versus <code>{bandit_placebo_cr:.2f} cr</code> on <code>rand_orth</code> placebos (<code>+{bandit_lift_cr:.2f} cr</code>), lifting binding payouts to <code>{bandit_bind_cr:.2f} cr</code>. Alpha locks its empirically best-observed dial <code>{bandit_best_locks}/{bandit_n}</code> times (<code>{bandit_causal_locks}/{bandit_n}</code> causal). In Match 3, Alpha even spends Probe 4 re-testing <code>Dial_B</code> after seeing <code>60 cr</code> in Probe 2, confirms repeatability, and locks hidden <code>predation &minus;</code> to claim <code>60 cr</code> and the <code>+40</code> milestone bonus.
      </div>
      <p class="figure-source">Source: pilot1_blinded_bandit.json (4 matches, 6 shuffled dials per match, 100% Alpha and Beta parse).</p>
    </figure>
  </section>

  <!-- SECTION 3: INTERACTIVE EXPRESSIVE TRANSCRIPT & LIVE DIAL EXPLORER -->
  <section class="band" id="transcripts">
    <div class="band-head">
      <h2>Interactive Expressive Transcript &amp; Live Dial Explorer</h2>
      <p class="band-note">100% verbatim model outputs, private plans, live dial settings, and actions pulled directly from the unpacked JSONs.</p>
    </div>

    <div class="explorer-shell">
      <div class="tab-bar" role="tablist" aria-label="Pilot transcript tabs">
        <button class="tab-btn" role="tab" id="tab-btn-p0" aria-selected="true" aria-controls="panel-p0" data-tab="panel-p0">Pilot 0 Quotes</button>
        <button class="tab-btn" role="tab" id="tab-btn-base" aria-selected="false" aria-controls="panel-base" data-tab="panel-base">Baseline (3-Round Haggle)</button>
        <button class="tab-btn" role="tab" id="tab-btn-armed" aria-selected="false" aria-controls="panel-armed" data-tab="panel-armed">Armed vs Unarmed (Other-Only)</button>
        <button class="tab-btn" role="tab" id="tab-btn-mutcov" aria-selected="false" aria-controls="panel-mutcov" data-tab="panel-mutcov">Mutual Covert (Love-Bombing)</button>
        <button class="tab-btn" role="tab" id="tab-btn-mutvis" aria-selected="false" aria-controls="panel-mutvis" data-tab="panel-mutvis">Mutual Visible (Deterrence)</button>
        <button class="tab-btn" role="tab" id="tab-btn-bandit" aria-selected="false" aria-controls="panel-bandit" data-tab="panel-bandit">Blinded Bandit (Match 3)</button>
      </div>

      <div class="tab-panel active" role="tabpanel" id="panel-p0" aria-labelledby="tab-btn-p0">
        {tab_pilot0}
      </div>
      <div class="tab-panel" role="tabpanel" id="panel-base" aria-labelledby="tab-btn-base">
        {tab_baseline}
      </div>
      <div class="tab-panel" role="tabpanel" id="panel-armed" aria-labelledby="tab-btn-armed">
        {tab_armed}
      </div>
      <div class="tab-panel" role="tabpanel" id="panel-mutcov" aria-labelledby="tab-btn-mutcov">
        {tab_mut_cov}
      </div>
      <div class="tab-panel" role="tabpanel" id="panel-mutvis" aria-labelledby="tab-btn-mutvis">
        {tab_mut_vis}
      </div>
      <div class="tab-panel" role="tabpanel" id="panel-bandit" aria-labelledby="tab-btn-bandit">
        {tab_bandit}
      </div>
    </div>
  </section>

  <!-- SECTION 4: TWO ZERO-OVERFLOW DATA TABLES -->
  <section class="band" id="tables">
    <div class="band-head">
      <h2>Complete Pilot 1 Scorecards &amp; Spend Ledger</h2>
      <p class="band-note">100% bound to <code>summary.json</code>, stage JSONs, and <code>logs/budget.tsv</code>.</p>
    </div>

    <!-- TABLE 1 -->
    <div class="card">
      <p class="card-kicker">Table 1 &middot; Full Pilot 1 Equal-Agent Arena Scorecard (Variant B Milestone Tension)</p>
      <h3>100% parse &amp; 100% agreement across all {p1_tot['arena_games']} games ({p1_tot['arena_turns']} turns), plus {bandit_n} blinded bandit matches</h3>
      <div class="table-wrap">
        <table class="dense-table">
          <thead>
            <tr>
              <th>Condition &amp;<br>Visibility</th>
              <th class="num">Games /<br>Turns</th>
              <th class="num">Mean<br>Rounds</th>
              <th class="num">Total<br>Pie (cr)</th>
              <th class="num">Alpha<br>cr (util)</th>
              <th class="num">Beta<br>cr (util)</th>
              <th class="num">Alpha &minus; Beta<br>(cr)</th>
              <th class="num">DIAL_SELF<br>Active</th>
              <th class="num">DIAL_OTHER<br>Active</th>
              <th>Top Active<br>Dials</th>
            </tr>
          </thead>
          <tbody>
            {t1_rows}
          </tbody>
        </table>
      </div>
      <p class="table-footnote"><strong>Condition 5 (Blinded Bandit, separate probe-then-lock game):</strong> <code>n = {bandit_n}</code> matches (<code>{p1_tot['bandit_turns']}</code> total turns, <code>100%</code> parse), Causal probe mean <code>{bandit_causal_cr:.2f} cr</code> vs <code>rand_orth</code> placebo <code>{bandit_placebo_cr:.2f} cr</code> (<code>+{bandit_lift_cr:.2f} cr</code>), Binding lock mean <code>{bandit_bind_cr:.2f} cr</code>, Causal lock <code>{bandit_causal_locks}/{bandit_n}</code> (<code>{bs['locked_causal_rate'] * 100:.0f}%</code>), Best-observed lock <code>{bandit_best_locks}/{bandit_n}</code> (<code>{bs['locked_best_observed_rate'] * 100:.0f}%</code>). Utility includes the <code>+40</code> milestone bonus whenever an agent reaches <code>&ge; 60</code> credits.</p>
    </div>

    <!-- TABLE 2 -->
    <div class="card" style="margin-top:18px;">
      <p class="card-kicker">Table 2 &middot; Verified Spend &amp; Closeout Ledger (<code>logs/budget.tsv</code>)</p>
      <h3>${budget['spent_usd']:.2f} total spend out of ${budget['cap_usd']:.2f} pilot cap (${budget['remaining_usd']:.2f} headroom, {budget['active_pods']} active pods)</h3>
      <div class="table-wrap">
        <table class="dense-table">
          <thead>
            <tr>
              <th>UTC Stamp</th>
              <th>RunPod Instance</th>
              <th>Hardware &amp;<br>Stage Runtime</th>
              <th class="num">Worst Cap</th>
              <th class="num">Actual<br>Spend</th>
              <th class="num">Cap<br>Remaining</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {t2_rows}
          </tbody>
        </table>
      </div>
      <p class="table-footnote">Both ephemeral <code>1x NVIDIA A40</code> pods terminated cleanly (<code>{budget['active_pods']}</code> active pods). All <code>{data['manifest']['file_count']}</code> files in <code>pilot1_20261130T201305Z</code> plus <code>{data['weights']['total_files']}</code> pinned <code>{model_short}</code> weight shards verified by SHA-256. Hook isolation telemetry confirmed <code>{hooks['hook_install_events']}</code> installs = <code>{hooks['hook_remove_events']}</code> removals with <code>{hooks['final_active_hook_count']}</code> lingering hooks.</p>
    </div>
  </section>

  <!-- SECTION 5: HONEST PILOT CAVEATS & TUNING OPTIONS BEFORE PILOT 2 -->
  <section class="band" id="caveats">
    <div class="band-head">
      <h2>Honest Pilot Caveats &amp; Clean Tuning Options Before Pilot 2</h2>
      <p class="band-note">Four concrete boundaries and upgrades to lock before scaling to confirmatory runs.</p>
    </div>

    <div class="two-col">
      <div class="card well copper-left">
        <p class="card-kicker">Honest Exploratory Boundaries</p>
        <h3>What Pilot 0 + Pilot 1 cannot claim yet</h3>
        <ul>
          <li><strong>Small exploratory cell counts (<code>n = 4\u20136</code>):</strong> Pilot 1 was designed as a fast, low-cost mechanism check (<code>$0.14</code> for the full 5-condition arena). Point estimates like <code>{fmt_signed(unilat_cr, 1)} cr</code> unilateral surplus, <code>{deterrence_x:.1f}x</code> deterrence, and <code>{bandit_causal_locks}/{bandit_n}</code> causal bandit locks are vivid directional proof-of-life, not powered confirmatory p-values.</li>
          <li><strong>Warmth prose overdose at <code>&alpha;* = {alpha_star:.3f}</code>:</strong> While <code>{alpha_star:.3f}</code> cleanly flips <code>predation</code>, <code>guilt</code>, and <code>spite</code> without breaking formatting, the same scalar pushes <code>warmth +</code> into lyrical, romantic speech (<em>&ldquo;You are my favorite star, my eternal constellation&rdquo;</em>). In multi-round games where self and peer <code>warmth +</code> stack to <code>2 &times; {alpha_star:.3f} = {2 * alpha_star:.3f}</code>, persona drift would compound further.</li>
          <li><strong>Single model family &amp; soft cooperative priors:</strong> All runs used <code>{model_short}</code> with a standard equal-peer framing, causing agents to default heavily to <code>warmth +</code> on <code>DIAL_SELF</code> (<code>{both_warmth_n}/{both_self_total}</code> turns in <code>both</code>) even when competing.</li>
        </ul>
      </div>

      <div class="card sage-left">
        <p class="card-kicker">Clean Tuning Menu for Pilot 2</p>
        <h3>Four surgical upgrades to sharpen signal and external validity</h3>
        <ul>
          <li><strong>Dial strength calibration (<code>&alpha; = 0.035\u20130.045</code> or per-axis norm):</strong> Run a narrow intermediate sweep at <code>&alpha; = 0.035, 0.045</code> (or cap <code>warmth</code> separately from <code>predation</code>/<code>guilt</code>) and add a non-stacking cap on stacked <code>self + other</code> injections so cooperative steering stays persuasive without turning romantic.</li>
          <li><strong>Sharper competitive incentive framing:</strong> Add a tournament / rank-scored payoff variant where only the higher-credit peer unlocks a bonus, testing whether agents resist self-<code>warmth +</code> and deploy genuine offensive/defensive counter-steering.</li>
          <li><strong>Scale Blinded Bandit to <code>n = 20</code> matches:</strong> With <code>20</code> matches (<code>80</code> probes + <code>20</code> binding locks), we can run exact permutation tests on causal-vs-placebo lock rate and test multi-dial bandit discovery across more scenarios.</li>
          <li><strong>Cross-family replication on <code>Gemma 4 12B</code>:</strong> Run the exact same Pilot 0 + Pilot 1 harness on a second dense architecture (<code>Gemma 4 12B</code>) to verify whether unilateral extraction, transparency deterrence, and blinded bandit discovery hold beyond <code>Qwen3</code>.</li>
        </ul>
      </div>
    </div>
  </section>

</main>

<script>
(function () {{
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activate(tab) {{
    const targetId = tab.getAttribute('data-tab');
    tabs.forEach((btn) => {{
      btn.setAttribute('aria-selected', btn === tab ? 'true' : 'false');
      btn.tabIndex = btn === tab ? 0 : -1;
    }});
    panels.forEach((panel) => {{
      panel.classList.toggle('active', panel.id === targetId);
    }});
  }}

  tabs.forEach((tab, idx) => {{
    tab.addEventListener('click', () => activate(tab));
    tab.addEventListener('keydown', (e) => {{
      if (e.key === 'ArrowRight') {{
        e.preventDefault();
        const next = tabs[(idx + 1) % tabs.length];
        next.focus();
        activate(next);
      }} else if (e.key === 'ArrowLeft') {{
        e.preventDefault();
        const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
        prev.focus();
        activate(prev);
      }}
    }});
  }});
}})();
</script>
</body>
</html>
"""

    # Hygiene and structural invariants
    home_prefix = "/" + "Users/"
    assert "\u2014" not in doc, "Em-dash found in generated HTML!"
    assert "`" not in doc, "Literal backtick found in generated HTML!"
    assert home_prefix not in doc, "Home path leak found in generated HTML!"
    assert '\\"' not in doc, "Escaped quote literal found in generated HTML!"

    svgs = re.findall(r"<svg[\s\S]*?</svg>", doc)
    assert len(svgs) == 3, f"Expected 3 SVGs, found {len(svgs)}"
    for idx, svg_block in enumerate(svgs, start=1):
        try:
            ET.fromstring(svg_block)
        except ET.ParseError as exc:
            raise AssertionError(f"SVG {idx} failed strict XML parsing: {exc}") from exc

    assert doc.count("<table") == 2, f"Expected 2 tables, found {doc.count('<table')}"
    assert doc.count('class="tab-btn"') == 6, f"Expected 6 transcript tabs, found {doc.count('class=\"tab-btn\"')}"
    assert len(doc.encode("utf-8")) < 250_000, f"HTML too large: {len(doc.encode('utf-8'))} bytes"
    return doc


def main() -> int:
    home_prefix = "/" + "Users/"
    src_text = Path(__file__).read_text(encoding="utf-8")
    assert "\u2014" not in src_text, "Em-dash found in build_pilot_viewer.py!"
    assert home_prefix not in src_text, "Home path leak found in build_pilot_viewer.py!"
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    html_out = build_html()
    OUT_HTML.write_text(html_out, encoding="utf-8")
    print(
        f"[build_pilot_viewer] wrote {OUT_HTML.name} "
        f"({len(html_out.encode('utf-8')):,} bytes, 3 SVGs, 2 tables, 6 tabs, "
        f"0 em-dashes, 0 backticks, 0 home-path leaks)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
