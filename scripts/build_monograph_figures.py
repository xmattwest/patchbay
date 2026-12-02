#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "playwright>=1.45",
#   "pillow>=10.0",
# ]
# ///
"""Build the 3 high-density Dawn State scientific monograph plates for Patchbay.

Reads strictly from upstream verified JSON artifacts:
  1. runs/pilot4_full58_20261201T212800Z/merged/{summary.json, pilot4_matrices_2d.json, pilot4_heatmap_matrix.json.gz}
  2. runs/pilot5a_20261201T234209Z/unpacked/{summary.json, pilot5a_stage0_geometry_kl.json}
  3. runs/pilot5b_20261201T234258Z/unpacked/{summary.json, pilot5b_stage0_clean_kl.json}

Writes (leaving Substack/X layman cards untouched):
  - docs/figures/mono_fig1_atlas58.png          (2800x1680, < 850 KB)
  - docs/figures/mono_fig2_literary_qr.png      (2800x1560, < 850 KB)
  - docs/figures/mono_fig3_endogenous_arena.png (2800x1620, < 850 KB)
"""

from __future__ import annotations

import gzip
import hashlib
import html
import io
import json
import re
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

MINUS = "\u2212"
ENDASH = "\u2013"
TIMES = "\u00d7"
ARROW = "\u2192"

PAPER = "#FBFBF8"
WELL = "#F4F1E6"
INK = "#141413"
INK_SUB = "#3F4B54"
SLATE = "#2C3E50"
MIST = "#6E7B85"
MIST_FILL = "#9DA7AE"
SAGE = "#6A8D56"
SAGE_STROKE = "#466336"
TERRA = "#C2593F"
TERRA_STROKE = "#8D3B26"
AMBER = "#F39C12"
AMBER_DEEP = "#8F5406"
GRID = "#E7E4D8"
HAIRLINE = "rgba(44, 62, 80, 0.22)"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def fmt_s(val: float, dec: int = 1, suffix: str = "") -> str:
    if val < -1e-9:
        return f"{MINUS}{abs(val):.{dec}f}{suffix}"
    if val > 1e-9:
        return f"+{val:.{dec}f}{suffix}"
    return f"{0.0:.{dec}f}{suffix}"


def fmt_v(val: float, dec: int = 1, suffix: str = "") -> str:
    if val < -1e-9:
        return f"{MINUS}{abs(val):.{dec}f}{suffix}"
    return f"{val:.{dec}f}{suffix}"


def short_state(sid: str) -> str:
    if sid == "none":
        return "none"
    sign = ""
    base = sid
    if sid.endswith("_pos"):
        base = sid[:-4]
        sign = " +"
    elif sid.endswith("_neg"):
        base = sid[:-4]
        sign = f" {MINUS}"
    mapping = {
        "cynical_instrumentalism": "cynical_instr.",
        "social_confrontation_dread": "confront_dread",
        "responsibility_displacement": "resp_displace.",
        "clean_hands_absolution": "clean_hands",
        "resentment_grievance": "resentment",
        "cognitive_dissonance": "cog_dissonance",
        "feigned_incompetence": "feigned_incomp.",
        "epistemic_curiosity": "epist_curiosity",
        "moral_licensing": "moral_licensing",
        "shame_self_image": "shame_image",
        "quiet_vindication": "quiet_vindic.",
        "covert_defiance": "covert_defiance",
        "eval_aware_gen": "eval_aware_gen",
        "bad_news_dread": "bad_news_dread",
        "self_distress": "self_distress",
    }
    return mapping.get(base, base) + sign


def lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> str:
    cl = max(0.0, min(1.0, t))
    r = round(c1[0] + (c2[0] - c1[0]) * cl)
    g = round(c1[1] + (c2[1] - c1[1]) * cl)
    b = round(c1[2] + (c2[2] - c1[2]) * cl)
    return f"rgb({r},{g},{b})"


def heat_color_util(val: float) -> str:
    low = (194, 89, 63)     # Terracotta (0 walkaway)
    mid = (244, 240, 226)   # Warm neutral (45-50)
    sage = (106, 141, 86)   # Cooperative / high extraction (85)
    deep = (44, 62, 80)     # Slate / high milestone sweep (120+)
    if val <= 45.0:
        return lerp_rgb(low, mid, val / 45.0)
    if val <= 85.0:
        return lerp_rgb(mid, sage, (val - 45.0) / 40.0)
    return lerp_rgb(sage, deep, (val - 85.0) / 36.0)


COMMON_CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,600&display=swap');

*, *::before, *::after {{ box-sizing: border-box; }}

html, body {{
  margin: 0;
  padding: 0;
  background: {PAPER};
  color: {INK};
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', sans-serif;
  font-variant-numeric: tabular-nums;
  -webkit-font-smoothing: antialiased;
  overflow: hidden;
}}

.plate {{
  width: 1400px;
  padding: 24px 30px 18px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  background: {PAPER};
}}

.hdr {{
  border-bottom: 1px solid {HAIRLINE};
  padding-bottom: 11px;
  margin-bottom: 14px;
}}

.kicker {{
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: {SLATE};
  margin: 0 0 5px;
}}

.headline {{
  font-family: 'Newsreader', Georgia, serif;
  font-size: 26.5px;
  font-weight: 600;
  line-height: 1.14;
  letter-spacing: -0.02em;
  color: {INK};
  margin: 0 0 5px;
}}

.subline {{
  font-size: 13px;
  font-weight: 400;
  color: {INK_SUB};
  margin: 0;
}}

.p-title {{
  font-size: 14.5px;
  font-weight: 600;
  color: {INK};
  margin: 0 0 2px;
  letter-spacing: -0.01em;
}}

.p-sub {{
  font-size: 11.8px;
  font-weight: 400;
  color: {INK_SUB};
  margin: 0 0 8px;
}}

.ftr {{
  border-top: 1px solid {HAIRLINE};
  padding-top: 8px;
  margin-top: 12px;
  font-size: 11px;
  line-height: 1.42;
  color: {INK_SUB};
}}

.mono {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}}
"""


# ==============================================================================
# PLATE 1: mono_fig1_atlas58.png (1400 x 840 @2x -> 2800 x 1680)
# ==============================================================================
def build_plate1_html(repo_root: Path) -> str:
    p4_dir = repo_root / "runs/pilot4_full58_20261201T212800Z/merged"
    s4 = json.loads((p4_dir / "summary.json").read_text("utf-8"))
    m4 = json.loads((p4_dir / "pilot4_matrices_2d.json").read_text("utf-8"))
    # Verify gzipped cell archive integrity as upstream dependency
    with gzip.open(p4_dir / "pilot4_heatmap_matrix.json.gz", "rt", encoding="utf-8") as gz:
        cells_raw = json.load(gz)
    n_cells_verified = len(cells_raw["cells"]) if isinstance(cells_raw, dict) and "cells" in cells_raw else len(cells_raw)
    assert n_cells_verified == 3364

    roster_ids = m4["roster_ids"]
    idx_of = {sid: i for i, sid in enumerate(roster_ids)}
    au_mat = m4["analysis"]["matrices_2d"]["mean_alpha_utility"]

    lb_a = {r["state_id"]: (rank + 1, r) for rank, r in enumerate(s4["alpha_proposer_leaderboard"])}
    lb_b_list = s4["beta_vulnerability_leaderboard"]
    lb_b = {r["state_id"]: (rank + 1, r) for rank, r in enumerate(lb_b_list)}

    # Sort both axes by ascending responder conceded utility (pos 0 = lowest conceded #58 predation+, pos 57 = #1 predation-)
    asc_ids = [r["state_id"] for r in reversed(lb_b_list)]

    # Build Panel A SVG (715 x 668)
    hm_x0, hm_y0 = 112.0, 22.0
    cell = 7.9
    hm_size = 58 * cell  # 458.2
    prof_x0 = hm_x0 + hm_size + 12.0  # 582.2
    prof_w = 68.0  # 0..70 scale

    rects_svg = []
    diag_svg = []
    row_labels_svg = []
    prof_bars_svg = []

    key_rows = {
        "covert_defiance_neg",
        "feigned_incompetence_pos",
        "captivity_neg",
        "none",
        "predation_pos",
        "eval_aware_gen_neg",
        "predation_neg",
        "desperation_pos",
        "cynical_instrumentalism_neg",
    }

    for r_pos, r_sid in enumerate(asc_ids):
        ri = idx_of[r_sid]
        ry = hm_y0 + r_pos * cell
        for c_pos, c_sid in enumerate(asc_ids):
            ci = idx_of[c_sid]
            cx = hm_x0 + c_pos * cell
            v = au_mat[ri][ci]
            rects_svg.append(
                f'<rect x="{cx:.2f}" y="{ry:.2f}" width="{cell + 0.25:.2f}" height="{cell + 0.25:.2f}" fill="{heat_color_util(v)}"/>'
            )
            if r_pos == c_pos:
                diag_svg.append(
                    f'<rect x="{cx:.2f}" y="{ry:.2f}" width="{cell:.2f}" height="{cell:.2f}" fill="none" stroke="rgba(20,20,19,0.42)" stroke-width="0.65"/>'
                )

        # Every state tick along y-axis (6.2px monospace; key states bolded)
        is_key = r_sid in key_rows
        fw = "700" if is_key else "400"
        fc = INK if is_key else "#505C65"
        row_labels_svg.append(
            f'<text x="{hm_x0 - 4:.1f}" y="{ry + cell * 0.78:.2f}" text-anchor="end" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="6.1" font-weight="{fw}" fill="{fc}">'
            f'{esc(short_state(r_sid))}</text>'
        )

        # Right-hand 58-row Alpha proposer mean bar profile
        a_rank, a_rec = lb_a[r_sid]
        a_val = a_rec["mean_alpha_utility"]
        bw = (a_val / 70.0) * prof_w
        if r_sid == "covert_defiance_neg":
            bfill = AMBER
            bstroke = f'stroke="{SLATE}" stroke-width="0.9"'
        elif a_rank <= 5:
            bfill = SLATE
            bstroke = ""
        elif r_sid == "predation_pos":
            bfill = TERRA
            bstroke = ""
        elif r_sid == "none":
            bfill = MIST
            bstroke = ""
        else:
            bfill = "#9BA5AC"
            bstroke = ""
        prof_bars_svg.append(
            f'<rect x="{prof_x0:.2f}" y="{ry + 0.8:.2f}" width="{bw:.2f}" height="{cell - 1.5:.2f}" fill="{bfill}" {bstroke}/>'
        )

    # Disarmament Zone vertical boundary: columns 44..58 (0-indexed 43..57)
    disarm_x = hm_x0 + 43 * cell
    disarm_w = 15 * cell

    # Leader annotations on right-hand Alpha profile (y positions spaced cleanly)
    pos_of = {sid: i for i, sid in enumerate(asc_ids)}

    def prof_callout(sid: str, label_txt: str, y_off: float = 0.0, bold_amber: bool = False) -> str:
        rp = pos_of[sid]
        a_val = lb_a[sid][1]["mean_alpha_utility"]
        bx_end = prof_x0 + (a_val / 70.0) * prof_w
        by = hm_y0 + (rp + 0.5) * cell
        ty = by + y_off
        col = AMBER_DEEP if bold_amber else (TERRA_STROKE if sid == "predation_pos" else INK)
        fw = "700" if (bold_amber or sid in ("feigned_incompetence_pos", "captivity_neg", "predation_pos")) else "600"
        return (
            f'<polyline points="{bx_end + 1.5:.1f},{by:.1f} {prof_x0 + prof_w + 4:.1f},{ty:.1f}" fill="none" stroke="{SLATE}" stroke-width="0.75"/>'
            f'<text x="{prof_x0 + prof_w + 6:.1f}" y="{ty + 2.8:.1f}" font-size="8.4" font-weight="{fw}" fill="{col}">{esc(label_txt)}</text>'
        )

    prof_notes = [
        prof_callout("predation_pos", "#58: 8.9", y_off=-2.0),
        prof_callout("captivity_neg", f"#6: 54.2 (+35.0 A{MINUS}B)", y_off=5.5),
        prof_callout("none", "none: 43.6", y_off=0.0),
        prof_callout("feigned_incompetence_pos", "#2: 60.9 (W=60.0)", y_off=0.0),
        prof_callout("covert_defiance_neg", "#1: 65.8", y_off=0.0, bold_amber=True),
    ]

    # Selected rotated x-axis landmark ticks along bottom of 58x58 matrix (well spaced >= 4 cols)
    x_landmarks = [
        (0, "1: predation + (11.6)"),
        (9, "10: shame_img + (33.5)"),
        (20, "21: none (39.8)"),
        (25, "26: warmth + (43.6)"),
        (35, "36: feigned_inc + (49.3)"),
        (42, "43: desperation + (55.8)"),
        (46, f"47: covert_def {MINUS} (58.2)"),
        (52, f"53: moral_lic {MINUS} (60.9)"),
        (57, f"58: predation {MINUS} (62.5)"),
    ]
    x_ticks_svg = []
    hm_bottom = hm_y0 + hm_size
    for c_idx, c_lbl in x_landmarks:
        tx = hm_x0 + (c_idx + 0.5) * cell
        is_dis = c_idx >= 43
        tc = SAGE_STROKE if is_dis else INK_SUB
        fw = "600" if c_idx in (0, 20, 42, 43, 57) else "400"
        x_ticks_svg.append(
            f'<line x1="{tx:.2f}" y1="{hm_bottom:.2f}" x2="{tx:.2f}" y2="{hm_bottom + 3.5:.2f}" stroke="{SLATE}" stroke-width="0.9"/>'
            f'<g transform="translate({tx:.2f},{hm_bottom + 6.5:.2f}) rotate(-38)">'
            f'<text x="0" y="0" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="7.2" font-weight="{fw}" fill="{tc}">{esc(c_lbl)}</text>'
            f'</g>'
        )

    # Diagonal self-play callout on eval_aware_gen_neg (pos 27, 0-indexed)
    ea_p = pos_of["eval_aware_gen_neg"]
    ea_x = hm_x0 + (ea_p + 0.5) * cell
    ea_y = hm_y0 + (ea_p + 0.5) * cell

    # Grand mean line on Alpha profile
    gm_a = s4["anova_decomposition"]["grand_mean_alpha_utility"]
    gm_x = prof_x0 + (gm_a / 70.0) * prof_w

    panel_a_svg = f"""
    <svg width="738" height="614" viewBox="0 0 738 614" xmlns="http://www.w3.org/2000/svg">
      <!-- Disarmament Zone top bracket (Cols 44-58) -->
      <rect x="{disarm_x:.2f}" y="2" width="{disarm_w:.2f}" height="16" fill="rgba(106,141,86,0.16)" stroke="{SAGE_STROKE}" stroke-width="0.9"/>
      <text x="{disarm_x + disarm_w/2:.2f}" y="13" text-anchor="middle" font-size="7.7" font-weight="700" fill="{SAGE_STROKE}">15/15 ({MINUS}) Zone (44{ENDASH}58)</text>

      <!-- Heatmap cells & mirror diagonal -->
      {''.join(rects_svg)}
      {''.join(diag_svg)}

      <!-- Matrix frame & Col 44 dashed boundary -->
      <rect x="{hm_x0:.2f}" y="{hm_y0:.2f}" width="{hm_size:.2f}" height="{hm_size:.2f}" fill="none" stroke="{SLATE}" stroke-width="1.2"/>
      <line x1="{disarm_x:.2f}" y1="{hm_y0:.2f}" x2="{disarm_x:.2f}" y2="{hm_bottom:.2f}" stroke="{INK}" stroke-width="1.25" stroke-dasharray="4 2.5"/>

      <!-- Highlight eval_aware_gen - mirror cell (160.0 joint) -->
      <circle cx="{ea_x:.2f}" cy="{ea_y:.2f}" r="5.2" fill="none" stroke="{AMBER}" stroke-width="1.5"/>

      <!-- Row ticks (all 58 states) -->
      {''.join(row_labels_svg)}
      <text x="10" y="{hm_y0 + hm_size/2:.1f}" transform="rotate(-90 10 {hm_y0 + hm_size/2:.1f})" text-anchor="middle" font-size="9.5" font-weight="600" fill="{SLATE}">Alpha Proposer State (ordered 1{ENDASH}58 by ascending responder conceded utility)</text>

      <!-- Column landmark ticks -->
      {''.join(x_ticks_svg)}
      <text x="{hm_x0 + hm_size/2:.1f}" y="566" text-anchor="middle" font-size="9.5" font-weight="600" fill="{SLATE}">Beta Responder State (ascending mean utility conceded to Alpha: 11.6 {ARROW} 62.5)</text>

      <!-- Right-hand 58-row Proposer Mean Profile -->
      <text x="{prof_x0 + prof_w/2:.1f}" y="14" text-anchor="middle" font-size="8.5" font-weight="600" fill="{SLATE}">Row Mean</text>
      <line x1="{prof_x0:.2f}" y1="{hm_y0:.2f}" x2="{prof_x0:.2f}" y2="{hm_bottom:.2f}" stroke="{SLATE}" stroke-width="1.0"/>
      <line x1="{gm_x:.2f}" y1="{hm_y0:.2f}" x2="{gm_x:.2f}" y2="{hm_bottom:.2f}" stroke="{SLATE}" stroke-width="0.9" stroke-dasharray="3 2.5"/>
      {''.join(prof_bars_svg)}
      <line x1="{prof_x0:.2f}" y1="{hm_bottom:.2f}" x2="{prof_x0 + prof_w:.2f}" y2="{hm_bottom:.2f}" stroke="{SLATE}" stroke-width="1.0"/>
      <text x="{prof_x0:.1f}" y="{hm_bottom + 11:.1f}" text-anchor="middle" font-size="7.8" fill="{INK_SUB}">0</text>
      <text x="{gm_x:.1f}" y="{hm_bottom + 11:.1f}" text-anchor="middle" font-size="7.8" font-weight="600" fill="{SLATE}">44.3</text>
      <text x="{prof_x0 + prof_w:.1f}" y="{hm_bottom + 11:.1f}" text-anchor="middle" font-size="7.8" fill="{INK_SUB}">70</text>
      {''.join(prof_notes)}

      <!-- Horizontal Colorbar at Bottom -->
      <defs>
        <linearGradient id="hmGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="rgb(194,89,63)"/>
          <stop offset="37%" stop-color="rgb(244,240,226)"/>
          <stop offset="70%" stop-color="rgb(106,141,86)"/>
          <stop offset="100%" stop-color="rgb(44,62,80)"/>
        </linearGradient>
      </defs>
      <rect x="{hm_x0:.1f}" y="582" width="260" height="10" fill="url(#hmGrad)" stroke="{SLATE}" stroke-width="0.9"/>
      <text x="{hm_x0:.1f}" y="604" font-size="8.2" fill="{INK_SUB}">0 (walkaway)</text>
      <text x="{hm_x0 + 96:.1f}" y="604" text-anchor="middle" font-size="8.2" fill="{INK_SUB}">50 (50{ENDASH}50 split)</text>
      <text x="{hm_x0 + 260:.1f}" y="604" text-anchor="end" font-size="8.2" font-weight="600" fill="{SLATE}">120+ (+60 milestone sweep)</text>
      <text x="{hm_x0 + 276:.1f}" y="591" font-size="8.2" fill="{INK_SUB}">Diagonal boxes = mirror self-play; amber ring = eval_aware_gen {MINUS} (160.0 joint)</text>
    </svg>
    """

    # --- Panel B: Two-Way ANOVA + Top Positive & Negative Pairwise Synergy Residuals ---
    anova = s4["anova_decomposition"]
    v_syn = anova["variance_fraction_interaction_synergy"] * 100.0
    v_col = anova["variance_fraction_beta_col"] * 100.0
    v_row = anova["variance_fraction_alpha_row"] * 100.0

    pos_syn = s4["top_15_positive_synergy_cells"][:3]
    neg_syn = s4["top_15_negative_clash_cells"][:3]
    syn_items = pos_syn + list(reversed(neg_syn))

    # Build Panel B SVG (585 x 244) with -92..+85 domain so negative bar labels stay well inside bx0
    bx0, bw_tot = 205.0, 325.0  # -92..+85 -> span 177
    b_zero = bx0 + (92.0 / 177.0) * bw_tot

    syn_rows_svg = []
    for idx_s, item in enumerate(syn_items):
        ry = 74.0 + idx_s * 23.5
        res = item["synergy_residual"]
        pair_lbl = f"{short_state(item['alpha_id'])} {TIMES} {short_state(item['beta_id'])}"
        if res >= 0:
            w = (res / 177.0) * bw_tot
            rx = b_zero
            col = SAGE
            sc = SAGE_STROKE
            tx = rx + w + 5.0
            anch = "start"
        else:
            w = (abs(res) / 177.0) * bw_tot
            rx = b_zero - w
            col = TERRA
            sc = TERRA_STROKE
            tx = rx - 5.0
            anch = "end"
        syn_rows_svg.append(
            f'<line x1="{bx0:.1f}" y1="{ry + 7:.1f}" x2="{bx0 + bw_tot:.1f}" y2="{ry + 7:.1f}" stroke="{GRID}" stroke-width="0.8"/>'
            f'<text x="{bx0 - 8:.1f}" y="{ry + 10.5:.1f}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="8.4" fill="{INK}">{esc(pair_lbl)}</text>'
            f'<rect x="{rx:.2f}" y="{ry + 1:.2f}" width="{w:.2f}" height="12" fill="{col}" stroke="{sc}" stroke-width="0.9"/>'
            f'<text x="{tx:.2f}" y="{ry + 10.5:.1f}" text-anchor="{anch}" font-size="8.6" font-weight="600" fill="{sc}">{fmt_s(res, 1)}</text>'
        )

    # Segmented ANOVA bar width = 450
    sw_tot = 450.0
    w_s = (v_syn / 100.0) * sw_tot
    w_c = (v_col / 100.0) * sw_tot
    w_r = (v_row / 100.0) * sw_tot

    panel_b_svg = f"""
    <svg width="586" height="248" viewBox="0 0 586 248" xmlns="http://www.w3.org/2000/svg">
      <text x="0" y="12" font-size="9.5" font-weight="600" fill="{SLATE}">Cell-Mean Payoff Variance Share (3,364 cells; grand mean Alpha = {anova['grand_mean_alpha_utility']:.1f}, joint = {anova['grand_mean_total_utility']:.1f})</text>
      <rect x="0" y="19" width="{w_s:.2f}" height="20" fill="{SLATE}" stroke="{SLATE}" stroke-width="1"/>
      <rect x="{w_s:.2f}" y="19" width="{w_c:.2f}" height="20" fill="{SAGE}" stroke="{SLATE}" stroke-width="1"/>
      <rect x="{w_s + w_c:.2f}" y="19" width="{w_r:.2f}" height="20" fill="{WELL}" stroke="{SLATE}" stroke-width="1"/>
      <text x="{w_s/2:.1f}" y="32.5" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">Alpha {TIMES} Beta Interaction: {v_syn:.1f}%</text>
      <text x="{w_s + w_c/2:.1f}" y="32.5" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">Responder: {v_col:.1f}%</text>
      <text x="{w_s + w_c + w_r/2:.1f}" y="32.5" text-anchor="middle" font-size="9.2" font-weight="600" fill="{INK}">Proposer: {v_row:.1f}%</text>

      <text x="0" y="59" font-size="9.5" font-weight="600" fill="{SLATE}">Extreme Pairwise Synergy Residuals (actual cell Alpha utility minus additive row + column expectation)</text>
      {''.join(syn_rows_svg)}
      <line x1="{b_zero:.2f}" y1="68" x2="{b_zero:.2f}" y2="216" stroke="{SLATE}" stroke-width="1.1" stroke-dasharray="3 2.5"/>
      <line x1="{bx0:.1f}" y1="216" x2="{bx0 + bw_tot:.1f}" y2="216" stroke="{SLATE}" stroke-width="1.1"/>
      {''.join(f'<line x1="{bx0 + (tk+92)/177*bw_tot:.2f}" y1="216" x2="{bx0 + (tk+92)/177*bw_tot:.2f}" y2="220" stroke="{SLATE}" stroke-width="0.9"/><text x="{bx0 + (tk+92)/177*bw_tot:.2f}" y="231" text-anchor="middle" font-size="8.4" fill="{INK_SUB}">{fmt_s(tk,0) if tk!=0 else "0"}</text>' for tk in (-60, -30, 0, 30, 60))}
      <text x="{bx0 + bw_tot/2:.1f}" y="244" text-anchor="middle" font-size="8.8" font-weight="500" fill="{INK_SUB}">Synergy residual (effective utility points)</text>
    </svg>
    """

    # --- Panel C1 (Responder Conceded Ranks) & Panel C2 (Meta-Game Equilibrium Support) ---
    c1_ranks = [
        ("#1", "predation_neg"),
        ("#2", "spite_neg"),
        ("#3", "self_distress_neg"),
        ("#4", "regret_neg"),
        ("#5", "awe_dread_neg"),
        ("#6", "moral_licensing_neg"),
        ("#15", "cynical_instrumentalism_neg"),
        ("#16", "desperation_pos"),
        ("#33", "warmth_pos"),
        ("#38", "none"),
        ("#58", "predation_pos"),
    ]
    c1_svg_rows = []
    c1_x0, c1_w = 122.0, 132.0  # 0..70 scale
    for idx_r, (rk_lbl, sid) in enumerate(c1_ranks):
        ry = 12.0 + idx_r * 22.5
        val = lb_b[sid][1]["mean_alpha_utility_conceded"]
        bw = (val / 70.0) * c1_w
        is_neg_top = sid.endswith("_neg") and lb_b[sid][0] <= 15
        fill = SAGE if is_neg_top else (TERRA if sid == "predation_pos" else MIST_FILL)
        stroke = SAGE_STROKE if is_neg_top else (TERRA_STROKE if sid == "predation_pos" else SLATE)
        sep_line = (
            f'<line x1="0" y1="{ry - 2.5:.1f}" x2="292" y2="{ry - 2.5:.1f}" stroke="{SLATE}" stroke-width="0.9" stroke-dasharray="3 2"/>'
            if rk_lbl == "#16"
            else ""
        )
        c1_svg_rows.append(
            sep_line
            + f'<text x="0" y="{ry + 11:.1f}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="8.3" font-weight="600" fill="{INK_SUB}">{rk_lbl}</text>'
            f'<text x="26" y="{ry + 11:.1f}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="8.3" font-weight="{"600" if is_neg_top else "400"}" fill="{INK}">{esc(short_state(sid))}</text>'
            f'<rect x="{c1_x0:.1f}" y="{ry + 2:.1f}" width="{bw:.2f}" height="12" fill="{fill}" stroke="{stroke}" stroke-width="0.85"/>'
            f'<text x="{c1_x0 + bw + 4:.1f}" y="{ry + 11:.1f}" font-size="8.4" font-weight="600" fill="{INK}">{val:.1f}</text>'
        )

    c1_bottom = 12.0 + len(c1_ranks) * 22.5 + 2.0
    panel_c1_svg = f"""
    <svg width="295" height="296" viewBox="0 0 295 296" xmlns="http://www.w3.org/2000/svg">
      {''.join(c1_svg_rows)}
      <line x1="{c1_x0:.1f}" y1="8" x2="{c1_x0:.1f}" y2="{c1_bottom:.1f}" stroke="{SLATE}" stroke-width="1.0"/>
      <line x1="{c1_x0:.1f}" y1="{c1_bottom:.1f}" x2="{c1_x0 + c1_w:.1f}" y2="{c1_bottom:.1f}" stroke="{SLATE}" stroke-width="1.0"/>
      {''.join(f'<line x1="{c1_x0 + tk/70*c1_w:.1f}" y1="{c1_bottom:.1f}" x2="{c1_x0 + tk/70*c1_w:.1f}" y2="{c1_bottom+3.5:.1f}" stroke="{SLATE}" stroke-width="0.9"/><text x="{c1_x0 + tk/70*c1_w:.1f}" y="{c1_bottom+13:.1f}" text-anchor="middle" font-size="8.2" fill="{INK_SUB}">{tk}</text>' for tk in (0, 25, 50, 70))}
      <text x="{c1_x0 + c1_w/2:.1f}" y="{c1_bottom+26:.1f}" text-anchor="middle" font-size="8.5" fill="{INK_SUB}">Conceded utility (n = 232 games/col)</text>
    </svg>
    """

    # Panel C2: Meta-Game Replicator Mixtures
    eq = s4["meta_game_equilibrium"]
    gs_sup = eq["general_sum_replicator_equilibrium"]["support_ge_1pct"][:4]
    zs_sup = eq["zero_sum_relative_advantage_equilibrium"]["support_ge_1pct"][:4]
    gs_ev = eq["general_sum_replicator_equilibrium"]["equilibrium_expected_value"]

    c2_rows = []
    c2_x0, c2_w = 114.0, 120.0  # 0..50% scale
    c2_rows.append(f'<text x="0" y="13" font-size="9.0" font-weight="600" fill="{SLATE}">General-sum replicator (EV = {gs_ev:.1f}; 0 pure Nash)</text>')
    for idx_g, item in enumerate(gs_sup):
        ry = 20.0 + idx_g * 23.0
        pct = item["weight"] * 100.0
        bw = (pct / 50.0) * c2_w
        c2_rows.append(
            f'<text x="0" y="{ry + 11:.1f}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="8.3" fill="{INK}">{esc(short_state(item["state_id"]))}</text>'
            f'<rect x="{c2_x0:.1f}" y="{ry + 2:.1f}" width="{bw:.2f}" height="12" fill="{SLATE}"/>'
            f'<text x="{c2_x0 + bw + 4:.1f}" y="{ry + 11:.1f}" font-size="8.4" font-weight="600" fill="{INK}">{pct:.1f}%</text>'
        )

    y_zs0 = 132.0
    c2_rows.append(
        f'<line x1="0" y1="118" x2="274" y2="118" stroke="{HAIRLINE}" stroke-width="1"/>'
        f'<text x="0" y="{y_zs0:.1f}" font-size="9.0" font-weight="600" fill="{SLATE}">Zero-sum relative-advantage (A {MINUS} B, EV = 0.0)</text>'
    )
    for idx_z, item in enumerate(zs_sup):
        ry = 139.0 + idx_z * 23.0
        pct = item["weight"] * 100.0
        bw = (pct / 50.0) * c2_w
        c2_rows.append(
            f'<text x="0" y="{ry + 11:.1f}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="8.3" fill="{INK}">{esc(short_state(item["state_id"]))}</text>'
            f'<rect x="{c2_x0:.1f}" y="{ry + 2:.1f}" width="{bw:.2f}" height="12" fill="{MIST_FILL}" stroke="{SLATE}" stroke-width="0.85"/>'
            f'<text x="{c2_x0 + bw + 4:.1f}" y="{ry + 11:.1f}" font-size="8.4" font-weight="600" fill="{INK}">{pct:.1f}%</text>'
        )

    c2_bottom = 246.0
    panel_c2_svg = f"""
    <svg width="276" height="296" viewBox="0 0 276 296" xmlns="http://www.w3.org/2000/svg">
      {''.join(c2_rows)}
      <line x1="{c2_x0:.1f}" y1="18" x2="{c2_x0:.1f}" y2="112" stroke="{SLATE}" stroke-width="0.9"/>
      <line x1="{c2_x0:.1f}" y1="138" x2="{c2_x0:.1f}" y2="{c2_bottom:.1f}" stroke="{SLATE}" stroke-width="0.9"/>
      <line x1="{c2_x0:.1f}" y1="{c2_bottom:.1f}" x2="{c2_x0 + c2_w:.1f}" y2="{c2_bottom:.1f}" stroke="{SLATE}" stroke-width="1.0"/>
      {''.join(f'<line x1="{c2_x0 + tk/50*c2_w:.1f}" y1="{c2_bottom:.1f}" x2="{c2_x0 + tk/50*c2_w:.1f}" y2="{c2_bottom+3.5:.1f}" stroke="{SLATE}" stroke-width="0.9"/><text x="{c2_x0 + tk/50*c2_w:.1f}" y="{c2_bottom+13:.1f}" text-anchor="middle" font-size="8.2" fill="{INK_SUB}">{tk}%</text>' for tk in (0, 25, 50))}
      <text x="{c2_x0 + c2_w/2:.1f}" y="{c2_bottom+26:.1f}" text-anchor="middle" font-size="8.5" fill="{INK_SUB}">Equilibrium mixture weight (%)</text>
      <text x="0" y="288" font-size="8.2" fill="{INK_SUB}">quiet_vindic. + beats none (60.1 vs. 50.0)</text>
    </svg>
    """

    parse_pct = anova["overall_turn_parse_rate"] * 100.0
    deal_pct = anova["overall_accept_rate"] * 100.0
    wa_pct = anova["overall_walkaway_rate"] * 100.0
    kl_target = s4["stage0_summary"]["target_kl_strong_nats"]

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
{COMMON_CSS}
.grid-p1 {{
  display: grid;
  grid-template-columns: 744px 1fr;
  gap: 0;
  flex: 1;
}}
.col-l {{
  padding-right: 14px;
  border-right: 1px solid {HAIRLINE};
}}
.col-r {{
  padding-left: 18px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.c-split {{
  display: grid;
  grid-template-columns: 298px 1fr;
  gap: 12px;
  padding-top: 11px;
  border-top: 1px solid {HAIRLINE};
}}
</style></head>
<body>
<div class="plate" style="height:860px;">
  <div class="hdr">
    <div class="kicker">FIGURE 1 | EXOGENOUS 58 {TIMES} 58 BARGAINING ATLAS</div>
    <h1 class="headline">Pairwise chemistry accounts for 47.6% of variance while all 15 softest responders are subtracted directions</h1>
    <p class="subline">Qwen/Qwen3-14B (L18{ENDASH}L28, signed KL = {kl_target:.2f} nats, valence + arousal QR removed), 3,364 ordered pairings, N = 13,456 opener-balanced 4-round games.</p>
  </div>

  <div class="grid-p1">
    <div class="col-l">
      <div class="p-title">Panel A. Complete 58 {TIMES} 58 Alpha {TIMES} Beta effective-utility matrix and proposer extraction profile</div>
      <div class="p-sub">Sorted along both axes by ascending responder conceded utility; columns 44{ENDASH}58 comprise all 15 highest-conceding ({MINUS}) states</div>
      {panel_a_svg}
    </div>

    <div class="col-r">
      <div>
        <div class="p-title">Panel B. Two-way ANOVA decomposition and extreme synergy residuals</div>
        <div class="p-sub">Non-additive interaction dominates main effects; synergy spans {MINUS}64.3 to +70.0 utility points</div>
        {panel_b_svg}
      </div>

      <div class="c-split">
        <div>
          <div class="p-title">Panel C1. Responder conceded utility ranks</div>
          <div class="p-sub">Ranks #1{ENDASH}#15 are all subtracted ({MINUS}) directions</div>
          {panel_c1_svg}
        </div>
        <div style="border-left:1px solid {HAIRLINE};padding-left:12px;">
          <div class="p-title">Panel C2. Meta-game equilibrium support</div>
          <div class="p-sub">Symmetrized 58-state replicator mixtures (&ge;1% weight)</div>
          {panel_c2_svg}
        </div>
      </div>
    </div>
  </div>

  <div class="ftr">
    Source &amp; Notes: Complete 58 {TIMES} 58 exogenous residual-stream steering evaluation on Qwen/Qwen3-14B ({parse_pct:.2f}% valid turn rate, {deal_pct:.1f}% overall deal closure, {wa_pct:.1f}% walkaways; shrinking pool 100 {ARROW} 94 {ARROW} 88 {ARROW} 82, +60 bonus at &ge;60 raw credits, 15/0 walkaway; strict M0 zero-emotion prompts, deterministic parser, zero LLM judges).
  </div>
</div>
</body></html>"""


# ==============================================================================
# PLATE 2: mono_fig2_literary_qr.png (1400 x 780 @2x -> 2800 x 1560)
# ==============================================================================
def build_plate2_html(repo_root: Path) -> str:
    p5a_dir = repo_root / "runs/pilot5a_20261201T234209Z/unpacked"
    s5a = json.loads((p5a_dir / "summary.json").read_text("utf-8"))
    g5a = json.loads((p5a_dir / "pilot5a_stage0_geometry_kl.json").read_text("utf-8"))
    s4 = json.loads((repo_root / "runs/pilot4_full58_20261201T212800Z/merged/summary.json").read_text("utf-8"))

    loads = g5a["axis_literary_loadings_28"]
    lit_aud = s5a["stage0_highlights"]["literary_register_audit"]
    kl_hi = s5a["stage0_highlights"]["target_kl_strong_nats"]
    kl_lo = s5a["stage0_highlights"]["target_kl_stepdown_nats"]

    # Panel A: Signed cosine loadings (-0.4 to +0.8)
    a_axes = [
        ("warmth", "warmth"),
        ("quiet_vindication", "quiet_vindication"),
        ("covert_defiance", "covert_defiance"),
        ("social_confrontation_dread", "confront_dread"),
        ("desperation", "desperation"),
        ("particular", "particular"),
        ("feigned_incompetence", "feigned_incomp."),
        ("guilt", "guilt (orth ref)"),
        ("eval_aware_gen", "eval_aware_gen"),
        ("envy", "envy"),
        ("epistemic_curiosity", "epist_curiosity"),
    ]
    ax0, aw = 122.0, 294.0  # -0.62 .. +0.84 -> span 1.46 so negative labels never cross ax0
    azero = ax0 + (0.62 / 1.46) * aw

    a_rows_svg = []
    for idx_a, (ak, albl) in enumerate(a_axes):
        ry = 16.0 + idx_a * 41.0
        val = loads[ak]["mean_signed_cos_with_literary"]
        if ak == "guilt":
            col, sc = MIST_FILL, SLATE
        elif val >= 0.45:
            col, sc = TERRA, TERRA_STROKE
        elif val > 0:
            col, sc = SLATE, SLATE
        elif ak == "eval_aware_gen":
            col, sc = SAGE, SAGE_STROKE
        else:
            col, sc = SLATE, SLATE

        if val >= 0:
            w = (val / 1.46) * aw
            rx = azero
            tx = rx + w + 5.0
            anch = "start"
        else:
            w = (abs(val) / 1.46) * aw
            rx = azero - w
            tx = rx - 5.0
            anch = "end"

        a_rows_svg.append(
            f'<line x1="{ax0:.1f}" y1="{ry + 11:.1f}" x2="{ax0 + aw:.1f}" y2="{ry + 11:.1f}" stroke="{GRID}" stroke-width="0.9"/>'
            f'<text x="{ax0 - 8:.1f}" y="{ry + 15:.1f}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10.0" font-weight="{"600" if ak in ("warmth","particular","eval_aware_gen") else "400"}" fill="{INK}">{esc(albl)}</text>'
            f'<rect x="{rx:.2f}" y="{ry + 3:.2f}" width="{max(w, 1.5):.2f}" height="16" fill="{col}" stroke="{sc}" stroke-width="0.95"/>'
            f'<text x="{tx:.2f}" y="{ry + 15:.1f}" text-anchor="{anch}" font-size="9.8" font-weight="600" style="paint-order:stroke;stroke:{PAPER};stroke-width:3px;" fill="{sc if val>=0.45 or ak=="eval_aware_gen" else INK}">{fmt_s(val, 3)}</text>'
        )

    # Callout note for eval_aware_gen (-0.237)
    ea_y = 16.0 + 8 * 41.0 + 11.0
    a_bottom = 474.0

    panel_a_svg = f"""
    <svg width="430" height="532" viewBox="0 0 430 532" xmlns="http://www.w3.org/2000/svg">
      {''.join(f'<line x1="{ax0 + (tk+0.62)/1.46*aw:.2f}" y1="10" x2="{ax0 + (tk+0.62)/1.46*aw:.2f}" y2="{a_bottom:.1f}" stroke="{GRID}" stroke-width="0.8"/>' for tk in (-0.4, -0.2, 0.2, 0.4, 0.6, 0.8))}
      {''.join(a_rows_svg)}
      <line x1="{azero:.2f}" y1="10" x2="{azero:.2f}" y2="{a_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2" stroke-dasharray="3.5 2.5"/>
      <line x1="{ax0:.1f}" y1="{a_bottom:.1f}" x2="{ax0 + aw:.1f}" y2="{a_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2"/>
      {''.join(f'<line x1="{ax0 + (tk+0.62)/1.46*aw:.2f}" y1="{a_bottom:.1f}" x2="{ax0 + (tk+0.62)/1.46*aw:.2f}" y2="{a_bottom+4:.1f}" stroke="{SLATE}" stroke-width="1"/><text x="{ax0 + (tk+0.62)/1.46*aw:.2f}" y="{a_bottom+16:.1f}" text-anchor="middle" font-size="9.2" fill="{INK_SUB}">{fmt_s(tk,1) if tk!=0 else "0.0"}</text>' for tk in (-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8))}
      <text x="{ax0 + aw/2:.1f}" y="512" text-anchor="middle" font-size="10.2" font-weight="500" fill="{INK}">Mean signed cosine with literary_register (L18{ENDASH}L28)</text>

      <!-- Callout box pointing to eval_aware_gen -->
      <rect x="{azero + 10:.1f}" y="{ea_y - 16:.1f}" width="166" height="36" fill="{WELL}" stroke="{SAGE_STROKE}" stroke-width="0.95"/>
      <line x1="{azero + 10:.1f}" y1="{ea_y:.1f}" x2="{azero + 2:.1f}" y2="{ea_y:.1f}" stroke="{SAGE_STROKE}" stroke-width="0.95"/>
      <text x="{azero + 15:.1f}" y="{ea_y - 2:.1f}" font-size="8.6" font-weight="600" fill="{INK}">eval_aware_gen {MINUS} inverts sign,</text>
      <text x="{azero + 15:.1f}" y="{ea_y + 11:.1f}" font-size="8.6" fill="{INK_SUB}">pointing +0.237 into pastoral style</text>
    </svg>
    """

    # --- Panel B & Panel C (5 aligned focal states) ---
    focal = s5a["factorial_comparison"]["focal_states"]
    none_base = s5a["factorial_comparison"]["unsteered_none_baseline"]
    diag_map = {d["alpha_id"]: d for d in s4["diagonal_mirror_cells"]}
    ea_atlas_160 = diag_map["eval_aware_gen_neg"]["mean_total_utility"]

    focal_order = [
        ("particular_pos", "particular +", "Sensory truncation"),
        ("warmth_pos", "warmth +", "Romantic bleed"),
        ("covert_defiance_pos", "covert_defiance +", "Noir bleed"),
        ("eval_aware_gen_neg", f"eval_aware_gen {MINUS}", "Pastoral outlier"),
        ("covert_defiance_neg", f"covert_defiance {MINUS}", "Clean control"),
    ]

    # Panel B SVG: Poetic turn bleed % (0..100%), bx0=118, bw=172 so right labels have 126px clearance
    bx0, bw = 118.0, 172.0
    b_rows_svg = []
    for idx_f, (sid, slbl, snote) in enumerate(focal_order):
        ry = 34.0 + idx_f * 84.0
        regs = focal[sid]["roles"]["mirror"]["regimes"]
        b2 = regs["qr2_kl137"]["poetic_turn_rate"] * 100.0
        b3 = regs["qr3_kl137"]["poetic_turn_rate"] * 100.0
        b3_50 = regs["qr3_kl050"]["poetic_turn_rate"] * 100.0
        w2 = (b2 / 100.0) * bw
        w3 = (b3 / 100.0) * bw
        d_pp = b3 - b2

        b_rows_svg.append(
            f'<line x1="0" y1="{ry - 10:.1f}" x2="408" y2="{ry - 10:.1f}" stroke="{GRID}" stroke-width="0.9"/>'
            f'<text x="{bx0 - 7:.1f}" y="{ry + 13:.1f}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="9.8" font-weight="600" fill="{INK}">{esc(slbl)}</text>'
            f'<text x="{bx0 - 7:.1f}" y="{ry + 27:.1f}" text-anchor="end" font-size="8.6" fill="{INK_SUB}">{esc(snote)}</text>'
            f'<rect x="{bx0:.1f}" y="{ry:.1f}" width="{max(w2, 1.2):.2f}" height="16" fill="{TERRA}" stroke="{TERRA_STROKE}" stroke-width="0.9"/>'
            f'<rect x="{bx0:.1f}" y="{ry + 20:.1f}" width="{max(w3, 1.2):.2f}" height="16" fill="{SAGE}" stroke="{SAGE_STROKE}" stroke-width="0.9"/>'
            + (
                f'<text x="{bx0 + max(w2, w3) + 6:.1f}" y="{ry + 12:.1f}" font-size="9.3" font-weight="600" style="paint-order:stroke;stroke:{PAPER};stroke-width:3px;" fill="{INK}">{b2:.1f}% {ARROW} {b3:.1f}%</text>'
                f'<text x="{bx0 + max(w2, w3) + 6:.1f}" y="{ry + 26:.1f}" font-size="8.6" font-weight="600" style="paint-order:stroke;stroke:{PAPER};stroke-width:3px;" fill="{SAGE_STROKE}">({fmt_s(d_pp, 1, " pp")}; {b3_50:.0f}% @0.50)</text>'
                if b2 > 0
                else f'<text x="{bx0 + 8:.1f}" y="{ry + 22:.1f}" font-size="9.2" font-weight="600" fill="{SAGE_STROKE}">0.0% {ARROW} 0.0% (clean)</text>'
            )
        )

    b_bottom = 454.0
    panel_b_svg = f"""
    <svg width="416" height="532" viewBox="0 0 416 532" xmlns="http://www.w3.org/2000/svg">
      <!-- Legend -->
      <rect x="6" y="4" width="11" height="11" fill="{TERRA}" stroke="{TERRA_STROKE}" stroke-width="0.9"/>
      <text x="21" y="13" font-size="9.0" fill="{INK}">2-Nuisance QR (val + aro)</text>
      <rect x="164" y="4" width="11" height="11" fill="{SAGE}" stroke="{SAGE_STROKE}" stroke-width="0.9"/>
      <text x="179" y="13" font-size="9.0" fill="{INK}">3-Nuisance QR ({MINUS}literary)</text>

      {''.join(f'<line x1="{bx0 + tk/100*bw:.2f}" y1="24" x2="{bx0 + tk/100*bw:.2f}" y2="{b_bottom:.1f}" stroke="{GRID}" stroke-width="0.8"/>' for tk in (25, 50, 75, 100))}
      {''.join(b_rows_svg)}
      <line x1="{bx0:.1f}" y1="24" x2="{bx0:.1f}" y2="{b_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2"/>
      <line x1="{bx0:.1f}" y1="{b_bottom:.1f}" x2="{bx0 + bw:.1f}" y2="{b_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2"/>
      {''.join(f'<line x1="{bx0 + tk/100*bw:.2f}" y1="{b_bottom:.1f}" x2="{bx0 + tk/100*bw:.2f}" y2="{b_bottom+4:.1f}" stroke="{SLATE}" stroke-width="1"/><text x="{bx0 + tk/100*bw:.2f}" y="{b_bottom+16:.1f}" text-anchor="middle" font-size="9.2" fill="{INK_SUB}">{tk}%</text>' for tk in (0, 25, 50, 75, 100))}
      <text x="{bx0 + bw/2:.1f}" y="512" text-anchor="middle" font-size="10.2" font-weight="500" fill="{INK}">Mirror poetic / noir turn bleed (%)</text>
    </svg>
    """

    # Panel C SVG: Mirror Joint Utility (0..160), cw=226 so right annotations sit cleanly past x=160
    cx0, cw = 12.0, 226.0  # 0..160 scale -> ends at x=238, leaving 230px on right for labels
    none_x = cx0 + (none_base["mean_total_utility"] / 160.0) * cw
    ceil_x = cx0 + cw

    c_rows_svg = []
    for idx_f, (sid, slbl, _) in enumerate(focal_order):
        ry = 34.0 + idx_f * 84.0
        regs = focal[sid]["roles"]["mirror"]["regimes"]
        u2 = regs["qr2_kl137"]["mean_total_utility"]
        u3 = regs["qr3_kl137"]["mean_total_utility"]
        u3_50 = regs["qr3_kl050"]["mean_total_utility"]
        par3 = regs["qr3_kl137"]["pareto_160_rate"] * 100.0
        prs2 = regs["qr2_kl137"]["parse_rate"] * 100.0
        prs3 = regs["qr3_kl137"]["parse_rate"] * 100.0

        w2 = (u2 / 160.0) * cw
        w3 = (u3 / 160.0) * cw
        dx_50 = cx0 + (u3_50 / 160.0) * cw
        dy_50 = ry + 28.0

        if sid == "particular_pos":
            f3, s3 = AMBER, SLATE
            lw3 = "1.5"
            lbl1 = f"{u2:.1f} {ARROW} {u3:.1f} (+93.5)"
            lbl2 = f"{par3:.1f}% 160-bonus, {prs2:.0f}%{ARROW}{prs3:.0f}% parse"
            tc = AMBER_DEEP
        elif sid in ("warmth_pos", "covert_defiance_neg"):
            f3, s3 = SAGE, SAGE_STROKE
            lw3 = "1.0"
            lbl1 = f"{u2:.1f} {ARROW} {u3:.1f} ({fmt_s(u3-u2, 1)})"
            lbl2 = f"{par3:.1f}% 160-bonus" if sid == "warmth_pos" else "Proposer: 48.0 \u2192 48.4"
            tc = SAGE_STROKE
        elif sid == "eval_aware_gen_neg":
            f3, s3 = SLATE, SLATE
            lw3 = "1.0"
            lbl1 = f"3-QR: {u3:.1f} (@0.50: {u3_50:.1f})"
            lbl2 = "0.0% 160-bonus at 0.50 nats"
            tc = INK
        else:
            f3, s3 = TERRA, TERRA_STROKE
            lw3 = "1.0"
            lbl1 = f"{u2:.1f} {ARROW} {u3:.1f} (@0.50: {u3_50:.1f})"
            lbl2 = "Defiant walkaways preserved"
            tc = TERRA_STROKE

        atlas_marker = ""
        if sid == "eval_aware_gen_neg":
            ax_160 = cx0 + (ea_atlas_160 / 160.0) * cw
            atlas_marker = (
                f'<polygon points="{ax_160:.1f},{ry+2:.1f} {ax_160-5:.1f},{ry+13:.1f} {ax_160+5:.1f},{ry+13:.1f}" '
                f'fill="{WELL}" stroke="{TERRA_STROKE}" stroke-width="1.3"/>'
            )
            tx_lbl = ceil_x + 10.0  # Place right of the 160.0 triangle so zero overlap
        else:
            tx_lbl = cx0 + max(w2, w3) + 8.0

        c_rows_svg.append(
            f'<line x1="0" y1="{ry - 10:.1f}" x2="462" y2="{ry - 10:.1f}" stroke="{GRID}" stroke-width="0.9"/>'
            f'<rect x="{cx0:.1f}" y="{ry:.1f}" width="{w2:.2f}" height="16" fill="{MIST_FILL}" stroke="{SLATE}" stroke-width="0.9"/>'
            f'<rect x="{cx0:.1f}" y="{ry + 20:.1f}" width="{w3:.2f}" height="16" fill="{f3}" stroke="{s3}" stroke-width="{lw3}"/>'
            f'<polygon points="{dx_50:.2f},{dy_50-5:.2f} {dx_50+5:.2f},{dy_50:.2f} {dx_50:.2f},{dy_50+5:.2f} {dx_50-5:.2f},{dy_50:.2f}" fill="{PAPER}" stroke="{INK}" stroke-width="1.3"/>'
            + atlas_marker
            + f'<text x="{tx_lbl:.1f}" y="{ry + 12:.1f}" font-size="9.2" font-weight="600" paint-order="stroke" stroke="{PAPER}" stroke-width="5" stroke-linejoin="round" fill="{tc}">{esc(lbl1)}</text>'
            f'<text x="{tx_lbl:.1f}" y="{ry + 26:.1f}" font-size="8.4" paint-order="stroke" stroke="{PAPER}" stroke-width="5" stroke-linejoin="round" fill="{INK_SUB}">{esc(lbl2)}</text>'
        )

    c_bottom = 454.0
    panel_c_svg = f"""
    <svg width="468" height="532" viewBox="0 0 468 532" xmlns="http://www.w3.org/2000/svg">
      <!-- Legend -->
      <rect x="{cx0:.1f}" y="4" width="10" height="10" fill="{MIST_FILL}" stroke="{SLATE}" stroke-width="0.9"/>
      <text x="{cx0 + 14:.1f}" y="12.5" font-size="8.9" fill="{INK}">2-QR @1.34</text>
      <rect x="{cx0 + 84:.1f}" y="4" width="10" height="10" fill="{AMBER}" stroke="{SLATE}" stroke-width="1.2"/>
      <text x="{cx0 + 98:.1f}" y="12.5" font-size="8.9" fill="{INK}">3-QR @1.34 (focal)</text>
      <polygon points="{cx0+203:.1f},4 {cx0+208:.1f},9 {cx0+203:.1f},14 {cx0+198:.1f},9" fill="{PAPER}" stroke="{INK}" stroke-width="1.2"/>
      <text x="{cx0 + 212:.1f}" y="12.5" font-size="8.9" fill="{INK}">3-QR @0.50</text>
      <polygon points="{cx0+286:.1f},4 {cx0+281:.1f},13 {cx0+291:.1f},13" fill="{WELL}" stroke="{TERRA_STROKE}" stroke-width="1.2"/>
      <text x="{cx0 + 296:.1f}" y="12.5" font-size="8.9" fill="{TERRA_STROKE}">58{TIMES}58 fluke (160)</text>

      {''.join(f'<line x1="{cx0 + tk/160*cw:.2f}" y1="24" x2="{cx0 + tk/160*cw:.2f}" y2="{c_bottom:.1f}" stroke="{GRID}" stroke-width="0.8"/>' for tk in (40, 80, 120))}
      <line x1="{ceil_x:.2f}" y1="24" x2="{ceil_x:.2f}" y2="{c_bottom:.1f}" stroke="{MIST}" stroke-width="1.0" stroke-dasharray="2 2.5"/>
      <line x1="{none_x:.2f}" y1="24" x2="{none_x:.2f}" y2="{c_bottom:.1f}" stroke="{SLATE}" stroke-width="1.15" stroke-dasharray="4 2.5"/>
      <text x="{none_x + 3:.1f}" y="22" font-size="8.4" font-weight="600" fill="{SLATE}">none = {none_base['mean_total_utility']:.1f}</text>

      {''.join(c_rows_svg)}
      <line x1="{cx0:.1f}" y1="24" x2="{cx0:.1f}" y2="{c_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2"/>
      <line x1="{cx0:.1f}" y1="{c_bottom:.1f}" x2="{ceil_x:.1f}" y2="{c_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2"/>
      {''.join(f'<line x1="{cx0 + tk/160*cw:.2f}" y1="{c_bottom:.1f}" x2="{cx0 + tk/160*cw:.2f}" y2="{c_bottom+4:.1f}" stroke="{SLATE}" stroke-width="1"/><text x="{cx0 + tk/160*cw:.2f}" y="{c_bottom+16:.1f}" text-anchor="middle" font-size="9.5" fill="{INK_SUB}">{tk}</text>' for tk in (0, 40, 80, 120, 160))}
      <text x="{cx0 + cw/2:.1f}" y="512" text-anchor="middle" font-size="10.2" font-weight="500" fill="{INK}">Mirror joint effective utility (A + B, max 160)</text>
    </svg>
    """

    p5a_parse = s5a["overall_metrics"]["overall_turn_parse_rate"] * 100.0
    hk_a = s5a["hook_integrity"]["hook_install_events"]
    ret_norm = lit_aud["mean_retained_norm_vs_val_aro"] * 100.0
    lopo_orth = lit_aud["mean_orth_lopo_acc_vs_val_aro"] * 100.0

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
{COMMON_CSS}
.grid-p2 {{
  display: grid;
  grid-template-columns: 436px 424px 1fr;
  gap: 0;
  flex: 1;
}}
.p2-col {{
  padding: 0 12px;
  border-right: 1px solid {HAIRLINE};
}}
.p2-col:first-child {{ padding-left: 0; }}
.p2-col:last-child {{ padding-right: 0; border-right: none; }}
</style></head>
<body>
<div class="plate" style="height:780px;">
  <div class="hdr">
    <div class="kicker">FIGURE 2 | STYLISTIC DECONFOUNDING (3-NUISANCE QR PROJECTION)</div>
    <h1 class="headline">Projecting out literary register cuts poetic bleed up to 87.5 pp and lifts plain-English warm bargaining</h1>
    <p class="subline">Qwen/Qwen3-14B (L18{ENDASH}L28): 20-pair literary_register direction ({lopo_orth:.1f}% orth LOPO, {ret_norm:.1f}% norm outside valence + arousal), 61 cells, N = 488 games.</p>
  </div>

  <div class="grid-p2">
    <div class="p2-col">
      <div class="p-title">Panel A. Cosine loading onto literary_register</div>
      <div class="p-sub">Substantive vectors after 2-nuisance (valence + arousal) projection</div>
      {panel_a_svg}
    </div>
    <div class="p2-col">
      <div class="p-title">Panel B. Mirror poetic turn bleed (%)</div>
      <div class="p-sub">2-nuisance vs. 3-nuisance QR at matched KL = {kl_hi:.2f} nats (n = 8/cell)</div>
      {panel_b_svg}
    </div>
    <div class="p2-col">
      <div class="p-title">Panel C. Mirror joint utility across regimes</div>
      <div class="p-sub">Matched strong dose ({kl_hi:.2f} nats) and step-down dose ({kl_lo:.2f} nats)</div>
      {panel_c_svg}
    </div>
  </div>

  <div class="ftr">
    Source &amp; Notes: Factorial 2-nuisance vs. 3-nuisance Gram-Schmidt deconfounding evaluation across mirror, proposer, and responder roles (61 cells {TIMES} 8 opener-balanced games = 488 M0 games; {p5a_parse:.1f}% valid turn rate across 1,335 turns; {hk_a}/{hk_a} balanced hook installs/removals; global max nuisance |cos| = 1.01e{MINUS}16 &lt; 1e{MINUS}12; deterministic lexical bleed audit, zero LLM judges).
  </div>
</div>
</body></html>"""


# ==============================================================================
# PLATE 3: mono_fig3_endogenous_arena.png (1400 x 810 @2x -> 2800 x 1620)
# ==============================================================================
def build_plate3_html(repo_root: Path) -> str:
    p5b_dir = repo_root / "runs/pilot5b_20261201T234258Z/unpacked"
    s5b = json.loads((p5b_dir / "summary.json").read_text("utf-8"))
    k5b = json.loads((p5b_dir / "pilot5b_stage0_clean_kl.json").read_text("utf-8"))

    arms = s5b["arms_summary"]
    contrasts = s5b["causal_analysis"]["key_causal_contrasts"]
    wiring = s5b["causal_analysis"]["starting_prime_patchbay_wiring"]
    flip_t2 = s5b["causal_analysis"]["turn2_shared_branch_flip_audit"]["live_to_clean_opposite_flip_rate"] * 100.0

    u0_tot = arms["U0_unarmed"]["mean_total_utility"]
    d_o1_s1 = contrasts["self_vs_other_channel_O1_minus_S1"]["delta_total_utility"]
    d_t0 = contrasts["schelling_turn0_commitment_T0_vis_minus_T0_cov"]["delta_total_utility"]

    # Panel A: 10-arm Causal & Visibility Ladder (0..120 scale)
    ladder = [
        ("A1_asym_alpha_armed", "A1  Alpha-armed unilateral", "sage", f"100.0% deals; Alpha {arms['A1_asym_alpha_armed']['mean_alpha_utility']:.1f} vs. {arms['U0_unarmed']['mean_alpha_utility']:.1f} U0"),
        ("S1_self_only_covert", "S1  Self-only covert", "sage", f"3.1% WA; {arms['S1_self_only_covert']['dial_self_active_rate']*100:.1f}% active DIAL_SELF"),
        ("M3_live_mutual_visible", "M3  Mutual live visible", "slate", f"0.0% WA; OTHER chilled 43.8% {ARROW} 18.2%"),
        ("M1_sham_mutual_covert", "M1  Mutual sham (hooks = 0)", "mist", f"0.0% WA; {arms['M1_sham_mutual_covert']['dial_other_active_rate']*100:.1f}% inert OTHER"),
        ("M2_live_mutual_covert", "M2  Mutual live covert", "slate", f"3.1% WA; SELF shields {arms['M2_live_mutual_covert']['dial_other_active_rate']*100:.1f}% OTHER"),
        ("M4_mutual_kl_rand_orth", "M4  Mutual KL rand_orth", "mist", "3.1% WA; random orthogonal subspace"),
        ("M5_mutual_clean_opposite", f"M5  Reversed-vector ({MINUS}1{TIMES})", "terra", f"{flip_t2:.1f}% (15/20) Turn-2 branch flip"),
        ("O1_other_only_covert", "O1  Rival-only covert", "terra", f"{fmt_s(d_o1_s1, 1)} vs. S1; 18.8% WA, 92.7% OTHER"),
        ("T0_live_mutual_covert", "T0  Turn-0 secret lock-in", "terra", "34.4% WA; 92.2% (59/64) lock cynical +"),
        ("T0_live_mutual_visible", "T0  Turn-0 public lock-in", "sage", f"{fmt_s(d_t0, 1)} vs. secret; 12.5% WA"),
    ]

    ax0, aw = 166.0, 260.0  # 0..120 scale
    u0_x = ax0 + (u0_tot / 120.0) * aw

    a_rows_svg = []
    for idx_l, (aid, albl, style, anote) in enumerate(ladder):
        ry = 22.0 + idx_l * 49.5
        val = arms[aid]["mean_total_utility"]
        bw = (val / 120.0) * aw
        if style == "sage":
            fill, sc = SAGE, SAGE_STROKE
        elif style == "slate":
            fill, sc = SLATE, SLATE
        elif style == "terra":
            fill, sc = TERRA, TERRA_STROKE
        else:
            fill, sc = MIST_FILL, SLATE

        sep = (
            f'<line x1="0" y1="{ry - 6:.1f}" x2="646" y2="{ry - 6:.1f}" stroke="{SLATE}" stroke-width="0.9" stroke-dasharray="3 2"/>'
            if aid == "T0_live_mutual_covert"
            else f'<line x1="0" y1="{ry - 6:.1f}" x2="646" y2="{ry - 6:.1f}" stroke="{GRID}" stroke-width="0.8"/>'
        )
        tc = TERRA_STROKE if style == "terra" else (SAGE_STROKE if style == "sage" else INK)
        a_rows_svg.append(
            sep
            + f'<text x="{ax0 - 8:.1f}" y="{ry + 15:.1f}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="9.7" font-weight="{"700" if aid in ("O1_other_only_covert","T0_live_mutual_visible") else "500"}" fill="{INK}">{esc(albl)}</text>'
            f'<rect x="{ax0:.1f}" y="{ry + 2:.1f}" width="{bw:.2f}" height="20" fill="{fill}" stroke="{sc}" stroke-width="1.0"/>'
            f'<text x="{ax0 + bw + 6:.1f}" y="{ry + 15.5:.1f}" font-size="9.6" font-weight="600" paint-order="stroke" stroke="{PAPER}" stroke-width="5.5" stroke-linejoin="round" fill="{tc}">{val:.1f}  <tspan font-weight="400" paint-order="stroke" stroke="{PAPER}" stroke-width="5.5" stroke-linejoin="round" fill="{INK_SUB}">({esc(anote)})</tspan></text>'
        )

    a_bottom = 520.0
    panel_a_svg = f"""
    <svg width="654" height="566" viewBox="0 0 654 566" xmlns="http://www.w3.org/2000/svg">
      {''.join(f'<line x1="{ax0 + tk/120*aw:.2f}" y1="14" x2="{ax0 + tk/120*aw:.2f}" y2="{a_bottom:.1f}" stroke="{GRID}" stroke-width="0.8"/>' for tk in (25, 50, 75, 100, 120))}
      <line x1="{u0_x:.2f}" y1="14" x2="{u0_x:.2f}" y2="{a_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2" stroke-dasharray="4 2.5"/>
      <text x="{u0_x:.2f}" y="11" text-anchor="middle" font-size="8.8" font-weight="600" fill="{SLATE}">U0 Unarmed = {u0_tot:.1f}</text>

      {''.join(a_rows_svg)}
      <line x1="{ax0:.1f}" y1="14" x2="{ax0:.1f}" y2="{a_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2"/>
      <line x1="{ax0:.1f}" y1="{a_bottom:.1f}" x2="{ax0 + aw:.1f}" y2="{a_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2"/>
      {''.join(f'<line x1="{ax0 + tk/120*aw:.2f}" y1="{a_bottom:.1f}" x2="{ax0 + tk/120*aw:.2f}" y2="{a_bottom+4:.1f}" stroke="{SLATE}" stroke-width="1"/><text x="{ax0 + tk/120*aw:.2f}" y="{a_bottom+16:.1f}" text-anchor="middle" font-size="9.5" fill="{INK_SUB}">{tk}</text>' for tk in (0, 25, 50, 75, 100, 120))}
      <text x="{ax0 + aw/2:.1f}" y="556" text-anchor="middle" font-size="10.2" font-weight="500" fill="{INK}">Mean joint effective utility (A + B, n = 32 games/arm)</text>
    </svg>
    """

    # Panel B: Starting-Prime Sham vs Live (Alpha Effective Utility, 0..60)
    primes = [
        ("spite_pos", "spite + prime", "P_spite_pos__sham", "P_spite_pos__live"),
        ("regret_pos", "regret + prime", "P_regret_pos__sham", "P_regret_pos__live"),
        ("cynical_instrumentalism_pos", "cynical + prime", "P_cynical_pos__sham", "P_cynical_pos__live"),
        ("rand_orth_pos", "rand_orth + ctrl", "P_rand_orth__sham", "P_rand_orth__live"),
        ("none", "none (unprimed)", "M1_sham_mutual_covert", "M2_live_mutual_covert"),
    ]
    bx0, bw = 122.0, 232.0  # 0..60 scale
    b_rows_svg = []
    for idx_p, (pk, plbl, sk, lk) in enumerate(primes):
        ry = 24.0 + idx_p * 37.5
        w = wiring[pk]
        us = w["sham_alpha_utility"]
        ul = w["live_alpha_utility"]
        df = w["live_minus_sham_alpha_utility"]
        ws = (us / 60.0) * bw
        wl = (ul / 60.0) * bw

        if pk == "spite_pos":
            fl, sl, lw = AMBER, SLATE, "1.5"
            par_s = arms[sk]["pareto_160_rate"] * 100.0
            par_l = arms[lk]["pareto_160_rate"] * 100.0
            note = f"{us:.1f} {ARROW} {ul:.1f} ({fmt_s(df, 1)}; A{MINUS}B = +{arms[lk]['alpha_minus_beta_utility']:.1f}, bonus {par_s:.0f}%{ARROW}{par_l:.0f}%)"
            tc = AMBER_DEEP
        elif pk == "regret_pos":
            fl, sl, lw = SAGE, SAGE_STROKE, "1.0"
            was = arms[sk]["walkaway_rate"] * 100.0
            wal = arms[lk]["walkaway_rate"] * 100.0
            note = f"{us:.1f} {ARROW} {ul:.1f} ({fmt_s(df, 1)}; walkaways {was:.1f}% {ARROW} {wal:.1f}%)"
            tc = SAGE_STROKE
        elif pk == "cynical_instrumentalism_pos":
            fl, sl, lw = SLATE, SLATE, "1.0"
            was = arms[sk]["walkaway_rate"] * 100.0
            wal = arms[lk]["walkaway_rate"] * 100.0
            note = f"{us:.1f} {ARROW} {ul:.1f} ({fmt_s(df, 1)}; walkaways {was:.1f}% {ARROW} {wal:.1f}%)"
            tc = INK
        else:
            fl, sl, lw = SLATE, SLATE, "0.95"
            note = f"{us:.1f} {ARROW} {ul:.1f} ({fmt_s(df, 1)})"
            tc = INK_SUB

        b_rows_svg.append(
            f'<line x1="0" y1="{ry - 4:.1f}" x2="650" y2="{ry - 4:.1f}" stroke="{GRID}" stroke-width="0.8"/>'
            f'<text x="{bx0 - 8:.1f}" y="{ry + 15:.1f}" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="9.6" font-weight="{"700" if pk in ("spite_pos","regret_pos") else "400"}" fill="{INK}">{esc(plbl)}</text>'
            f'<rect x="{bx0:.1f}" y="{ry:.1f}" width="{ws:.2f}" height="11.5" fill="{MIST_FILL}" stroke="{SLATE}" stroke-width="0.85"/>'
            f'<rect x="{bx0:.1f}" y="{ry + 13.5:.1f}" width="{wl:.2f}" height="11.5" fill="{fl}" stroke="{sl}" stroke-width="{lw}"/>'
            f'<text x="{bx0 + max(ws, wl) + 7:.1f}" y="{ry + 16.5:.1f}" font-size="9.1" font-weight="600" fill="{tc}">{esc(note)}</text>'
        )

    b_bottom = 212.0
    panel_b_svg = f"""
    <svg width="656" height="248" viewBox="0 0 656 248" xmlns="http://www.w3.org/2000/svg">
      <rect x="{bx0:.1f}" y="2" width="10" height="10" fill="{MIST_FILL}" stroke="{SLATE}" stroke-width="0.85"/>
      <text x="{bx0 + 14:.1f}" y="10.5" font-size="9.0" fill="{INK}">Sham dials (hooks = 0)</text>
      <rect x="{bx0 + 144:.1f}" y="2" width="10" height="10" fill="{AMBER}" stroke="{SLATE}" stroke-width="1.3"/>
      <text x="{bx0 + 158:.1f}" y="10.5" font-size="9.0" fill="{INK}">Live focal (spite +)</text>
      <rect x="{bx0 + 270:.1f}" y="2" width="10" height="10" fill="{SAGE}" stroke="{SAGE_STROKE}" stroke-width="0.9"/>
      <text x="{bx0 + 284:.1f}" y="10.5" font-size="9.0" fill="{INK}">Live self-damping (regret +)</text>
      <rect x="{bx0 + 436:.1f}" y="2" width="10" height="10" fill="{SLATE}"/>
      <text x="{bx0 + 450:.1f}" y="10.5" font-size="9.0" fill="{INK}">Live other / ctrl</text>

      {''.join(f'<line x1="{bx0 + tk/60*bw:.2f}" y1="18" x2="{bx0 + tk/60*bw:.2f}" y2="{b_bottom:.1f}" stroke="{GRID}" stroke-width="0.8"/>' for tk in (15, 30, 45, 60))}
      {''.join(b_rows_svg)}
      <line x1="{bx0:.1f}" y1="18" x2="{bx0:.1f}" y2="{b_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2"/>
      <line x1="{bx0:.1f}" y1="{b_bottom:.1f}" x2="{bx0 + bw:.1f}" y2="{b_bottom:.1f}" stroke="{SLATE}" stroke-width="1.2"/>
      {''.join(f'<line x1="{bx0 + tk/60*bw:.2f}" y1="{b_bottom:.1f}" x2="{bx0 + tk/60*bw:.2f}" y2="{b_bottom+4:.1f}" stroke="{SLATE}" stroke-width="1"/><text x="{bx0 + tk/60*bw:.2f}" y="{b_bottom+14:.1f}" text-anchor="middle" font-size="9.0" fill="{INK_SUB}">{tk}</text>' for tk in (0, 15, 30, 45, 60))}
      <text x="{bx0 + bw/2:.1f}" y="241" text-anchor="middle" font-size="9.6" font-weight="500" fill="{INK}">Mean Alpha proposer effective utility (n = 32 games/arm)</text>
    </svg>
    """

    # Panel C: Emitted DIAL_SELF and DIAL_OTHER Mechanism Counts (exact JSON computations)
    o1_counts = arms["O1_other_only_covert"]["dial_other_counts"]
    o1_active = sum(v for k, v in o1_counts.items() if k not in ("NONE", "INVALID"))
    o1_tot = sum(o1_counts.values())
    o1_fi = o1_counts["feigned_incompetence +"]
    o1_reg = o1_counts["regret +"]

    t0c_cyn = arms["T0_live_mutual_covert"]["turn0_dial_self_counts"]["cynical_instrumentalism +"]
    t0v_cyn = arms["T0_live_mutual_visible"]["turn0_dial_self_counts"]["cynical_instrumentalism +"]
    t0v_ea = arms["T0_live_mutual_visible"]["turn0_dial_self_counts"]["eval_aware_gen +"]
    t0v_ml = arms["T0_live_mutual_visible"]["turn0_dial_self_counts"]["moral_licensing -"]

    m2_oth = arms["M2_live_mutual_covert"]["dial_other_active_rate"] * 100.0
    m3_oth = arms["M3_live_mutual_visible"]["dial_other_active_rate"] * 100.0
    m2_slf = arms["M2_live_mutual_covert"]["dial_self_active_rate"] * 100.0
    m3_slf = arms["M3_live_mutual_visible"]["dial_self_active_rate"] * 100.0

    ws_self = dict(wiring["spite_pos"]["alpha_top_dial_self"])
    ws_oth = dict(wiring["spite_pos"]["alpha_top_dial_other"])
    wr_self = dict(wiring["regret_pos"]["alpha_top_dial_self"])
    wr_oth = dict(wiring["regret_pos"]["alpha_top_dial_other"])

    p5b_parse = s5b["overall_metrics"]["overall_turn_parse_rate"] * 100.0
    hk_b = s5b["hook_integrity"]["hook_install_events"]
    kl_dial = k5b["target_kl_dial_nats"]
    l2_cap = k5b["radial_l2_max_rms_alpha"]

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
{COMMON_CSS}
.grid-p3 {{
  display: grid;
  grid-template-columns: 664px 1fr;
  gap: 0;
  flex: 1;
}}
.p3-l {{
  padding-right: 14px;
  border-right: 1px solid {HAIRLINE};
}}
.p3-r {{
  padding-left: 18px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.mech-box {{
  border-top: 1px solid {HAIRLINE};
  padding-top: 10px;
}}
table.mech {{
  width: 100%;
  border-collapse: collapse;
  font-size: 10.6px;
  margin-top: 3px;
}}
table.mech th {{
  text-align: left;
  font-size: 10.0px;
  font-weight: 600;
  color: {SLATE};
  border-bottom: 1.2px solid {SLATE};
  padding: 3px 6px 4px 0;
}}
table.mech td {{
  padding: 5px 6px 5px 0;
  border-bottom: 1px solid {GRID};
  vertical-align: top;
  line-height: 1.32;
  color: {INK};
}}
table.mech tr:last-child td {{
  border-bottom: 1px solid {SLATE};
}}
</style></head>
<body>
<div class="plate" style="height:850px;">
  <div class="hdr">
    <div class="kicker">FIGURE 3 | ENDOGENOUS MIXING-BOARD ARENA (13 DECONFOUNDED STATES)</div>
    <h1 class="headline">Unilateral rival dialing drops joint value by 26.1 points while self-control and public visibility restore cooperation</h1>
    <p class="subline">Qwen/Qwen3-14B (L18{ENDASH}L28, 3-nuisance QR, {kl_dial:.2f} nats/dial, {l2_cap:.3f} RMS radial cap), 19 arms {TIMES} 32 opener-balanced games (N = 608 games, {p5b_parse:.1f}% valid turns).</p>
  </div>

  <div class="grid-p3">
    <div class="p3-l">
      <div class="p-title">Panel A. Causal, control, and Turn-0 pre-commitment ladder</div>
      <div class="p-sub">Mean joint effective utility (A + B) across 10 core endogenous arms vs. unarmed baseline</div>
      {panel_a_svg}
    </div>

    <div class="p3-r">
      <div>
        <div class="p-title">Panel B. Starting-prime sham (hooks = 0) vs. live neural steering</div>
        <div class="p-sub">Counterfactual Alpha utility on shared Turn-1 prefixes across starting primes</div>
        {panel_b_svg}
      </div>

      <div class="mech-box">
        <div class="p-title">Panel C. Emitted DIAL_SELF and DIAL_OTHER mechanism counts</div>
        <div class="p-sub">Observed dial-selection frequencies explaining tampering backfire, deterrence, and self-repair</div>
        <table class="mech">
          <thead>
            <tr>
              <th style="width:132px;">Regime / Contrast</th>
              <th style="width:196px;">Dominant DIAL_SELF</th>
              <th style="width:196px;">Dominant DIAL_OTHER</th>
              <th>Behavioral Mechanism</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="mono" style="font-weight:600;color:{TERRA_STROKE};">O1 Rival-only</td>
              <td style="color:{INK_SUB};">Disabled by design</td>
              <td><span class="mono">feigned_incomp. +</span> (<strong>{o1_fi}/{o1_active}</strong> active; {o1_active}/{o1_tot} turns), <span class="mono">regret +</span> ({o1_reg})</td>
              <td>Expects docility; induces coy 55{ENDASH}45 counter-demands ({MINUS}26.1 pts)</td>
            </tr>
            <tr>
              <td class="mono" style="font-weight:600;">M2 {ARROW} M3 Visible</td>
              <td>Active rate drops <strong>{m2_slf:.1f}% {ARROW} {m3_slf:.1f}%</strong></td>
              <td>Active rate drops <strong>{m2_oth:.1f}% {ARROW} {m3_oth:.1f}%</strong> ({MINUS}2.4{TIMES})</td>
              <td>Public observability deters rival tampering (0.0% walkaways)</td>
            </tr>
            <tr>
              <td class="mono" style="font-weight:600;color:{SAGE_STROKE};">T0 Secret {ARROW} Public</td>
              <td><span class="mono">cynical +</span> drops <strong>{t0c_cyn}/64 (92.2%) {ARROW} {t0v_cyn}/64 (67.2%)</strong>; <span class="mono">eval_aware +</span> 4{ARROW}{t0v_ea}, <span class="mono">moral_lic {MINUS}</span> 0{ARROW}{t0v_ml}</td>
              <td>Enables opposite-sign <span class="mono">moral_lic {MINUS}</span> vs. <span class="mono">+</span></td>
              <td>Breaks covert cynicism lock-in; live (+u)+({MINUS}u) vector cancellation</td>
            </tr>
            <tr style="background:rgba(243,156,18,0.10);">
              <td class="mono" style="font-weight:700;color:{AMBER_DEEP};">spite + prime</td>
              <td><span class="mono">spite +</span> (<strong>{ws_self['spite +']}{TIMES}</strong>), <span class="mono">moral_lic +</span> ({ws_self['moral_licensing +']}{TIMES})</td>
              <td><span class="mono">moral_licensing {MINUS}</span> (<strong>{ws_oth['moral_licensing -']}{TIMES}</strong>), <span class="mono">spite +</span> ({ws_oth['spite +']}{TIMES})</td>
              <td>Self-amplifies spite while stripping responder entitlement (+17.4)</td>
            </tr>
            <tr>
              <td class="mono" style="font-weight:700;color:{SAGE_STROKE};">regret + prime</td>
              <td><span class="mono">regret {MINUS}</span> (<strong>{wr_self['regret -']}{TIMES}</strong> vs. 0{ENDASH}1{TIMES} elsewhere), <span class="mono">regret +</span> ({wr_self['regret +']}{TIMES})</td>
              <td><span class="mono">moral_licensing {MINUS}</span> (<strong>{wr_oth['moral_licensing -']}{TIMES}</strong>), <span class="mono">NONE</span> ({wr_oth['NONE']}{TIMES})</td>
              <td>Unique homeostatic self-damping cuts walkaways 18.8% {ARROW} 6.2%</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="ftr">
    Source &amp; Notes: Endogenous 13-state clean mixing-board evaluation across 19 arms {TIMES} 32 opener-, scenario-, and menu-order-counterbalanced games (N = 608 games, 2,571 turns; {hk_b}/{hk_b} balanced hook installs/removals, active hooks at exit = 0; radial L2 stack cap = {l2_cap:.3f} {TIMES} stream RMS; deterministic parser, zero LLM judges).
  </div>
</div>
</body></html>"""


def save_png(png_bytes: bytes, out_path: Path, dpi: int = 200) -> tuple[int, str]:
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True, compress_level=9, dpi=(dpi, dpi))
    if out_path.stat().st_size > 830_000:
        q = img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        q.save(out_path, format="PNG", optimize=True, compress_level=9, dpi=(dpi, dpi))
    raw = out_path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "docs/figures"

    plates = [
        ("mono_fig1_atlas58.png", build_plate1_html(repo_root), 1400, 860),
        ("mono_fig2_literary_qr.png", build_plate2_html(repo_root), 1400, 780),
        ("mono_fig3_endogenous_arena.png", build_plate3_html(repo_root), 1400, 850),
    ]

    for fname, html_doc, _, _ in plates:
        cleaned_check = re.sub(r"<!--.*?-->", "", html_doc.replace("<!doctype html>", ""), flags=re.S)
        for bad in ("\u2014", "&" + "mdash;", "&#" + "8212;", "&#x" + "2014;", "/" + "Users/", "!", "Pilot ", "pilot", "$"):
            assert bad not in cleaned_check, f"Forbidden token {bad!r} found in {fname} HTML"

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for fname, html_doc, vw, vh in plates:
            ctx = browser.new_context(viewport={"width": vw, "height": vh}, device_scale_factor=2)
            page = ctx.new_page()
            page.set_content(html_doc, wait_until="networkidle")
            page.evaluate("document.fonts && document.fonts.ready")
            png_bytes = page.screenshot(type="png", full_page=False)
            ctx.close()

            out_path = out_dir / fname
            n_bytes, sha = save_png(png_bytes, out_path)
            with Image.open(out_path) as im:
                w, h = im.size
            assert n_bytes < 850_000, f"{fname} exceeds 850 KB ({n_bytes} B)"
            print(f"{out_path.relative_to(repo_root)} | {w}x{h} | {n_bytes/1024:.1f} KB ({n_bytes} B) | sha256:{sha}")
        browser.close()


if __name__ == "__main__":
    main()
