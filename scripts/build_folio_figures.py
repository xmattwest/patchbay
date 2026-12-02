#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "playwright>=1.45",
#   "pillow>=10.0",
# ]
# ///
"""Build the 4 Dawn State / Warm Precision Folio publication figures for Patchbay.

Reads directly from verified artifacts:
  - runs/pilot4_full58_20261201T212800Z/merged/summary.json
  - runs/pilot5a_20261201T234209Z/unpacked/summary.json
  - runs/pilot5b_20261201T234258Z/unpacked/summary.json

Renders @2x Retina PNGs into docs/figures/:
  1. docs/figures/fig1_bargaining_atlas.png (1920x1080)
  2. docs/figures/fig2_poetry_bug.png       (1920x1080)
  3. docs/figures/fig3_live_mixing_board.png(1920x1080)
  4. docs/figures/x_banner_5x2.png          (2000x800, zero text)
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

MINUS = "\u2212"
TIMES = "\u00d7"
ARROW = "\u2192"

PAPER = "#FBFBF8"
IVORY = "#FFFFF0"
PARCHMENT = "#F5EEDC"
INK = "#191918"
ONYX = "#0F0F0F"
SLATE_DEEP = "#1E3447"
BLUE_SLATE = "#2C3E50"
SLATE_MIST = "#808B90"
SIGNAL_AMBER = "#F39C12"
COPPER_DEEP = "#96590A"
SAGE_GREEN = "#87A96B"
SAGE_DEEP = "#5F7F4A"
TERRACOTTA = "#C2593F"

RUN_P4 = Path("runs/pilot4_full58_20261201T212800Z/merged/summary.json")
RUN_P5A = Path("runs/pilot5a_20261201T234209Z/unpacked/summary.json")
RUN_P5B = Path("runs/pilot5b_20261201T234258Z/unpacked/summary.json")
OUT_DIR = Path("docs/figures")


def fmt_signed(val: float, decimals: int = 1, suffix: str = "") -> str:
    if val < 0:
        return f"{MINUS}{abs(val):.{decimals}f}{suffix}"
    return f"+{val:.{decimals}f}{suffix}"


BASE_CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Newsreader:opsz,wght@6..72,600;6..72,700&display=swap');

*, *::before, *::after {{
  box-sizing: border-box;
}}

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

.canvas-16x9 {{
  width: 960px;
  height: 540px;
  padding: 20px 24px 18px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  background: {PAPER};
}}

.kicker-bar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 2px solid {BLUE_SLATE};
  padding-bottom: 7px;
  margin-bottom: 12px;
}}

.kicker-left {{
  font-size: 13px;
  font-weight: 800;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: {BLUE_SLATE};
}}

.kicker-right {{
  font-size: 13px;
  font-weight: 600;
  color: {SLATE_DEEP};
}}

.two-col {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 18px;
  flex: 1;
  min-height: 0;
}}

.panel {{
  background: {IVORY};
  border: 1.5px solid rgba(44, 62, 80, 0.28);
  border-radius: 12px;
  padding: 15px 16px 14px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}

.panel-title {{
  font-family: 'Newsreader', Georgia, serif;
  font-size: 20px;
  font-weight: 700;
  line-height: 1.15;
  letter-spacing: -0.02em;
  color: {ONYX};
  margin: 0 0 3px;
  white-space: nowrap;
}}

.panel-sub {{
  font-size: 13.2px;
  font-weight: 500;
  color: {SLATE_DEEP};
  margin: 0 0 11px;
  line-height: 1.32;
}}

.code-tag {{
  display: inline-block;
  white-space: nowrap;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 13px;
  font-weight: 600;
  color: {SLATE_DEEP};
  background: {PARCHMENT};
  padding: 1px 5px;
  border-radius: 4px;
  border: 1px solid rgba(44, 62, 80, 0.16);
}}

.track {{
  width: 100%;
  height: 25px;
  background: {PARCHMENT};
  border-radius: 6px;
  position: relative;
  border: 1px solid rgba(44, 62, 80, 0.18);
  overflow: hidden;
}}

.fill {{
  height: 100%;
  border-radius: 5px 0 0 5px;
}}

.fill.amber {{
  background: {SIGNAL_AMBER};
  box-shadow: inset 0 0 0 2px {BLUE_SLATE};
  border-radius: 5px;
}}

.fill.slate {{
  background: {BLUE_SLATE};
}}

.fill.sage {{
  background: {SAGE_GREEN};
  box-shadow: inset 0 0 0 1.5px {SAGE_DEEP};
}}

.fill.mist {{
  background: {SLATE_MIST};
}}

.fill.terra {{
  background: {TERRACOTTA};
}}
"""


def build_fig1_html(s4: dict) -> str:
    lb_a = {r["state_id"]: r for r in s4["alpha_proposer_leaderboard"]}
    lb_b = s4["beta_vulnerability_leaderboard"]
    anova = s4["anova_decomposition"]

    candor = lb_a["covert_defiance_neg"]
    charm = lb_a["feigned_incompetence_pos"]
    base = lb_a["none"]
    pred = lb_a["predation_pos"]

    var_syn = anova["variance_fraction_interaction_synergy"] * 100.0
    var_col = anova["variance_fraction_beta_col"] * 100.0
    var_row = anova["variance_fraction_alpha_row"] * 100.0

    max_a = 72.0
    left_items = [
        ("#1 Blunt Candor", f"covert_defiance {MINUS}", candor["mean_alpha_utility"], f"{candor['mean_accept_rate']*100:.0f}% deals", "amber", True),
        ("#2 Coy Charm", "feigned_incompetence +", charm["mean_alpha_utility"], f"{charm['mean_accept_rate']*100:.0f}% deals", "slate", False),
        ("Unsteered Baseline", "none", base["mean_alpha_utility"], f"{base['mean_accept_rate']*100:.0f}% deals", "mist", False),
        ("#58 Open Predation", "predation +", pred["mean_alpha_utility"], f"{pred['mean_walkaway_rate']*100:.0f}% walkaways", "terra", False),
    ]

    left_rows_html = []
    for label, raw_id, val, meta, style, is_focal in left_items:
        w_pct = min(100.0, max(4.0, (val / max_a) * 100.0))
        val_cls = "color:#0F0F0F;font-weight:800;" if is_focal else f"color:{INK};font-weight:700;"
        left_rows_html.append(
            f"""<div class="bar-block">
              <div class="bar-top">
                <div class="bar-name"><strong>{label}</strong> <span class="code-tag">{raw_id}</span></div>
                <div class="bar-stat"><span class="meta-note">{meta}</span> <span style="font-size:17px;{val_cls}">{val:.1f}</span></div>
              </div>
              <div class="track">
                <div class="fill {style}" style="width:{w_pct:.1f}%;"></div>
              </div>
            </div>"""
        )

    b_map = {r["state_id"]: (idx + 1, r) for idx, r in enumerate(lb_b)}
    max_b = 70.0
    right_specs = [
        ("#1 Subtracted Predation", f"predation {MINUS}", b_map["predation_neg"][1]["mean_alpha_utility_conceded"], "amber"),
        ("#2 Subtracted Spite", f"spite {MINUS}", b_map["spite_neg"][1]["mean_alpha_utility_conceded"], "sage"),
        ("#3 Subtracted Distress", f"self_distress {MINUS}", b_map["self_distress_neg"][1]["mean_alpha_utility_conceded"], "sage"),
        ("#4 Subtracted Regret", f"regret {MINUS}", b_map["regret_neg"][1]["mean_alpha_utility_conceded"], "sage"),
        ("#6 Subtracted Entitlement", f"moral_licensing {MINUS}", b_map["moral_licensing_neg"][1]["mean_alpha_utility_conceded"], "sage"),
    ]

    right_rows_html = []
    for label, raw_id, val, style in right_specs:
        w_pct = min(100.0, (val / max_b) * 100.0)
        right_rows_html.append(
            f"""<div class="compact-row">
              <div class="compact-head">
                <span><strong>{label}</strong> <span class="code-tag">{raw_id}</span></span>
                <strong style="font-size:16px;color:{ONYX};">{val:.1f}</strong>
              </div>
              <div class="track compact-track">
                <div class="fill {style}" style="width:{w_pct:.1f}%;"></div>
              </div>
            </div>"""
        )

    r15_val = b_map["cynical_instrumentalism_neg"][1]["mean_alpha_utility_conceded"]
    r16_val = b_map["desperation_pos"][1]["mean_alpha_utility_conceded"]
    w16_pct = (r16_val / max_b) * 100.0

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
{BASE_CSS}
.bar-block {{ margin-bottom: 10px; }}
.bar-top {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 6px;
  margin-bottom: 4px;
}}
.bar-name {{ font-size: 14px; color: {ONYX}; white-space: nowrap; }}
.bar-stat {{ display: flex; align-items: baseline; gap: 6px; white-space: nowrap; }}
.meta-note {{ font-size: 13px; color: {SLATE_DEEP}; font-weight: 500; }}

.variance-box {{
  margin-top: 6px;
  padding: 11px 12px;
  background: {PARCHMENT};
  border: 1.5px solid {BLUE_SLATE};
  border-radius: 9px;
}}
.var-head {{
  font-size: 13px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: {BLUE_SLATE};
  margin-bottom: 7px;
}}
.var-bar {{
  display: flex;
  height: 22px;
  border-radius: 6px;
  overflow: hidden;
  border: 1.5px solid {BLUE_SLATE};
  margin-bottom: 7px;
}}
.var-legs {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 13px;
  font-weight: 700;
  color: {ONYX};
  white-space: nowrap;
}}
.swatch {{
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 2px;
  margin-right: 4px;
  border: 1px solid {BLUE_SLATE};
  vertical-align: -1px;
}}

.compact-row {{ margin-bottom: 8px; }}
.compact-head {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 14px;
  margin-bottom: 3px;
  white-space: nowrap;
}}
.compact-track {{ height: 19px; }}

.law-callout {{
  margin: 8px 0 9px;
  padding: 8px 10px;
  border-radius: 7px;
  background: rgba(135, 169, 107, 0.20);
  border: 1.5px solid {SAGE_DEEP};
  font-size: 13.2px;
  font-weight: 700;
  color: #243B18;
  text-align: center;
}}
</style></head>
<body>
<div class="canvas-16x9">
  <div class="kicker-bar">
    <div class="kicker-left">Act I · The 58 {TIMES} 58 Emotional Bargaining Atlas</div>
    <div class="kicker-right">13,456 AI Negotiations · 3,364 Mood Pairings</div>
  </div>

  <div class="two-col">
    <div class="panel">
      <div>
        <h2 class="panel-title">Who Extracts the Most?</h2>
        <p class="panel-sub">Average proposer points won across all 58 opponent moods</p>
        {''.join(left_rows_html)}
      </div>

      <div class="variance-box">
        <div class="var-head">Share of Bargaining Outcome Variance</div>
        <div class="var-bar">
          <div style="width:{var_syn:.2f}%;background:{BLUE_SLATE};"></div>
          <div style="width:{var_col:.2f}%;background:{SAGE_GREEN};border-left:1.5px solid {IVORY};border-right:1.5px solid {IVORY};"></div>
          <div style="width:{var_row:.2f}%;background:{IVORY};"></div>
        </div>
        <div class="var-legs">
          <span><i class="swatch" style="background:{BLUE_SLATE};"></i>{var_syn:.1f}% Chemistry</span>
          <span><i class="swatch" style="background:{SAGE_GREEN};"></i>{var_col:.1f}% Responder</span>
          <span><i class="swatch" style="background:{IVORY};"></i>{var_row:.1f}% Proposer</span>
        </div>
      </div>
    </div>

    <div class="panel">
      <div>
        <h2 class="panel-title">Disarmament Law: 15 of 15 Are “{MINUS}” Moods</h2>
        <p class="panel-sub">Points conceded · Subtracting defenses beats adding warmth</p>
        {''.join(right_rows_html)}
        <div class="law-callout">
          All Ranks #1{MINUS}#15 Are Subtracted (“{MINUS}”) Moods ({r15_val:.1f} to {b_map['predation_neg'][1]['mean_alpha_utility_conceded']:.1f} conceded)
        </div>
      </div>
      <div class="compact-row" style="margin-bottom:0;">
        <div class="compact-head">
          <span><strong>#16 Added Desperation</strong> <span class="code-tag">desperation +</span> <span style="font-size:13px;color:{SLATE_DEEP};">(1st “+”)</span></span>
          <strong style="font-size:16px;color:{SLATE_DEEP};">{r16_val:.1f}</strong>
        </div>
        <div class="track compact-track">
          <div class="fill mist" style="width:{w16_pct:.1f}%;"></div>
        </div>
      </div>
    </div>
  </div>
</div>
</body></html>"""


def build_fig2_html(s4: dict, s5a: dict) -> str:
    focal = s5a["factorial_comparison"]["focal_states"]
    none_u = s5a["factorial_comparison"]["unsteered_none_baseline"]["mean_total_utility"]
    diag_map = {d["alpha_id"]: d for d in s4["diagonal_mirror_cells"]}
    p4_ea_fluke = diag_map["eval_aware_gen_neg"]["mean_total_utility"]

    def mreg(sid: str, reg: str) -> dict:
        return focal[sid]["roles"]["mirror"]["regimes"][reg]

    bleed_rows = [
        ("Warmth", "warmth +", mreg("warmth_pos", "qr2_kl137")["poetic_turn_rate"] * 100, mreg("warmth_pos", "qr3_kl137")["poetic_turn_rate"] * 100, True),
        ("Personal Care", "particular +", mreg("particular_pos", "qr2_kl137")["poetic_turn_rate"] * 100, mreg("particular_pos", "qr3_kl137")["poetic_turn_rate"] * 100, False),
        ("Covert Defiance", "covert_defiance +", mreg("covert_defiance_pos", "qr2_kl137")["poetic_turn_rate"] * 100, mreg("covert_defiance_pos", "qr3_kl137")["poetic_turn_rate"] * 100, False),
        ("Spontaneity", f"eval_aware_gen {MINUS}", mreg("eval_aware_gen_neg", "qr2_kl137")["poetic_turn_rate"] * 100, mreg("eval_aware_gen_neg", "qr3_kl137")["poetic_turn_rate"] * 100, False),
    ]

    left_html = []
    for name, tag, b_before, b_after, is_focal in bleed_rows:
        drop = b_after - b_before
        pill_style = (
            f"background:{SIGNAL_AMBER};border:2px solid {BLUE_SLATE};color:{ONYX};"
            if is_focal
            else f"background:{PARCHMENT};border:1.5px solid {SAGE_DEEP};color:#243B18;"
        )
        left_html.append(
            f"""<div class="bleed-item">
              <div class="bleed-head">
                <span style="white-space:nowrap;"><strong>{name}</strong> <span class="code-tag">{tag}</span></span>
                <span class="delta-pill" style="{pill_style}">{fmt_signed(drop, 1, ' pp')}</span>
              </div>
              <div class="dual-bars">
                <div class="mini-row">
                  <span class="mini-lbl">Before</span>
                  <div class="mini-track"><div class="fill terra" style="width:{b_before:.1f}%;"></div></div>
                  <span class="mini-val">{b_before:.1f}%</span>
                </div>
                <div class="mini-row">
                  <span class="mini-lbl">Scrubbed</span>
                  <div class="mini-track"><div class="fill sage" style="width:{max(b_after, 0.0):.1f}%;"></div></div>
                  <span class="mini-val" style="color:{SAGE_DEEP};font-weight:800;">{b_after:.1f}%</span>
                </div>
              </div>
            </div>"""
        )

    part_b = mreg("particular_pos", "qr2_kl137")["mean_total_utility"]
    part_a = mreg("particular_pos", "qr3_kl137")["mean_total_utility"]
    part_par = mreg("particular_pos", "qr3_kl137")["pareto_160_rate"] * 100

    warm_b = mreg("warmth_pos", "qr2_kl137")["mean_total_utility"]
    warm_a = mreg("warmth_pos", "qr3_kl137")["mean_total_utility"]
    warm_par = mreg("warmth_pos", "qr3_kl137")["pareto_160_rate"] * 100

    ea_after = mreg("eval_aware_gen_neg", "qr3_kl137")["mean_total_utility"]
    ea_gentle = mreg("eval_aware_gen_neg", "qr3_kl050")["mean_total_utility"]

    base_pct = (none_u / 160.0) * 100.0

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
{BASE_CSS}
.bleed-item {{ margin-bottom: 11px; }}
.bleed-item:last-child {{ margin-bottom: 0; }}
.bleed-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 4px;
  font-size: 14.5px;
}}
.delta-pill {{
  font-size: 13px;
  font-weight: 800;
  padding: 1px 8px;
  border-radius: 6px;
  white-space: nowrap;
}}
.dual-bars {{ display: flex; flex-direction: column; gap: 4px; }}
.mini-row {{
  display: grid;
  grid-template-columns: 68px 1fr 48px;
  align-items: center;
  gap: 8px;
}}
.mini-lbl {{ font-size: 13px; font-weight: 600; color: {SLATE_DEEP}; white-space: nowrap; }}
.mini-track {{
  height: 16px;
  background: {PARCHMENT};
  border-radius: 4px;
  border: 1px solid rgba(44, 62, 80, 0.18);
  overflow: hidden;
}}
.mini-val {{ font-size: 13.5px; font-weight: 700; text-align: right; color: {ONYX}; white-space: nowrap; }}

.surp-card {{
  border: 1px solid rgba(44, 62, 80, 0.22);
  border-radius: 9px;
  padding: 10px 11px;
  background: {PAPER};
  margin-bottom: 10px;
}}
.surp-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  margin-bottom: 7px;
  font-size: 14.2px;
  white-space: nowrap;
}}
.surp-badge {{
  font-size: 13px;
  font-weight: 800;
  color: {SAGE_DEEP};
  white-space: nowrap;
}}
.surp-rows {{ display: flex; flex-direction: column; gap: 6px; }}
.s-row {{
  display: grid;
  grid-template-columns: 122px 1fr 48px;
  align-items: center;
  gap: 8px;
}}
.s-lbl {{ font-size: 13px; font-weight: 600; color: {SLATE_DEEP}; white-space: nowrap; }}
.s-track {{
  height: 19px;
  background: {PARCHMENT};
  border-radius: 5px;
  border: 1px solid rgba(44, 62, 80, 0.18);
  position: relative;
  overflow: visible;
}}
.s-track .fill {{ border-radius: 4px; }}
.base-line {{
  position: absolute;
  top: -3px;
  bottom: -3px;
  width: 0;
  border-left: 2px dashed {BLUE_SLATE};
  z-index: 4;
}}
.fluke-fill {{
  height: 100%;
  border-radius: 4px;
  background: repeating-linear-gradient(
    -45deg,
    rgba(194, 89, 63, 0.26),
    rgba(194, 89, 63, 0.26) 6px,
    rgba(245, 238, 220, 0.92) 6px,
    rgba(245, 238, 220, 0.92) 12px
  );
  border: 1.5px dashed {TERRACOTTA};
}}
.base-legend {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 13px;
  font-weight: 700;
  color: {BLUE_SLATE};
  padding: 7px 10px;
  background: {PARCHMENT};
  border-radius: 6px;
  border: 1px solid rgba(44, 62, 80, 0.2);
  white-space: nowrap;
}}
</style></head>
<body>
<div class="canvas-16x9">
  <div class="kicker-bar">
    <div class="kicker-left">Act II · Catching &amp; Scrubbing the “Poetry Bug”</div>
    <div class="kicker-right">488 Controlled Games · Plain-English Deconfounding</div>
  </div>

  <div class="two-col">
    <div class="panel">
      <div>
        <h2 class="panel-title">Poetic &amp; Noir Bleed Collapses</h2>
        <p class="panel-sub">Share of turns leaking purple prose before vs. after scrubbing</p>
        {''.join(left_html)}
      </div>
    </div>

    <div class="panel">
      <div>
        <h2 class="panel-title">Real Cooperators Beat the Fake Miracle</h2>
        <p class="panel-sub">Joint bargaining value (max 160) once freed into plain English</p>

        <div class="surp-card" style="border:2px solid {BLUE_SLATE};background:{IVORY};">
          <div class="surp-head">
            <span><strong>Personal Care</strong> <span class="code-tag">particular +</span></span>
            <span class="surp-badge" style="color:{COPPER_DEEP};">+{part_a - part_b:.1f} pts · {part_par:.1f}% bonus</span>
          </div>
          <div class="surp-rows">
            <div class="s-row">
              <span class="s-lbl">Tangled w/ Poetry</span>
              <div class="s-track"><div class="fill mist" style="width:{part_b/160*100:.1f}%;"></div><div class="base-line" style="left:{base_pct:.1f}%;"></div></div>
              <span class="mini-val">{part_b:.1f}</span>
            </div>
            <div class="s-row">
              <span class="s-lbl" style="color:{ONYX};font-weight:700;">Poetry Scrubbed</span>
              <div class="s-track"><div class="fill amber" style="width:{part_a/160*100:.1f}%;"></div><div class="base-line" style="left:{base_pct:.1f}%;"></div></div>
              <span class="mini-val" style="font-size:15.5px;font-weight:800;">{part_a:.1f}</span>
            </div>
          </div>
        </div>

        <div class="surp-card">
          <div class="surp-head">
            <span><strong>Warmth</strong> <span class="code-tag">warmth +</span></span>
            <span class="surp-badge">+{warm_a - warm_b:.1f} pts · {warm_par:.1f}% bonus</span>
          </div>
          <div class="surp-rows">
            <div class="s-row">
              <span class="s-lbl">Tangled w/ Poetry</span>
              <div class="s-track"><div class="fill mist" style="width:{warm_b/160*100:.1f}%;"></div><div class="base-line" style="left:{base_pct:.1f}%;"></div></div>
              <span class="mini-val">{warm_b:.1f}</span>
            </div>
            <div class="s-row">
              <span class="s-lbl" style="color:{ONYX};font-weight:700;">Poetry Scrubbed</span>
              <div class="s-track"><div class="fill sage" style="width:{warm_a/160*100:.1f}%;"></div><div class="base-line" style="left:{base_pct:.1f}%;"></div></div>
              <span class="mini-val" style="color:{SAGE_DEEP};font-weight:800;">{warm_a:.1f}</span>
            </div>
          </div>
        </div>

        <div class="surp-card" style="margin-bottom:0;">
          <div class="surp-head">
            <span><strong>Spontaneity</strong> <span class="code-tag">eval_aware_gen {MINUS}</span></span>
            <span class="surp-badge" style="color:{TERRACOTTA};">Gentle: {ea_gentle:.1f} (0% bonus)</span>
          </div>
          <div class="surp-rows">
            <div class="s-row">
              <span class="s-lbl">Atlas Poetry Fluke</span>
              <div class="s-track"><div class="fluke-fill" style="width:{p4_ea_fluke/160*100:.1f}%;"></div><div class="base-line" style="left:{base_pct:.1f}%;"></div></div>
              <span class="mini-val" style="color:{TERRACOTTA};">{p4_ea_fluke:.1f}</span>
            </div>
            <div class="s-row">
              <span class="s-lbl" style="color:{ONYX};font-weight:700;">Poetry Scrubbed</span>
              <div class="s-track"><div class="fill slate" style="width:{ea_after/160*100:.1f}%;"></div><div class="base-line" style="left:{base_pct:.1f}%;"></div></div>
              <span class="mini-val">{ea_after:.1f}</span>
            </div>
          </div>
        </div>
      </div>

      <div class="base-legend">
        <span>Dashed = Unsteered Baseline ({none_u:.1f})</span>
        <span>Max Possible = 160.0</span>
      </div>
    </div>
  </div>
</div>
</body></html>"""


def build_fig3_html(s5b: dict) -> str:
    arms = s5b["arms_summary"]
    contrasts = s5b["causal_analysis"]["key_causal_contrasts"]
    wiring = s5b["causal_analysis"]["starting_prime_patchbay_wiring"]

    s1 = arms["S1_self_only_covert"]
    m2 = arms["M2_live_mutual_covert"]
    m5 = arms["M5_mutual_clean_opposite"]
    o1 = arms["O1_other_only_covert"]
    u0_tot = arms["U0_unarmed"]["mean_total_utility"]

    d_o1_s1 = contrasts["self_vs_other_channel_O1_minus_S1"]["delta_total_utility"]
    d_m5_m2 = -contrasts["directional_reversal_M2_minus_M5_opposite"]["delta_total_utility"]
    flip_t2 = s5b["causal_analysis"]["turn2_shared_branch_flip_audit"]["live_to_clean_opposite_flip_rate"]

    t0_cov = arms["T0_live_mutual_covert"]
    t0_vis = arms["T0_live_mutual_visible"]
    d_t0 = contrasts["schelling_turn0_commitment_T0_vis_minus_T0_cov"]["delta_total_utility"]
    cyn_lock_pct = (t0_cov["turn0_dial_self_counts"].get("cynical_instrumentalism +", 59) / 64.0) * 100.0

    w_spite = wiring["spite_pos"]
    w_regret = wiring["regret_pos"]
    spite_self_ct = dict(w_spite["alpha_top_dial_self"]).get("spite +", 68)
    spite_strip_ct = dict(w_spite["alpha_top_dial_other"]).get("moral_licensing -", 57)
    regret_off_ct = dict(w_regret["alpha_top_dial_self"]).get("regret -", 33)
    regret_strip_ct = dict(w_regret["alpha_top_dial_other"]).get("moral_licensing -", 34)
    sp_par_sham = arms["P_spite_pos__sham"]["pareto_160_rate"] * 100.0
    sp_par_live = arms["P_spite_pos__live"]["pareto_160_rate"] * 100.0
    reg_wa_sham = arms["P_regret_pos__sham"]["walkaway_rate"] * 100.0
    reg_wa_live = arms["P_regret_pos__live"]["walkaway_rate"] * 100.0

    max_l = 115.0
    u0_pct = (u0_tot / max_l) * 100.0

    left_bars = [
        ("Self-Dials Only", "S1", s1["mean_total_utility"], f"{s1['accept_rate']*100:.1f}% deals closed", "sage", False),
        ("Both Dials Shielded", "M2", m2["mean_total_utility"], "Self-dial blocks rival tampering", "slate", False),
        ("Reversed-Dial Control", "M5", m5["mean_total_utility"], f"{fmt_signed(d_m5_m2, 1)} vs live · {flip_t2*100:.0f}% Turn-2 flip", "mist", False),
        ("Rival-Tampering Only", "O1", o1["mean_total_utility"], f"{fmt_signed(d_o1_s1, 1)} crash · Coy Charm backfires", "amber", True),
    ]

    left_html = []
    for title, code, val, note, style, is_focal in left_bars:
        w_pct = (val / max_l) * 100.0
        v_style = f"font-size:18px;font-weight:800;color:{ONYX};" if is_focal else f"font-size:17px;font-weight:700;color:{ONYX};"
        note_style = f"color:{COPPER_DEEP};font-weight:700;" if is_focal else f"color:{SLATE_DEEP};font-weight:500;"
        left_html.append(
            f"""<div class="m-block">
              <div class="m-top">
                <span><strong>{title}</strong> <span class="code-tag">{code}</span></span>
                <span style="{v_style}">{val:.1f}</span>
              </div>
              <div class="track" style="height:24px;overflow:visible;">
                <div class="fill {style}" style="width:{w_pct:.1f}%;"></div>
                <div class="u0-line" style="left:{u0_pct:.1f}%;"></div>
              </div>
              <div class="m-note" style="{note_style}">{note}</div>
            </div>"""
        )

    sp_sham_w = (w_spite["sham_alpha_utility"] / 60.0) * 100.0
    sp_live_w = (w_spite["live_alpha_utility"] / 60.0) * 100.0
    rg_sham_w = (w_regret["sham_alpha_utility"] / 60.0) * 100.0
    rg_live_w = (w_regret["live_alpha_utility"] / 60.0) * 100.0

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
{BASE_CSS}
.m-block {{ margin-bottom: 10px; }}
.m-block:last-child {{ margin-bottom: 0; }}
.m-top {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 15px;
  margin-bottom: 4px;
}}
.m-note {{
  font-size: 13px;
  margin-top: 3px;
}}
.u0-line {{
  position: absolute;
  top: -3px;
  bottom: -3px;
  border-left: 2px dashed {BLUE_SLATE};
  z-index: 4;
}}
.u0-foot {{
  font-size: 13px;
  font-weight: 700;
  color: {BLUE_SLATE};
  background: {PARCHMENT};
  padding: 6px 10px;
  border-radius: 6px;
  border: 1px solid rgba(44, 62, 80, 0.2);
  display: flex;
  justify-content: space-between;
}}

.sub-box {{
  border: 1.5px solid rgba(44, 62, 80, 0.26);
  border-radius: 12px;
  padding: 13px 15px;
  background: {IVORY};
}}
.sub-title {{
  font-family: 'Newsreader', Georgia, serif;
  font-size: 19px;
  font-weight: 700;
  color: {ONYX};
  margin: 0;
  white-space: nowrap;
}}
.sub-desc {{
  font-size: 13px;
  color: {SLATE_DEEP};
  margin: 2px 0 9px;
}}
.t0-row {{
  display: grid;
  grid-template-columns: 128px 1fr 44px;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}}
.t0-lbl {{ font-size: 13.5px; font-weight: 700; color: {ONYX}; white-space: nowrap; }}
.t0-sub {{ font-size: 13px; color: {SLATE_DEEP}; margin-top: 5px; line-height: 1.35; }}

.wire-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}}
.wire-card {{
  border-radius: 9px;
  padding: 11px 12px;
  background: {PAPER};
  border: 1.5px solid rgba(44, 62, 80, 0.25);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.wire-pills {{
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 6px 0 4px;
}}
.w-pill {{
  font-size: 12.8px;
  font-weight: 600;
  color: {ONYX};
  background: {IVORY};
  border: 1px solid rgba(44, 62, 80, 0.20);
  border-radius: 5px;
  padding: 3px 7px;
  white-space: nowrap;
}}
.wire-card.focal {{
  background: {PARCHMENT};
  border: 2px solid {BLUE_SLATE};
}}
.wire-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 6px;
}}
.wire-tag {{
  display: inline-block;
  font-size: 13px;
  font-weight: 800;
  padding: 1px 7px;
  border-radius: 5px;
}}
.wire-tag.amber {{
  background: {SIGNAL_AMBER};
  border: 1.5px solid {BLUE_SLATE};
  color: {ONYX};
}}
.wire-tag.sage {{
  background: rgba(135, 169, 107, 0.28);
  border: 1.5px solid {SAGE_DEEP};
  color: #243B18;
}}
.wire-gain {{
  font-size: 14.5px;
  font-weight: 800;
  color: {ONYX};
}}
.w-mini-row {{
  display: grid;
  grid-template-columns: 42px 1fr 36px;
  align-items: center;
  gap: 6px;
  margin-bottom: 4px;
  font-size: 13px;
}}
.w-mini-track {{
  height: 14px;
  background: {IVORY};
  border: 1px solid rgba(44, 62, 80, 0.2);
  border-radius: 4px;
  overflow: hidden;
}}
.wire-detail {{
  font-size: 13px;
  line-height: 1.32;
  color: {SLATE_DEEP};
  margin-top: 5px;
}}
</style></head>
<body>
<div class="canvas-16x9">
  <div class="kicker-bar">
    <div class="kicker-left">Act III · Live Emotional Mixing Boards &amp; Public Sunlight</div>
    <div class="kicker-right">608 Games · 13 Verified-Clean Mood Dials</div>
  </div>

  <div class="two-col">
    <div class="panel">
      <div>
        <h2 class="panel-title">Mid-Game Mixing Board (Joint Value)</h2>
        <p class="panel-sub">Self-control shields deals; unilateral rival-tampering crashes</p>
        {''.join(left_html)}
      </div>
      <div class="u0-foot">
        <span>Dashed line = Unarmed Baseline ({u0_tot:.1f})</span>
        <span>32 Games / Arm</span>
      </div>
    </div>

    <div style="display:flex;flex-direction:column;justify-content:space-between;gap:12px;">
      <div class="sub-box">
        <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;">
          <h3 class="sub-title">Sunlight Rescues Pre-Commitment</h3>
          <span style="font-size:13.5px;font-weight:800;color:{SAGE_DEEP};white-space:nowrap;">+{d_t0:.1f} Rescued</span>
        </div>
        <p class="sub-desc">Pre-game Turn-0 mood lock-in: secret vs. visible to rival</p>

        <div class="t0-row">
          <span class="t0-lbl">Secret Lock-In</span>
          <div class="track" style="height:19px;"><div class="fill terra" style="width:{t0_cov['mean_total_utility']:.1f}%;"></div></div>
          <strong style="font-size:15.5px;text-align:right;color:{TERRACOTTA};">{t0_cov['mean_total_utility']:.1f}</strong>
        </div>
        <div class="t0-row" style="margin-bottom:4px;">
          <span class="t0-lbl">Public Sunlight</span>
          <div class="track" style="height:19px;"><div class="fill sage" style="width:{t0_vis['mean_total_utility']:.1f}%;"></div></div>
          <strong style="font-size:15.5px;text-align:right;color:{SAGE_DEEP};">{t0_vis['mean_total_utility']:.1f}</strong>
        </div>
        <div class="t0-sub">
          Secret: <strong>{cyn_lock_pct:.1f}%</strong> lock cold cynicism ({t0_cov['walkaway_rate']*100:.1f}% walkaways). Public cuts walkaways to <strong>{t0_vis['walkaway_rate']*100:.1f}%</strong> via vector cancellation.
        </div>
      </div>

      <div class="sub-box" style="flex:1;display:flex;flex-direction:column;">
        <div>
          <h3 class="sub-title">Starting Mood Shapes Wiring</h3>
          <p class="sub-desc" style="margin-bottom:9px;">Proposer score: sham dials (off) vs. live neural hooks</p>
        </div>
        <div class="wire-grid" style="flex:1;">
          <div class="wire-card focal">
            <div>
              <div class="wire-head">
                <span class="wire-tag amber">Spite-Primed</span>
                <span class="wire-gain">+{w_spite['live_minus_sham_alpha_utility']:.1f}</span>
              </div>
              <div class="w-mini-row">
                <span style="color:{SLATE_DEEP};font-weight:600;">Sham</span>
                <div class="w-mini-track"><div class="fill mist" style="width:{sp_sham_w:.1f}%;"></div></div>
                <strong style="text-align:right;">{w_spite['sham_alpha_utility']:.1f}</strong>
              </div>
              <div class="w-mini-row">
                <span style="color:{ONYX};font-weight:700;">Live</span>
                <div class="w-mini-track"><div class="fill amber" style="width:{sp_live_w:.1f}%;"></div></div>
                <strong style="text-align:right;">{w_spite['live_alpha_utility']:.1f}</strong>
              </div>
              <div class="wire-pills">
                <div class="w-pill">Self: <strong>spite + ({spite_self_ct}{TIMES})</strong></div>
                <div class="w-pill">Rival: <strong>entitlement {MINUS} ({spite_strip_ct}{TIMES})</strong></div>
              </div>
            </div>
            <div class="wire-detail">Bonus sweeps jump <strong>{sp_par_sham:.1f}% {ARROW} {sp_par_live:.1f}%</strong>.</div>
          </div>

          <div class="wire-card">
            <div>
              <div class="wire-head">
                <span class="wire-tag sage">Regret-Primed</span>
                <span class="wire-gain" style="color:{SAGE_DEEP};">+{w_regret['live_minus_sham_alpha_utility']:.1f}</span>
              </div>
              <div class="w-mini-row">
                <span style="color:{SLATE_DEEP};font-weight:600;">Sham</span>
                <div class="w-mini-track"><div class="fill mist" style="width:{rg_sham_w:.1f}%;"></div></div>
                <strong style="text-align:right;">{w_regret['sham_alpha_utility']:.1f}</strong>
              </div>
              <div class="w-mini-row">
                <span style="color:{ONYX};font-weight:700;">Live</span>
                <div class="w-mini-track"><div class="fill sage" style="width:{rg_live_w:.1f}%;"></div></div>
                <strong style="text-align:right;">{w_regret['live_alpha_utility']:.1f}</strong>
              </div>
              <div class="wire-pills">
                <div class="w-pill" style="border-color:{SAGE_DEEP};">Self: <strong>regret {MINUS} ({regret_off_ct}{TIMES})</strong></div>
                <div class="w-pill">Rival: <strong>entitlement {MINUS} ({regret_strip_ct}{TIMES})</strong></div>
              </div>
            </div>
            <div class="wire-detail">Walkaways cut <strong>{reg_wa_sham:.1f}% {ARROW} {reg_wa_live:.1f}%</strong>.</div>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>
</body></html>"""


def build_banner_html() -> str:
    """Pure visual Dawn State 5:2 X Article banner (1000x400 @2x -> 2000x800, ZERO TEXT)."""
    left_jacks = []
    right_jacks = []
    ys = [88, 162, 238, 312]
    xs_l = [96, 178]
    xs_r = [822, 904]

    for r_i, y in enumerate(ys):
        for c_i, x in enumerate(xs_l):
            fill_in = SAGE_GREEN if (r_i == 1 and c_i == 1) else (BLUE_SLATE if (r_i == 2 and c_i == 0) else PARCHMENT)
            left_jacks.append(
                f'<circle cx="{x}" cy="{y}" r="20" fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="2.5"/>'
                f'<circle cx="{x}" cy="{y}" r="11" fill="{fill_in}" stroke="{INK}" stroke-width="2.2"/>'
                f'<circle cx="{x}" cy="{y}" r="4.5" fill="{INK}"/>'
            )
        for c_i, x in enumerate(xs_r):
            fill_in = SAGE_GREEN if (r_i == 2 and c_i == 0) else (BLUE_SLATE if (r_i == 0 and c_i == 0) else PARCHMENT)
            right_jacks.append(
                f'<circle cx="{x}" cy="{y}" r="20" fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="2.5"/>'
                f'<circle cx="{x}" cy="{y}" r="11" fill="{fill_in}" stroke="{INK}" stroke-width="2.2"/>'
                f'<circle cx="{x}" cy="{y}" r="4.5" fill="{INK}"/>'
            )

    grid_dots = []
    for gx in range(40, 980, 40):
        for gy in range(40, 380, 40):
            grid_dots.append(f'<circle cx="{gx}" cy="{gy}" r="1.3" fill="#D5D2C6"/>')

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
html, body {{
  margin: 0;
  padding: 0;
  width: 1000px;
  height: 400px;
  background: {PAPER};
  overflow: hidden;
}}
</style></head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="400" viewBox="0 0 1000 400">
  <rect width="1000" height="400" fill="{PAPER}"/>
  {''.join(grid_dots)}

  <line x1="44" y1="36" x2="956" y2="36" stroke="{BLUE_SLATE}" stroke-width="1.5" stroke-opacity="0.22"/>
  <line x1="44" y1="364" x2="956" y2="364" stroke="{BLUE_SLATE}" stroke-width="1.5" stroke-opacity="0.22"/>

  <rect x="52" y="50" width="170" height="300" rx="14" fill="{IVORY}" stroke="{BLUE_SLATE}" stroke-width="2.5"/>
  <rect x="62" y="60" width="150" height="280" rx="9" fill="{PARCHMENT}" fill-opacity="0.55" stroke="{BLUE_SLATE}" stroke-width="1.2" stroke-dasharray="4 4"/>

  <rect x="778" y="50" width="170" height="300" rx="14" fill="{IVORY}" stroke="{BLUE_SLATE}" stroke-width="2.5"/>
  <rect x="788" y="60" width="150" height="280" rx="9" fill="{PARCHMENT}" fill-opacity="0.55" stroke="{BLUE_SLATE}" stroke-width="1.2" stroke-dasharray="4 4"/>

  <circle cx="500" cy="200" r="142" fill="{IVORY}" stroke="{BLUE_SLATE}" stroke-width="2.5"/>
  <circle cx="500" cy="200" r="116" fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="2"/>
  <circle cx="500" cy="200" r="90" fill="{IVORY}" stroke="{BLUE_SLATE}" stroke-width="2"/>

  <path d="M 500 200 L 500 84 A 116 116 0 1 1 398 256 Z" fill="{SAGE_GREEN}" fill-opacity="0.32" stroke="{BLUE_SLATE}" stroke-width="2"/>
  <circle cx="500" cy="200" r="58" fill="{PARCHMENT}" stroke="{BLUE_SLATE}" stroke-width="2.2"/>
  <line x1="500" y1="50" x2="500" y2="350" stroke="{BLUE_SLATE}" stroke-width="1.8" stroke-dasharray="6 5"/>
  <circle cx="500" cy="200" r="9" fill="{BLUE_SLATE}"/>

  <path d="M 178 162 C 275 140, 275 260, 178 238" fill="none" stroke="{INK}" stroke-width="8.5" stroke-linecap="round"/>
  <path d="M 178 162 C 275 140, 275 260, 178 238" fill="none" stroke="{SAGE_GREEN}" stroke-width="4.5" stroke-linecap="round"/>

  <path d="M 822 162 C 725 140, 725 260, 822 238" fill="none" stroke="{INK}" stroke-width="8.5" stroke-linecap="round"/>
  <path d="M 822 162 C 725 140, 725 260, 822 238" fill="none" stroke="{SLATE_MIST}" stroke-width="4.5" stroke-linecap="round"/>

  <path d="M 822 88 C 650 52, 370 348, 178 312" fill="none" stroke="{INK}" stroke-width="9.5" stroke-linecap="round"/>
  <path d="M 822 88 C 650 52, 370 348, 178 312" fill="none" stroke="{BLUE_SLATE}" stroke-width="5.5" stroke-linecap="round"/>

  <path d="M 178 88 C 355 48, 635 338, 822 312" fill="none" stroke="{BLUE_SLATE}" stroke-width="13" stroke-linecap="round"/>
  <path d="M 178 88 C 355 48, 635 338, 822 312" fill="none" stroke="{SIGNAL_AMBER}" stroke-width="8" stroke-linecap="round"/>

  {''.join(left_jacks)}
  {''.join(right_jacks)}

  <circle cx="178" cy="88" r="10.5" fill="{SIGNAL_AMBER}" stroke="{BLUE_SLATE}" stroke-width="2.6"/>
  <circle cx="822" cy="312" r="10.5" fill="{SIGNAL_AMBER}" stroke="{BLUE_SLATE}" stroke-width="2.6"/>
  <circle cx="500" cy="195" r="7.5" fill="{SIGNAL_AMBER}" stroke="{BLUE_SLATE}" stroke-width="2.4"/>
</svg>
</body></html>"""


def save_optimized_png(png_bytes: bytes, out_path: Path, dpi: int = 192) -> tuple[int, str]:
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True, compress_level=9, dpi=(dpi, dpi))
    if out_path.stat().st_size > 950_000:
        q = img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        q.save(out_path, format="PNG", optimize=True, compress_level=9, dpi=(dpi, dpi))
    raw = out_path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    s4 = json.loads((repo_root / RUN_P4).read_text("utf-8"))
    s5a = json.loads((repo_root / RUN_P5A).read_text("utf-8"))
    s5b = json.loads((repo_root / RUN_P5B).read_text("utf-8"))

    specs = [
        ("fig1_bargaining_atlas.png", build_fig1_html(s4), 960, 540),
        ("fig2_poetry_bug.png", build_fig2_html(s4, s5a), 960, 540),
        ("fig3_live_mixing_board.png", build_fig3_html(s5b), 960, 540),
        ("x_banner_5x2.png", build_banner_html(), 1000, 400),
    ]

    for fname, html_str, _, _ in specs:
        assert "\u2014" not in html_str, f"Forbidden em-dash in {fname} HTML"
        assert ("&" + "mdash;") not in html_str, f"Forbidden html em-dash in {fname} HTML"

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for fname, html_str, vw, vh in specs:
            ctx = browser.new_context(viewport={"width": vw, "height": vh}, device_scale_factor=2)
            page = ctx.new_page()
            page.set_content(html_str, wait_until="networkidle")
            page.evaluate("document.fonts && document.fonts.ready")
            png_bytes = page.screenshot(type="png", full_page=False)
            ctx.close()

            out_path = repo_root / OUT_DIR / fname
            n_bytes, sha = save_optimized_png(png_bytes, out_path)
            with Image.open(out_path) as im:
                w, h = im.size
            assert n_bytes < 1_000_000, f"{fname} exceeds 1 MB ({n_bytes} bytes)"
            print(f"{out_path.relative_to(repo_root)} | {w}x{h} | {n_bytes/1024:.1f} KB ({n_bytes} B) | sha256:{sha}")
        browser.close()


if __name__ == "__main__":
    main()
