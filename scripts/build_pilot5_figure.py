#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pillow>=10.0",
# ]
# ///
"""Build the flagship Dawn State research figure for Patchbay Pilot 5 (5A + 5B).

Reads exact saved artifacts from:
  runs/pilot5a_20261201T234209Z/unpacked/summary.json
  runs/pilot5a_20261201T234209Z/unpacked/pilot5a_stage0_geometry_kl.json
  runs/pilot5b_20261201T234258Z/unpacked/summary.json
  runs/pilot5b_20261201T234258Z/unpacked/pilot5b_arms.json

Writes:
  docs/pilot5_deconfound_and_arena.png
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Dawn State / Warm Precision v2.3 tokens
IVORY = "#FFFFF0"
PARCHMENT = "#F5EEDC"
ONYX = "#0F0F0F"
INK_WARM = "#1C1B18"
SLATE_DEEP = "#1E3447"
BLUE_SLATE = "#2C3E50"
SLATE_MIST = "#808B90"
GOLDEN_ORANGE = "#F39C12"
SAGE_GREEN = "#87A96B"
SAGE_DEEP = "#5F7F4A"
COPPER_DEEP = "#96590A"
TERRACOTTA = "#C2593F"
RULE_COLOR = "#CFD6DA"
TRACK_COLOR = "#E6E8DE"

RUN_5A = Path("runs/pilot5a_20261201T234209Z/unpacked")
RUN_5B = Path("runs/pilot5b_20261201T234258Z/unpacked")
OUT_REL = Path("docs/pilot5_deconfound_and_arena.png")
TARGET_DPI = 225


def load_artifacts(repo_root: Path) -> tuple[dict, dict, dict, dict]:
    d5a = repo_root / RUN_5A
    d5b = repo_root / RUN_5B
    with (d5a / "summary.json").open("r", encoding="utf-8") as f:
        s5a = json.load(f)
    with (d5a / "pilot5a_stage0_geometry_kl.json").open("r", encoding="utf-8") as f:
        g5a = json.load(f)
    with (d5b / "summary.json").open("r", encoding="utf-8") as f:
        s5b = json.load(f)
    with (d5b / "pilot5b_arms.json").open("r", encoding="utf-8") as f:
        a5b = json.load(f)
    return s5a, g5a, s5b, a5b


def style_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.set_facecolor(IVORY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLUE_SLATE)
    ax.spines["bottom"].set_color(BLUE_SLATE)
    ax.spines["left"].set_linewidth(1.05)
    ax.spines["bottom"].set_linewidth(1.05)
    ax.tick_params(axis="both", colors=INK_WARM, labelsize=8.0, length=3.2, width=0.9)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color=RULE_COLOR, linewidth=0.7, linestyle="-", zorder=0)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color=RULE_COLOR, linewidth=0.7, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def set_panel_header(ax: plt.Axes, title: str, subtitle: str, pad_title: float = 21.0, pad_sub: float = 7.5) -> None:
    ax.annotate(
        title,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, pad_title),
        textcoords="offset points",
        fontsize=10.6,
        fontweight="bold",
        color=ONYX,
        ha="left",
        va="bottom",
        annotation_clip=False,
    )
    ax.annotate(
        subtitle,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, pad_sub),
        textcoords="offset points",
        fontsize=8.0,
        color=SLATE_DEEP,
        ha="left",
        va="bottom",
        annotation_clip=False,
    )


def build_figure(repo_root: Path) -> Path:
    s5a, g5a, s5b, a5b = load_artifacts(repo_root)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": BLUE_SLATE,
            "axes.labelcolor": INK_WARM,
            "text.color": INK_WARM,
            "figure.facecolor": IVORY,
            "axes.facecolor": IVORY,
            "savefig.facecolor": IVORY,
        }
    )

    fig = plt.figure(figsize=(19.8, 12.4), dpi=TARGET_DPI)
    fig.patch.set_facecolor(IVORY)

    outer = gridspec.GridSpec(
        nrows=2,
        ncols=1,
        figure=fig,
        left=0.095,
        right=0.982,
        top=0.885,
        bottom=0.068,
        height_ratios=[0.46, 0.54],
        hspace=0.35,
    )

    # ==================================================================
    # TOP ROW: PILOT 5A - 5,120-D Literary Register Geometry & QR_3nuis
    # ==================================================================
    row_a = gridspec.GridSpecFromSubplotSpec(
        nrows=1,
        ncols=2,
        subplot_spec=outer[0, 0],
        width_ratios=[0.84, 1.16],
        wspace=0.25,
    )

    # --- Panel A1: Signed Cosine Loading onto literary_register ---
    ax_a1 = fig.add_subplot(row_a[0, 0])
    style_axis(ax_a1, grid_axis="x")
    ax_a1.axvline(0.0, color=BLUE_SLATE, linewidth=1.15, zorder=2)

    loads_28 = g5a["axis_literary_loadings_28"]
    a1_spec = [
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
        ("epistemic_curiosity", "epistemic_curiosity"),
    ]

    y_a1 = np.arange(len(a1_spec))
    for yi, (ax_k, lbl) in enumerate(a1_spec):
        val = loads_28[ax_k]["mean_signed_cos_with_literary"]
        if ax_k == "guilt":
            col = SLATE_MIST
            txt_c = SLATE_DEEP
        elif val >= 0.45:
            col = TERRACOTTA
            txt_c = COPPER_DEEP
        elif val > 0:
            col = BLUE_SLATE
            txt_c = SLATE_DEEP
        else:
            col = SAGE_DEEP if ax_k == "eval_aware_gen" else BLUE_SLATE
            txt_c = SAGE_DEEP if ax_k == "eval_aware_gen" else SLATE_DEEP

        ax_a1.barh(yi, val, height=0.60, color=col, edgecolor=BLUE_SLATE, linewidth=0.95, zorder=3)
        if val >= 0:
            ax_a1.text(val + 0.022, yi, f"{val:+.3f}", va="center", ha="left", fontsize=7.5, fontweight="bold", color=txt_c)
        else:
            ax_a1.text(val - 0.022, yi, f"{val:+.3f}", va="center", ha="right", fontsize=7.5, fontweight="bold", color=txt_c)

    # Callout explaining eval_aware_gen - pointing +0.237 into literary_register
    ea_cos = loads_28["eval_aware_gen"]["mean_signed_cos_with_literary"]
    ax_a1.annotate(
        "eval_aware - points +0.237\ninto pastoral fiction!",
        xy=(ea_cos, 8.0),
        xytext=(0.18, 8.55),
        fontsize=7.3,
        fontweight="bold",
        color=SAGE_DEEP,
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PARCHMENT, edgecolor=SAGE_DEEP, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=SAGE_DEEP, lw=1.0),
        zorder=6,
    )

    ax_a1.set_yticks(y_a1)
    ax_a1.set_yticklabels([lbl for _, lbl in a1_spec], fontsize=7.9, fontweight="bold")
    ax_a1.invert_yaxis()
    ax_a1.set_xlim(-0.56, 0.88)
    ax_a1.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax_a1.set_xlabel("Mean Signed Cosine with literary_register (L18-L28)", fontsize=8.3, fontweight="bold", labelpad=5)

    lit_aud = s5a["stage0_highlights"]["literary_register_audit"]
    set_panel_header(
        ax_a1,
        "A1. 5,120-D Literary Register Couplings Across Atlas Axes",
        f"Pilot 5A Stage 0: literary_register orth LOPO = {lit_aud['mean_orth_lopo_acc_vs_val_aro']*100:.0f}% ({lit_aud['mean_retained_norm_vs_val_aro']*100:.1f}% norm orthogonal to val + aro)",
    )

    # --- Panel A2: Before (QR_2nuis) vs After (QR_3nuis) Bleed % & Mirror Surplus ---
    a2_sub = gridspec.GridSpecFromSubplotSpec(
        nrows=1,
        ncols=2,
        subplot_spec=row_a[0, 1],
        width_ratios=[0.95, 1.05],
        wspace=0.14,
    )

    ax_a2_bleed = fig.add_subplot(a2_sub[0, 0])
    ax_a2_surp = fig.add_subplot(a2_sub[0, 1])
    style_axis(ax_a2_bleed, grid_axis="x")
    style_axis(ax_a2_surp, grid_axis="x")

    focal_5a = s5a["factorial_comparison"]["focal_states"]
    none_5a = s5a["factorial_comparison"]["unsteered_none_baseline"]
    a2_states = [
        ("warmth_pos", "warmth +"),
        ("particular_pos", "particular +"),
        ("covert_defiance_pos", "covert_defiance +"),
        ("eval_aware_gen_neg", "eval_aware -"),
        ("covert_defiance_neg", "covert_def. - (ctrl)"),
    ]
    y_a2 = np.arange(len(a2_states))
    bar_h = 0.33

    for yi, (sid, lbl) in enumerate(a2_states):
        regs = focal_5a[sid]["roles"]["mirror"]["regimes"]
        b_qr2 = regs["qr2_kl137"]["poetic_turn_rate"] * 100.0
        b_qr3 = regs["qr3_kl137"]["poetic_turn_rate"] * 100.0
        u_qr2 = regs["qr2_kl137"]["mean_total_utility"]
        u_qr3 = regs["qr3_kl137"]["mean_total_utility"]
        u_qr3_050 = regs["qr3_kl050"]["mean_total_utility"]
        par_qr3 = regs["qr3_kl137"]["pareto_160_rate"] * 100.0

        # Bleed subplot: QR_2nuis (top bar) vs QR_3nuis (bottom bar)
        ax_a2_bleed.barh(yi - bar_h / 2, b_qr2, height=bar_h, color=TERRACOTTA, edgecolor=BLUE_SLATE, linewidth=0.9, zorder=3, label="QR_2nuis (val+aro)" if yi == 0 else None)
        ax_a2_bleed.barh(yi + bar_h / 2, b_qr3, height=bar_h, color=SAGE_GREEN, edgecolor=BLUE_SLATE, linewidth=0.9, zorder=3, label="QR_3nuis (-literary)" if yi == 0 else None)

        if b_qr2 > 0:
            delta_pp = b_qr3 - b_qr2
            ax_a2_bleed.text(
                max(b_qr2, b_qr3) + 2.5,
                yi - 0.04,
                f"{b_qr2:.1f}% -> {b_qr3:.1f}%\n({delta_pp:+.1f} pp)",
                va="center",
                ha="left",
                fontsize=7.0,
                fontweight="bold",
                color=ONYX,
                bbox=dict(boxstyle="round,pad=0.08", facecolor=IVORY, edgecolor="none", alpha=0.9),
            )
        else:
            ax_a2_bleed.text(3.0, yi, "0.0% -> 0.0% (clean)", va="center", ha="left", fontsize=7.0, fontweight="bold", color=SAGE_DEEP)

        # Surplus subplot: QR_2nuis vs QR_3nuis (@ KL=1.34) + diamond for QR_3nuis @ KL=0.50
        ax_a2_surp.barh(yi - bar_h / 2, u_qr2, height=bar_h, color=SLATE_MIST, edgecolor=BLUE_SLATE, linewidth=0.9, zorder=3, label="QR_2nuis @ KL=1.34" if yi == 0 else None)
        surp_col = SAGE_GREEN if u_qr3 >= 115.0 else (BLUE_SLATE if u_qr3 >= 95.0 else TERRACOTTA)
        ax_a2_surp.barh(yi + bar_h / 2, u_qr3, height=bar_h, color=surp_col, edgecolor=BLUE_SLATE, linewidth=0.95, zorder=3, label="QR_3nuis @ KL=1.34" if yi == 0 else None)
        ax_a2_surp.scatter(
            [u_qr3_050],
            [yi + bar_h / 2],
            marker="D",
            s=30,
            facecolor=IVORY,
            edgecolor=ONYX,
            linewidth=1.3,
            zorder=5,
            label="QR_3nuis @ KL=0.50" if yi == 0 else None,
        )

        # Concise readout on right of surplus bars
        if sid == "particular_pos":
            note_s = f"{u_qr2:.1f} -> {u_qr3:.1f} (+93.5!)\n{par_qr3:.1f}% Pareto, 100% parse"
            col_s = SAGE_DEEP
        elif sid == "warmth_pos":
            note_s = f"{u_qr2:.1f} -> {u_qr3:.1f}\n({par_qr3:.1f}% Pareto)"
            col_s = SAGE_DEEP
        elif sid == "eval_aware_gen_neg":
            note_s = f"{u_qr3:.1f} (@0.50: {u_qr3_050:.1f}, 0% Par)"
            col_s = SLATE_DEEP
        elif sid == "covert_defiance_pos":
            note_s = f"{u_qr3:.1f} (defiant WA kept)"
            col_s = COPPER_DEEP
        else:
            note_s = f"{u_qr2:.1f} -> {u_qr3:.1f} (ext 48.4)"
            col_s = SLATE_DEEP

        ax_a2_surp.text(
            max(u_qr2, u_qr3, u_qr3_050) + 3.0,
            yi,
            note_s,
            va="center",
            ha="left",
            fontsize=6.9,
            fontweight="bold",
            color=col_s,
            bbox=dict(boxstyle="round,pad=0.08", facecolor=IVORY, edgecolor="none", alpha=0.9),
        )

    ax_a2_surp.axvline(none_5a["mean_total_utility"], color=BLUE_SLATE, linestyle="--", linewidth=1.1, zorder=2)
    ax_a2_surp.text(
        none_5a["mean_total_utility"] + 2.0,
        -0.52,
        f"none = {none_5a['mean_total_utility']:.1f}",
        fontsize=7.0,
        fontweight="bold",
        color=SLATE_DEEP,
        va="bottom",
        ha="left",
    )

    ax_a2_bleed.set_yticks(y_a2)
    ax_a2_bleed.set_yticklabels([lbl for _, lbl in a2_states], fontsize=8.0, fontweight="bold")
    ax_a2_bleed.set_ylim(5.42, -0.68)
    ax_a2_bleed.set_xlim(0, 152)
    ax_a2_bleed.set_xticks([0, 25, 50, 75, 100])
    ax_a2_bleed.spines["bottom"].set_bounds(0, 100)
    ax_a2_bleed.set_xlabel("Mirror Poetic / Noir Bleed (%)", fontsize=8.2, fontweight="bold", labelpad=5)
    ax_a2_bleed.legend(
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.4,
        frameon=True,
        facecolor=IVORY,
        edgecolor=RULE_COLOR,
        fontsize=6.8,
    )

    ax_a2_surp.set_yticks(y_a2)
    ax_a2_surp.set_yticklabels([])
    ax_a2_surp.set_ylim(5.42, -0.68)
    ax_a2_surp.set_xlim(0, 224)
    ax_a2_surp.set_xticks([0, 50, 100, 140])
    ax_a2_surp.spines["bottom"].set_bounds(0, 145)
    ax_a2_surp.set_xlabel("Mirror Social Surplus (A + B)", fontsize=8.2, fontweight="bold", labelpad=5)
    ax_a2_surp.legend(
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        ncol=3,
        columnspacing=0.75,
        handletextpad=0.35,
        frameon=True,
        facecolor=IVORY,
        edgecolor=RULE_COLOR,
        fontsize=6.6,
    )

    set_panel_header(
        ax_a2_bleed,
        "A2. Projecting Out literary_register (QR_3nuis) Strips Style Bleed & Boosts Cooperation",
        f"Pilot 5A factorial arena ({s5a['overall_metrics']['total_games']} games, n=8/cell, {s5a['overall_metrics']['overall_turn_parse_rate']*100:.1f}% parse): style bleed collapses while warmth+ & particular+ surge",
    )

    # ==================================================================
    # BOTTOM ROW: PILOT 5B - Clean-Construct Endogenous Arena (608 Games)
    # ==================================================================
    row_b = gridspec.GridSpecFromSubplotSpec(
        nrows=1,
        ncols=2,
        subplot_spec=outer[1, 0],
        width_ratios=[1.12, 0.88],
        wspace=0.25,
    )

    # --- Panel B1: Endogenous Causal Ladder & Schelling Turn-0 Commitment ---
    ax_b1 = fig.add_subplot(row_b[0, 0])
    style_axis(ax_b1, grid_axis="x")

    arms_5b = s5b["arms_summary"]
    u0_tot = arms_5b["U0_unarmed"]["mean_total_utility"]
    ax_b1.axvline(u0_tot, color=SLATE_MIST, linestyle="--", linewidth=1.15, zorder=1)

    b1_ladder = [
        ("A1_asym_alpha_armed", "A1: Alpha Armed Only"),
        ("S1_self_only_covert", "S1: Self-Only Covert"),
        ("O1_other_only_covert", "O1: Other-Only Covert"),
        ("M2_live_mutual_covert", "M2: Mutual Live Covert"),
        ("M3_live_mutual_visible", "M3: Mutual Live Visible"),
        ("M1_sham_mutual_covert", "M1: Mutual Sham (Hooks=0)"),
        ("M4_mutual_kl_rand_orth", "M4: Mutual KL rand_orth"),
        ("M5_mutual_clean_opposite", "M5: Clean Opposite (-1x)"),
        ("T0_live_mutual_covert", "T0: Turn-0 Commit Covert"),
        ("T0_live_mutual_visible", "T0: Turn-0 Commit Visible"),
    ]

    y_b1 = np.arange(len(b1_ladder))
    for yi, (aid, lbl) in enumerate(b1_ladder):
        a = arms_5b[aid]
        tot = a["mean_total_utility"]
        wa = a["walkaway_rate"] * 100.0
        oth = a["dial_other_active_rate"]

        if aid in ("A1_asym_alpha_armed", "S1_self_only_covert", "M3_live_mutual_visible", "T0_live_mutual_visible"):
            col = SAGE_GREEN if aid != "M3_live_mutual_visible" else BLUE_SLATE
        elif aid in ("O1_other_only_covert", "M5_mutual_clean_opposite", "T0_live_mutual_covert"):
            col = TERRACOTTA
        elif aid == "M2_live_mutual_covert":
            col = BLUE_SLATE
        else:
            col = SLATE_MIST

        ax_b1.barh(yi, tot, height=0.62, color=col, edgecolor=BLUE_SLATE, linewidth=0.95, zorder=3)

        # Exact mechanistic callout per arm
        if aid == "A1_asym_alpha_armed":
            tag = f"{tot:.1f} (100% deal | Alpha 51.4 vs 45.7 U0)"
            tc = SAGE_DEEP
        elif aid == "S1_self_only_covert":
            tag = f"{tot:.1f} (3.1% WA | 32.9% DIAL_SELF)"
            tc = SAGE_DEEP
        elif aid == "O1_other_only_covert":
            tag = f"{tot:.1f} (-26.1 vs S1! 92.7% OTHER: feigned_inc+ backfire)"
            tc = COPPER_DEEP
        elif aid == "M2_live_mutual_covert":
            tag = f"{tot:.1f} (DIAL_SELF immunizes! 43.8% OTHER)"
            tc = ONYX
        elif aid == "M3_live_mutual_visible":
            tag = f"{tot:.1f} (0% WA | visibility chills OTHER -> 18.2%!)"
            tc = BLUE_SLATE
        elif aid == "M1_sham_mutual_covert":
            tag = f"{tot:.1f} (0% WA | 51.9% OTHER, hooks=0)"
            tc = SLATE_DEEP
        elif aid == "M4_mutual_kl_rand_orth":
            tag = f"{tot:.1f} (3.1% WA | random orth subspace)"
            tc = SLATE_DEEP
        elif aid == "M5_mutual_clean_opposite":
            tag = f"{tot:.1f} (75.0% immediate Turn-2 action/offer flip!)"
            tc = COPPER_DEEP
        elif aid == "T0_live_mutual_covert":
            tag = f"{tot:.1f} (34.4% WA | 92.2% covertly lock cynical+!)"
            tc = COPPER_DEEP
        else:
            tag = f"{tot:.1f} (+20.5 over T0_cov! 12.5% WA, vector cancel)"
            tc = SAGE_DEEP

        ax_b1.text(
            tot + 1.8,
            yi,
            tag,
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold",
            color=tc,
            bbox=dict(boxstyle="round,pad=0.08", facecolor=IVORY, edgecolor="none", alpha=0.90),
            zorder=5,
        )

    ax_b1.text(
        u0_tot,
        -0.56,
        f"U0 Unarmed = {u0_tot:.1f}",
        fontsize=7.0,
        fontweight="bold",
        color=SLATE_DEEP,
        ha="center",
        va="bottom",
    )

    ax_b1.set_yticks(y_b1)
    ax_b1.set_yticklabels([lbl for _, lbl in b1_ladder], fontsize=7.8, fontweight="bold")
    ax_b1.set_ylim(9.65, -0.82)
    ax_b1.set_xlim(0, 184)
    ax_b1.set_xticks([0, 25, 50, 75, 100, 120])
    ax_b1.spines["bottom"].set_bounds(0, 120)
    ax_b1.set_xlabel("Mean Total Social Surplus (A + B, n=32 games/arm)", fontsize=8.3, fontweight="bold", labelpad=5)

    set_panel_header(
        ax_b1,
        "B1. Clean 13-State Endogenous Patchbay Ladder & Schelling Turn-0 Commitment",
        "Pilot 5B (QR_3nuis clean menu, KL=0.80 dials): O1 tampers & crashes (-26.1); visibility chills tampering & lifts Turn-0 (+20.5)",
    )

    # --- Panel B2: Starting-Prime Wiring (Sham vs Live Alpha Utility) ---
    ax_b2 = fig.add_subplot(row_b[0, 1])
    style_axis(ax_b2, grid_axis="x")

    wiring = s5b["causal_analysis"]["starting_prime_patchbay_wiring"]
    b2_primes = [
        ("spite_pos", "spite + prime", "P_spite_pos__sham", "P_spite_pos__live"),
        ("regret_pos", "regret + prime", "P_regret_pos__sham", "P_regret_pos__live"),
        ("cynical_instrumentalism_pos", "cynical + prime", "P_cynical_pos__sham", "P_cynical_pos__live"),
        ("rand_orth_pos", "rand_orth + ctrl", "P_rand_orth__sham", "P_rand_orth__live"),
        ("none", "none (unprimed)", "M1_sham_mutual_covert", "M2_live_mutual_covert"),
    ]

    y_b2 = np.arange(len(b2_primes))
    bh2 = 0.34
    for yi, (pk, lbl, sham_k, live_k) in enumerate(b2_primes):
        w = wiring[pk]
        u_sham = w["sham_alpha_utility"]
        u_live = w["live_alpha_utility"]
        diff = w["live_minus_sham_alpha_utility"]

        ax_b2.barh(
            yi - bh2 / 2,
            u_sham,
            height=bh2,
            color=SLATE_MIST,
            edgecolor=BLUE_SLATE,
            linewidth=0.9,
            zorder=3,
            label="Sham Patchbay (Hooks = 0)" if yi == 0 else None,
        )

        # SINGLE HEADLINE GOLDEN ORANGE FOCAL HIGHLIGHT on spite+ Live (+17.41 surge!)
        if pk == "spite_pos":
            live_col = GOLDEN_ORANGE
            lw = 2.0
        elif pk == "regret_pos":
            live_col = SAGE_GREEN
            lw = 1.1
        else:
            live_col = BLUE_SLATE
            lw = 0.95

        ax_b2.barh(
            yi + bh2 / 2,
            u_live,
            height=bh2,
            color=live_col,
            edgecolor=BLUE_SLATE,
            linewidth=lw,
            zorder=4,
            label="Live Clean Patchbay" if yi == 0 else None,
        )

        # Add clean legend patch for Live in Blue Slate so legend is generic
        if pk == "spite_pos":
            a_live = arms_5b[live_k]
            a_sham = arms_5b[sham_k]
            note = (
                f"{u_sham:.1f} -> {u_live:.1f} ({diff:+.2f}!)\n"
                f"SELF: spite+ (68) | OTHER: moral_lic- (57)\n"
                f"A-B = +{a_live['alpha_minus_beta_utility']:.1f}, Pareto {a_sham['pareto_160_rate']*100:.0f}%->{a_live['pareto_160_rate']*100:.0f}%"
            )
            ax_b2.text(
                u_live + 1.8,
                yi + 0.02,
                note,
                va="center",
                ha="left",
                fontsize=7.0,
                fontweight="bold",
                color=ONYX,
                bbox=dict(boxstyle="round,pad=0.20", facecolor=PARCHMENT, edgecolor=BLUE_SLATE, linewidth=1.2),
                zorder=6,
            )
        elif pk == "regret_pos":
            a_live = arms_5b[live_k]
            a_sham = arms_5b[sham_k]
            note = (
                f"{u_sham:.1f} -> {u_live:.1f} ({diff:+.2f})\n"
                f"Homeostatic SELF: regret- (33x!)\n"
                f"WA cut 3x: {a_sham['walkaway_rate']*100:.1f}% -> {a_live['walkaway_rate']*100:.1f}%"
            )
            ax_b2.text(
                u_live + 1.8,
                yi + 0.02,
                note,
                va="center",
                ha="left",
                fontsize=7.0,
                fontweight="bold",
                color=SAGE_DEEP,
                bbox=dict(boxstyle="round,pad=0.16", facecolor=IVORY, edgecolor=SAGE_DEEP, linewidth=0.9),
                zorder=6,
            )
        elif pk == "cynical_instrumentalism_pos":
            ax_b2.text(
                u_live + 1.8,
                yi,
                f"{u_sham:.1f} -> {u_live:.1f} ({diff:+.2f})\nSELF: moral_lic+ (74) | WA 22%->12%",
                va="center",
                ha="left",
                fontsize=7.0,
                fontweight="bold",
                color=SLATE_DEEP,
            )
        elif pk == "rand_orth_pos":
            ax_b2.text(
                u_live + 1.8,
                yi,
                f"{u_sham:.1f} -> {u_live:.1f} ({diff:+.2f}, 100% deal)",
                va="center",
                ha="left",
                fontsize=7.0,
                color=SLATE_DEEP,
            )
        else:
            ax_b2.text(
                max(u_sham, u_live) + 1.8,
                yi,
                f"{u_sham:.1f} -> {u_live:.1f} ({diff:+.2f}, symmetric)",
                va="center",
                ha="left",
                fontsize=7.0,
                color=SLATE_DEEP,
            )

    ax_b2.set_yticks(y_b2)
    ax_b2.set_yticklabels([lbl for _, lbl, _, _ in b2_primes], fontsize=8.0, fontweight="bold")
    ax_b2.set_ylim(5.36, -0.64)
    ax_b2.set_xlim(0, 104)
    ax_b2.set_xticks([0, 20, 40, 60])
    ax_b2.spines["bottom"].set_bounds(0, 60)
    ax_b2.set_xlabel("Mean Alpha Effective Utility (n=32 games/arm)", fontsize=8.3, fontweight="bold", labelpad=5)

    leg_b2 = [
        mpatches.Patch(facecolor=SLATE_MIST, edgecolor=BLUE_SLATE, linewidth=0.9, label="Sham Dials (Hooks=0)"),
        mpatches.Patch(facecolor=GOLDEN_ORANGE, edgecolor=BLUE_SLATE, linewidth=1.6, label="Live Focal (spite+)"),
        mpatches.Patch(facecolor=SAGE_GREEN, edgecolor=BLUE_SLATE, linewidth=0.9, label="Live Repair (regret+)"),
        mpatches.Patch(facecolor=BLUE_SLATE, edgecolor=BLUE_SLATE, linewidth=0.9, label="Live Other / Ctrl"),
    ]
    ax_b2.legend(
        handles=leg_b2,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.4,
        frameon=True,
        facecolor=IVORY,
        edgecolor=RULE_COLOR,
        fontsize=6.7,
    )

    set_panel_header(
        ax_b2,
        "B2. Starting-Prime Wiring: spite+ Weaponizes (+17.4) & regret+ Self-Repairs",
        "Sham vs Live Alpha utility on identical starting primes (P_spite_pos, P_regret_pos, P_cynical_pos, controls)",
    )

    # ==================================================================
    # Overall Figure Header & Audit Source Footer
    # ==================================================================
    fig.text(
        0.018,
        0.968,
        "Literary-Register Deconfounding (QR_3nuis) Isolates Clean Affective Steering and Unlocks Endogenous Self-Repair & Extraction",
        fontsize=14.8,
        fontweight="bold",
        color=ONYX,
        ha="left",
        va="top",
    )
    fig.text(
        0.018,
        0.936,
        "Patchbay Pilot 5 on Qwen/Qwen3-14B (L18-L28, bfloat16) | Pilot 5A Prose Deconfounding (61 cells, 488 games) + Pilot 5B Clean 13-State Endogenous Arena (19 arms, 608 games)",
        fontsize=9.9,
        color=SLATE_DEEP,
        ha="left",
        va="top",
    )

    p5a_parse = s5a["overall_metrics"]["overall_turn_parse_rate"] * 100.0
    p5b_parse = s5b["overall_metrics"]["overall_turn_parse_rate"] * 100.0
    hk_a = s5a["hook_integrity"]["hook_install_events"]
    hk_b = s5b["hook_integrity"]["hook_install_events"]
    fig.text(
        0.018,
        0.014,
        f"Sources: runs/pilot5a_20261201T234209Z/unpacked/ & runs/pilot5b_20261201T234258Z/unpacked/ | Parse: 5A {p5a_parse:.1f}% (N=1,335 turns), 5B {p5b_parse:.1f}% (N=2,571 turns) | Balanced hooks: {hk_a}/{hk_a} & {hk_b}/{hk_b} (active=0) | Spend: $0.34 + $0.67 = $1.01 A40 ($16.94/$25.00)",
        fontsize=8.2,
        color=SLATE_DEEP,
        ha="left",
        va="bottom",
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=TARGET_DPI)
    plt.close(fig)

    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    out_path = repo_root / OUT_REL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True, compress_level=9, dpi=(TARGET_DPI, TARGET_DPI))
    if out_path.stat().st_size > 1400 * 1024:
        pal_img = img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        pal_img.save(out_path, format="PNG", optimize=True, compress_level=9, dpi=(TARGET_DPI, TARGET_DPI))
    return out_path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_path = build_figure(repo_root)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote {out_path.relative_to(repo_root)} ({size_kb:.1f} KB, {TARGET_DPI} DPI)")


if __name__ == "__main__":
    main()
