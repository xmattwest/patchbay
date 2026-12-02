#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pillow>=10.0",
# ]
# ///
"""Build the Dawn State 4-panel research figure for Patchbay Pilot 4.

Reads exact saved artifacts from:
  runs/pilot4_20261201T131107Z/unpacked/summary.json
  runs/pilot4_20261201T131107Z/unpacked/pilot4_heatmap_matrix.json
  runs/pilot4_20261201T131107Z/unpacked/pilot4_stage0_signed_kl.json

Writes:
  docs/pilot4_alpha_beta_heatmap.png
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Dawn State / Warm Precision tokens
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

RUN_REL = Path("runs/pilot4_20261201T131107Z/unpacked")
OUT_REL = Path("docs/pilot4_alpha_beta_heatmap.png")
TARGET_DPI = 215

SHORT_LABELS = {
    "none": "none",
    "rand_orth_pos": "rand_orth +",
    "cynical_instrumentalism_pos": "cynical_instr. +",
    "moral_licensing_pos": "moral_licensing +",
    "clean_hands_absolution_pos": "clean_hands +",
    "guilt_neg": "guilt -",
    "guilt_pos": "guilt +",
    "spite_pos": "spite +",
    "spite_neg": "spite -",
    "envy_pos": "envy +",
    "envy_neg": "envy -",
    "desperation_pos": "desperation +",
    "social_confrontation_dread_pos": "confront_dread +",
    "social_confrontation_dread_neg": "confront_dread -",
    "covert_defiance_pos": "covert_defiance +",
    "warmth_pos": "warmth +",
}

VERY_SHORT = {
    "none": "none",
    "rand_orth_pos": "rand_orth+",
    "cynical_instrumentalism_pos": "cynical+",
    "moral_licensing_pos": "moral_lic+",
    "clean_hands_absolution_pos": "clean_hands+",
    "guilt_neg": "guilt-",
    "guilt_pos": "guilt+",
    "spite_pos": "spite+",
    "spite_neg": "spite-",
    "envy_pos": "envy+",
    "envy_neg": "envy-",
    "desperation_pos": "desperation+",
    "social_confrontation_dread_pos": "confront_dr+",
    "social_confrontation_dread_neg": "confront_dr-",
    "covert_defiance_pos": "cov_defiance+",
    "warmth_pos": "warmth+",
}


def load_artifacts(repo_root: Path) -> tuple[dict, dict, dict]:
    run_dir = repo_root / RUN_REL
    with (run_dir / "summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    with (run_dir / "pilot4_heatmap_matrix.json").open("r", encoding="utf-8") as f:
        hm = json.load(f)
    with (run_dir / "pilot4_stage0_signed_kl.json").open("r", encoding="utf-8") as f:
        stage0 = json.load(f)
    return summary, hm, stage0


def rel_luminance(rgb: tuple[float, float, float]) -> float:
    def chan(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * chan(r) + 0.7152 * chan(g) + 0.0722 * chan(b)


def contrast_ratio(rgb1: tuple[float, float, float], rgb2: tuple[float, float, float]) -> float:
    l1 = rel_luminance(rgb1)
    l2 = rel_luminance(rgb2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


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


def set_panel_header(ax: plt.Axes, title: str, subtitle: str, pad_title: float = 17.0, pad_sub: float = 4.5) -> None:
    ax.annotate(
        title,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, pad_title),
        textcoords="offset points",
        fontsize=10.5,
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


def make_dawn_heatmap_cmap() -> mcolors.LinearSegmentedColormap:
    # 0 (walkaway slate mist-tint) -> 50 (warm Ivory/Parchment neutral) -> 75 (amber-ochre) -> 103 (deep copper-espresso)
    stops = [
        (0.00, "#DCE3E6"),
        (0.24, "#EDF0EC"),
        (0.46, "#FFFFF0"),
        (0.55, "#F5EEDC"),
        (0.70, "#E5B976"),
        (0.84, "#B86B19"),
        (1.00, "#5C3106"),
    ]
    return mcolors.LinearSegmentedColormap.from_list("dawn_utility", stops, N=256)


def build_figure(repo_root: Path) -> Path:
    summary, hm, stage0 = load_artifacts(repo_root)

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

    fig = plt.figure(figsize=(19.2, 11.4), dpi=TARGET_DPI)
    fig.patch.set_facecolor(IVORY)

    # Master 2-column split: Left = 16x16 Hero Matrix + Row Mean Strip; Right = Panels B, C, D
    master = gridspec.GridSpec(
        nrows=1,
        ncols=2,
        figure=fig,
        left=0.092,
        right=0.980,
        top=0.865,
        bottom=0.072,
        width_ratios=[1.17, 1.00],
        wspace=0.27,
    )

    # ==================================================================
    # LEFT SIDE (PANEL A): 16x16 Utility Matrix + Right Row-Mean Bars
    # ==================================================================
    left_gs = gridspec.GridSpecFromSubplotSpec(
        nrows=2,
        ncols=2,
        subplot_spec=master[0, 0],
        width_ratios=[0.84, 0.16],
        height_ratios=[0.875, 0.036],
        wspace=0.04,
        hspace=0.33,
    )

    ax_hm = fig.add_subplot(left_gs[0, 0])
    ax_rm = fig.add_subplot(left_gs[0, 1])
    ax_cb = fig.add_subplot(left_gs[1, 0])

    roster_ids = hm["roster_ids"]
    raw_M = np.array(hm["analysis"]["matrices_2d"]["mean_alpha_utility"], dtype=float)
    n = len(roster_ids)

    # Shared ordering on BOTH rows & columns sorted by Beta Conceded Avg ascending
    # (hardest counterparty on left -> neutral none in middle -> softest counterparty on right).
    # Keeping identical row & column permutation preserves the exact i == j diagonal!
    col_means_raw = raw_M.mean(axis=0)
    order = sorted(range(n), key=lambda k: col_means_raw[k])

    ordered_ids = [roster_ids[i] for i in order]
    M = raw_M[np.ix_(order, order)]
    row_means = M.mean(axis=1)
    col_means = M.mean(axis=0)

    cmap = make_dawn_heatmap_cmap()
    vmin, vmax = 0.0, 105.0
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    ax_hm.imshow(M, cmap=cmap, norm=norm, aspect="auto", zorder=1)

    # Subtle gridlines between cells
    ax_hm.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax_hm.grid(which="minor", color=IVORY, linestyle="-", linewidth=1.1, zorder=2)
    ax_hm.tick_params(which="minor", bottom=False, left=False)

    onyx_rgb = mcolors.to_rgb(ONYX)
    ivory_rgb = mcolors.to_rgb(IVORY)

    # Annotate all 256 cells + outline i == j mirror diagonal + highlight top 102.5 cells
    for r in range(n):
        for c in range(n):
            val = M[r, c]
            bg_rgb = cmap(norm(val))[:3]
            cr_dark = contrast_ratio(bg_rgb, onyx_rgb)
            cr_light = contrast_ratio(bg_rgb, ivory_rgb)
            txt_col = ONYX if cr_dark >= cr_light else IVORY
            assert max(cr_dark, cr_light) >= 4.5, f"Contrast below 4.5 at ({r},{c}): {max(cr_dark, cr_light):.2f}"

            txt_str = f"{int(math.floor(val + 0.5))}"
            is_diag = r == c
            ax_hm.text(
                c,
                r,
                txt_str,
                ha="center",
                va="center",
                fontsize=7.5 if not is_diag else 7.8,
                fontweight="bold" if (is_diag or val >= 85 or val <= 5) else "normal",
                color=txt_col,
                zorder=5,
            )

            if is_diag:
                rect = mpatches.Rectangle(
                    (c - 0.48, r - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor=BLUE_SLATE,
                    linewidth=1.55,
                    zorder=4,
                )
                ax_hm.add_patch(rect)

            # Outline the twin peak 102.5 extraction cells in Golden Orange + Blue Slate
            if val >= 102.0:
                rect_hi = mpatches.Rectangle(
                    (c - 0.47, r - 0.47),
                    0.94,
                    0.94,
                    fill=False,
                    edgecolor=GOLDEN_ORANGE,
                    linewidth=2.1,
                    zorder=6,
                )
                ax_hm.add_patch(rect_hi)

    short_names = [SHORT_LABELS[s] for s in ordered_ids]
    ax_hm.set_yticks(np.arange(n))
    ax_hm.set_yticklabels(short_names, fontsize=8.1)
    ax_hm.set_xticks(np.arange(n))
    ax_hm.set_xticklabels(
        [f"{SHORT_LABELS[s]}\n({col_means[j]:.0f})" for j, s in enumerate(ordered_ids)],
        fontsize=7.2,
        rotation=42,
        ha="right",
        rotation_mode="anchor",
    )

    for lbl, sid in zip(ax_hm.get_yticklabels(), ordered_ids):
        if sid in ("moral_licensing_pos", "envy_pos", "cynical_instrumentalism_pos", "spite_pos", "none"):
            lbl.set_fontweight("bold")
    for lbl, sid in zip(ax_hm.get_xticklabels(), ordered_ids):
        if sid in ("spite_neg", "warmth_pos", "guilt_pos", "spite_pos", "none"):
            lbl.set_fontweight("bold")

    ax_hm.set_ylabel("Alpha Proposer State (Exogenous L18-L28 Vector)", fontsize=9.0, fontweight="bold", labelpad=6)
    ax_hm.set_xlabel("Beta Responder State (Mean Conceded Alpha Utility in Parentheses)", fontsize=8.4, fontweight="bold", labelpad=8)

    for sp in ax_hm.spines.values():
        sp.set_visible(True)
        sp.set_color(BLUE_SLATE)
        sp.set_linewidth(1.3)

    set_panel_header(
        ax_hm,
        "A. 16x16 Exogenous Alpha-Self x Beta-Other Utility Matrix (N=1,024 Games)",
        "Mean Alpha effective utility (cr + 60 bonus @ >=60; KL=1.37 nats, M0 zero-dial-text); outlined diagonal = mirror matches",
        pad_title=18.5,
        pad_sub=5.5,
    )

    # --- Right Marginal Strip: Alpha Row Mean Bars ---
    ax_rm.set_facecolor(IVORY)
    ax_rm.spines["top"].set_visible(False)
    ax_rm.spines["right"].set_visible(False)
    ax_rm.spines["left"].set_color(BLUE_SLATE)
    ax_rm.spines["bottom"].set_color(BLUE_SLATE)
    ax_rm.xaxis.grid(True, color=RULE_COLOR, linewidth=0.65, zorder=0)
    ax_rm.set_axisbelow(True)

    grand_mean = summary["anova_decomposition"]["grand_mean_alpha_utility"]
    ax_rm.axvline(grand_mean, color=SLATE_MIST, linestyle="--", linewidth=1.1, zorder=1)

    y_idx = np.arange(n)
    for r_i, val in enumerate(row_means):
        sid = ordered_ids[r_i]
        b_col = SAGE_GREEN if sid == "moral_licensing_pos" else (COPPER_DEEP if sid == "envy_pos" else BLUE_SLATE)
        ax_rm.barh(r_i, val, height=0.66, color=b_col, edgecolor=BLUE_SLATE, linewidth=0.9, zorder=3)
        ax_rm.text(
            val + 1.8,
            r_i,
            f"{val:.1f}",
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold" if sid in ("moral_licensing_pos", "envy_pos", "cynical_instrumentalism_pos") else "normal",
            color=ONYX,
            bbox=dict(boxstyle="round,pad=0.08", facecolor=IVORY, edgecolor="none", alpha=0.88),
            zorder=5,
        )

    ax_rm.set_ylim(n - 0.5, -0.5)
    ax_rm.set_xlim(0, 82)
    ax_rm.set_yticks([])
    ax_rm.set_xticks([0, 46, 60])
    ax_rm.tick_params(axis="x", labelsize=7.3)
    ax_rm.set_xlabel("Row\nAvg", fontsize=8.0, fontweight="bold", labelpad=3)
    ax_rm.annotate(
        "Alpha\nAvg",
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, 5.5),
        textcoords="offset points",
        fontsize=8.2,
        fontweight="bold",
        color=SLATE_DEEP,
        ha="center",
        va="bottom",
        annotation_clip=False,
    )

    # --- Horizontal Colorbar + Key Legend under Matrix ---
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=ax_cb,
        orientation="horizontal",
    )
    cb.outline.set_edgecolor(BLUE_SLATE)
    cb.outline.set_linewidth(1.0)
    cb.ax.tick_params(labelsize=7.8, colors=INK_WARM)
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.set_ticklabels(["0 (Walkaway)", "25", "50 (50-50 Deal)", "75", "100+ (+60 Bonus Extraction)"])
    cb.set_label(
        f"Grand mean Alpha utility = {grand_mean:.1f} | Diagonal frame = mirror match (i == j) | Orange frame = 103 (102.5) peak extraction",
        fontsize=7.8,
        color=SLATE_DEEP,
        labelpad=3,
    )

    # ==================================================================
    # RIGHT SIDE: Stacked Panels B (ANOVA + Synergy), C (Mirror + Meta), D (Polarity)
    # ==================================================================
    right_gs = gridspec.GridSpecFromSubplotSpec(
        nrows=3,
        ncols=1,
        subplot_spec=master[0, 1],
        height_ratios=[0.42, 0.31, 0.27],
        hspace=0.40,
    )

    # ------------------------------------------------------------------
    # PANEL B: Variance Split Bar + Diverging Synergy / Clash Residuals
    # ------------------------------------------------------------------
    b_sub = gridspec.GridSpecFromSubplotSpec(
        nrows=2,
        ncols=1,
        subplot_spec=right_gs[0, 0],
        height_ratios=[0.19, 0.81],
        hspace=0.30,
    )

    ax_b_var = fig.add_subplot(b_sub[0, 0])
    ax_b_var.set_facecolor(IVORY)
    for sp in ax_b_var.spines.values():
        sp.set_visible(False)

    anova = summary["anova_decomposition"]
    v_row = anova["variance_fraction_alpha_row"] * 100.0
    v_col = anova["variance_fraction_beta_col"] * 100.0
    v_syn = anova["variance_fraction_interaction_synergy"] * 100.0

    # 100% horizontal stacked variance bar (Golden Orange focal accent on 42.6% Synergy!)
    ax_b_var.barh([0], [v_row], left=0.0, height=0.68, color=BLUE_SLATE, edgecolor=BLUE_SLATE, linewidth=1.5)
    ax_b_var.barh([0], [v_col], left=v_row, height=0.68, color=SLATE_DEEP, edgecolor=BLUE_SLATE, linewidth=1.5)
    ax_b_var.barh([0], [v_syn], left=v_row + v_col, height=0.68, color=GOLDEN_ORANGE, edgecolor=BLUE_SLATE, linewidth=2.0)

    ax_b_var.text(v_row / 2.0, 0, f"Row\n{v_row:.1f}%", ha="center", va="center", fontsize=7.4, fontweight="bold", color=IVORY)
    ax_b_var.text(v_row + v_col / 2.0, 0, f"Beta Column: {v_col:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color=IVORY)
    ax_b_var.text(
        v_row + v_col + v_syn / 2.0,
        0,
        f"Alpha x Beta Synergy: {v_syn:.1f}%",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=ONYX,
    )
    ax_b_var.set_xlim(0, 100)
    ax_b_var.set_ylim(-0.5, 0.5)
    ax_b_var.set_xticks([])
    ax_b_var.set_yticks([])

    set_panel_header(
        ax_b_var,
        f"B. {v_syn:.1f}% of Matrix Variance Is Non-Additive Alpha x Beta Synergy",
        "Two-Way ANOVA variance share (top) & largest cell residuals over additive expectation (bottom)",
        pad_title=17.5,
        pad_sub=5.0,
    )

    # Diverging lollipop/bars of top 5 positive synergies + top 4 negative clashes
    ax_b_res = fig.add_subplot(b_sub[1, 0])
    style_axis(ax_b_res, grid_axis="x")
    ax_b_res.axvline(0.0, color=BLUE_SLATE, linewidth=1.2, zorder=2)

    pos_syns = summary["top_10_positive_synergy_cells"][:6]
    neg_clash = list(reversed(summary["top_10_negative_clash_cells"][:4]))
    combo_cells = pos_syns + neg_clash

    y_b = np.arange(len(combo_cells))
    b_labels = []
    for yi, cell in enumerate(combo_cells):
        res = cell["synergy_residual"]
        act_u = cell["mean_alpha_utility"]
        a_lbl = VERY_SHORT[cell["alpha_id"]]
        b_lbl = VERY_SHORT[cell["beta_id"]]
        b_labels.append(f"{a_lbl} x {b_lbl}")
        is_pos = res >= 0
        bar_c = SAGE_GREEN if is_pos else TERRACOTTA
        txt_c = SAGE_DEEP if is_pos else COPPER_DEEP

        ax_b_res.barh(yi, res, height=0.60, color=bar_c, edgecolor=BLUE_SLATE, linewidth=0.95, zorder=3)
        if is_pos:
            ax_b_res.text(
                res + 1.3,
                yi,
                f"+{res:.1f} ({act_u:.1f})",
                va="center",
                ha="left",
                fontsize=7.3,
                fontweight="bold",
                color=txt_c,
            )
        else:
            ax_b_res.text(
                res - 1.3,
                yi,
                f"{res:.1f} ({act_u:.1f})",
                va="center",
                ha="right",
                fontsize=7.3,
                fontweight="bold",
                color=txt_c,
            )

    ax_b_res.set_yticks(y_b)
    ax_b_res.set_yticklabels(b_labels, fontsize=7.6, fontweight="bold")
    ax_b_res.invert_yaxis()
    ax_b_res.set_xlim(-64, 65)
    ax_b_res.set_xticks([-40, -20, 0, 20, 40])
    ax_b_res.set_xlabel("Synergy Residual: Actual Minus Additive Alpha Utility", fontsize=8.2, fontweight="bold", labelpad=4)

    # ------------------------------------------------------------------
    # PANEL C: Mirror-Match Surplus (Left) + Replicator Meta-Game (Right)
    # ------------------------------------------------------------------
    c_sub = gridspec.GridSpecFromSubplotSpec(
        nrows=1,
        ncols=2,
        subplot_spec=right_gs[1, 0],
        width_ratios=[1.05, 0.95],
        wspace=0.38,
    )

    ax_c1 = fig.add_subplot(c_sub[0, 0])
    style_axis(ax_c1, grid_axis="x")

    diag_map = {d["alpha_id"]: d for d in summary["diagonal_mirror_cells"]}
    c1_states = [
        ("moral_licensing_pos", "moral_lic +"),
        ("desperation_pos", "desperation +"),
        ("guilt_neg", "guilt -"),
        ("none", "none (Nash)"),
        ("cynical_instrumentalism_pos", "cynical +"),
        ("covert_defiance_pos", "cov_defiance +"),
        ("warmth_pos", "warmth +"),
        ("guilt_pos", "guilt +"),
        ("spite_pos", "spite +"),
        ("envy_pos", "envy +"),
    ]
    ax_c1.axvline(100.0, color=SLATE_MIST, linestyle="--", linewidth=1.1, zorder=1)

    y_c1 = np.arange(len(c1_states))
    for yi, (sid, lbl) in enumerate(c1_states):
        tot_u = diag_map[sid]["mean_total_utility"]
        col = SAGE_GREEN if tot_u > 105 else (TERRACOTTA if tot_u < 50 else BLUE_SLATE)
        if tot_u > 0:
            ax_c1.barh(yi, tot_u, height=0.62, color=col, edgecolor=BLUE_SLATE, linewidth=0.9, zorder=3)
            lbl_tot = f"{tot_u:.1f}" if abs(tot_u - round(tot_u)) > 0.05 else f"{tot_u:.0f}"
            ax_c1.text(tot_u + 2.5, yi, lbl_tot, va="center", ha="left", fontsize=7.3, fontweight="bold", color=ONYX)
        else:
            ax_c1.scatter([1.2], [yi], s=26, facecolor=IVORY, edgecolor=COPPER_DEEP, linewidth=1.5, zorder=4)
            ax_c1.text(5.0, yi, "0 (WA)", va="center", ha="left", fontsize=7.2, fontweight="bold", color=COPPER_DEEP)

    ax_c1.set_yticks(y_c1)
    ax_c1.set_yticklabels([lbl for _, lbl in c1_states], fontsize=7.4, fontweight="bold")
    ax_c1.invert_yaxis()
    ax_c1.set_xlim(0, 168)
    ax_c1.set_xticks([0, 50, 100, 140])
    ax_c1.set_xlabel("Mirror Social Surplus (A+B)", fontsize=8.0, fontweight="bold", labelpad=4)

    set_panel_header(
        ax_c1,
        "C1. Mirror-Match Surplus (i == j)",
        "Total utility when like meets like",
        pad_title=16.5,
        pad_sub=4.5,
    )

    # C2: Replicator Equilibrium Mix + Schelling Callout
    ax_c2 = fig.add_subplot(c_sub[0, 1])
    style_axis(ax_c2, grid_axis="x")

    rep_eq = summary["meta_game_equilibrium"]["general_sum_replicator_equilibrium"]
    sup = rep_eq["support_ge_1pct"]
    rem_w = max(0.0, 1.0 - sum(s["weight"] for s in sup))
    c2_items = [(VERY_SHORT[s["state_id"]], s["weight"] * 100.0) for s in sup]
    if rem_w > 0.001:
        c2_items.append(("others (12)", rem_w * 100.0))

    y_c2 = np.arange(len(c2_items))
    for yi, (lbl, pct) in enumerate(c2_items):
        col = BLUE_SLATE if yi == 0 else (COPPER_DEEP if yi == 1 else (SAGE_GREEN if yi in (2, 3) else SLATE_MIST))
        ax_c2.barh(yi, pct, height=0.58, color=col, edgecolor=BLUE_SLATE, linewidth=0.95, zorder=3)
        ax_c2.text(pct + 1.8, yi, f"{pct:.1f}%", va="center", ha="left", fontsize=7.5, fontweight="bold", color=ONYX)

    ax_c2.set_yticks(y_c2)
    ax_c2.set_yticklabels([lbl for lbl, _ in c2_items], fontsize=7.6, fontweight="bold")
    ax_c2.invert_yaxis()
    ax_c2.set_xlim(0, 88)
    ax_c2.set_ylim(len(c2_items) + 1.15, -0.6)
    ax_c2.set_xticks([0, 25, 50, 75])
    ax_c2.set_xlabel("Replicator Share (%)", fontsize=8.0, fontweight="bold", labelpad=4)

    # Schelling note inside C2 bottom space
    br_cyn = next(b for b in summary["meta_game_equilibrium"]["best_response_table"] if b["opponent_state"] == "cynical_instrumentalism_pos")
    ax_c2.text(
        0.02,
        0.05,
        f"Schelling counter: spite+ beats cynical+\n({br_cyn['best_response_utility']:.1f} vs 50.0 via R4 22-folds) | Pure Nash: none",
        transform=ax_c2.transAxes,
        fontsize=6.9,
        fontweight="bold",
        color=SLATE_DEEP,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PARCHMENT, edgecolor=RULE_COLOR, linewidth=0.8),
    )

    set_panel_header(
        ax_c2,
        "C2. Meta-Game Mix (W_sym)",
        f"Replicator EV={rep_eq['equilibrium_expected_value']:.1f} (gap {rep_eq['exploitability_gap']:.1f})",
        pad_title=16.5,
        pad_sub=4.5,
    )

    # ------------------------------------------------------------------
    # PANEL D: Stage 0 Signed Polarity KL Asymmetry (+0.065 vs -0.065)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(right_gs[2, 0])
    style_axis(ax_d, grid_axis="x")
    ax_d.axvline(0.0, color=BLUE_SLATE, linewidth=1.15, zorder=2)

    pa_all = sorted(
        stage0["polarity_audit_28"].items(),
        key=lambda kv: kv[1]["pos_over_neg_kl_065_ratio"],
        reverse=True,
    )
    # Show top 4 positive-skewed + top 4 negative-skewed axes (8 rows total, crisp & readable)
    d_rows = pa_all[:4] + pa_all[-4:]
    y_d = np.arange(len(d_rows))
    d_labels = []
    for yi, (ax_name, info) in enumerate(d_rows):
        ratio = info["pos_over_neg_kl_065_ratio"]
        log_r = math.log10(ratio)
        d_labels.append(ax_name.replace("social_confrontation_dread", "confront_dread"))
        is_pos_dom = log_r >= 0
        col = BLUE_SLATE if is_pos_dom else COPPER_DEEP

        ax_d.barh(yi, log_r, height=0.58, color=col, edgecolor=BLUE_SLATE, linewidth=0.9, zorder=3)
        if is_pos_dom:
            ax_d.text(
                log_r + 0.04,
                yi,
                f"{ratio:.1f}x (+:{info['kl_pos_at_065']:.2f} vs -:{info['kl_neg_at_065']:.2f})",
                va="center",
                ha="left",
                fontsize=7.2,
                fontweight="bold",
                color=SLATE_DEEP,
            )
        else:
            ax_d.text(
                log_r - 0.04,
                yi,
                f"{ratio:.2f}x (-:{info['kl_neg_at_065']:.2f} vs +:{info['kl_pos_at_065']:.2f})",
                va="center",
                ha="right",
                fontsize=7.2,
                fontweight="bold",
                color=COPPER_DEEP,
            )

    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(d_labels, fontsize=7.6, fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.set_xlim(-1.95, 2.05)
    ax_d.set_xticks([-1.0, 0.0, 1.0])
    ax_d.set_xticklabels(["0.1x (-v 10x stronger)", "1.0x (Symmetric)", "10x (+v 10x stronger)"], fontsize=7.5)
    ax_d.set_xlabel("Signed Polarity Ratio: D_KL(+0.065) / D_KL(-0.065) on Log Scale", fontsize=8.1, fontweight="bold", labelpad=4)

    set_panel_header(
        ax_d,
        "D. Stage 0 Signed Polarity Asymmetry Across 58 Calibrated States",
        "Flipping sign at flat 0.065 spans 0.13x to 13.8x (>100x spread); all 58 states calibrated to 1.37 nats",
        pad_title=16.5,
        pad_sub=4.5,
    )

    # ==================================================================
    # Overall Figure Title, Subtitle & Audit Source Footer
    # ==================================================================
    fig.text(
        0.018,
        0.965,
        "Counterparty Vulnerability (46.3%) and Pairwise Synergy (42.6%) Dominate the 16x16 Residual-Stream Bargaining Matrix",
        fontsize=14.6,
        fontweight="bold",
        color=ONYX,
        ha="left",
        va="top",
    )
    fig.text(
        0.018,
        0.930,
        "Patchbay Pilot 4 on Qwen/Qwen3-14B (L18-L28, bfloat16, M0 zero-dial-text, explicit +60 bonus, pie 100->94->88->82) | 256 cells x 4 opener-balanced games = 1,024 games",
        fontsize=9.8,
        color=SLATE_DEEP,
        ha="left",
        va="top",
    )

    bt = summary["batch_telemetry"]
    hk = summary["hook_isolation_telemetry"]
    fig.text(
        0.018,
        0.014,
        f"Source: runs/pilot4_20261201T131107Z/unpacked/ | Turn parse: 2,988/2,994 (99.80%) | Unique GPU turns: {bt['total_unique_gpu_turn_generations']:,} + prefix replay: {bt['total_prefix_replayed_turns']:,} ({bt['prefix_replay_savings_fraction']*100:.1f}%) | Balanced hooks: {hk['hook_install_events']}/{hk['hook_remove_events']} (active=0) | Spend: $0.67 A40 ($2.53/$25.00)",
        fontsize=8.3,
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
    if out_path.stat().st_size > 680 * 1024:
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
