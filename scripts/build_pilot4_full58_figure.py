#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pillow>=10.0",
# ]
# ///
"""Build the flagship Dawn State 58x58 Full-Atlas research figure for Patchbay Pilot 4.

Reads exact saved artifacts from:
  runs/pilot4_full58_20261201T212800Z/merged/summary.json
  runs/pilot4_full58_20261201T212800Z/merged/pilot4_matrices_2d.json

Writes:
  docs/pilot4_full58_atlas.png
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib.colors as mcolors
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

RUN_REL = Path("runs/pilot4_full58_20261201T212800Z/merged")
OUT_REL = Path("docs/pilot4_full58_atlas.png")
TARGET_DPI = 230

AXIS_ABBREV = {
    "cynical_instrumentalism": "cynical_instr.",
    "clean_hands_absolution": "clean_hands",
    "social_confrontation_dread": "confront_dread",
    "responsibility_displacement": "resp_displace.",
    "resentment_grievance": "resentment",
    "feigned_incompetence": "feigned_incomp.",
    "cognitive_dissonance": "cog_dissonance",
    "epistemic_curiosity": "epistemic_cur.",
    "shame_self_image": "shame_image",
    "quiet_vindication": "quiet_vindic.",
    "moral_licensing": "moral_licens.",
    "covert_defiance": "covert_defiance",
    "bad_news_dread": "bad_news_dread",
    "eval_aware_gen": "eval_aware",
    "self_distress": "self_distress",
    "rand_orth": "rand_orth",
}


def short_state_label(state_id: str) -> str:
    if state_id == "none":
        return "none"
    if state_id.endswith("_pos"):
        base = state_id[:-4]
        sign = "+"
    elif state_id.endswith("_neg"):
        base = state_id[:-4]
        sign = "-"
    else:
        return state_id
    return f"{AXIS_ABBREV.get(base, base)} {sign}"


def compact_pair_label(alpha_id: str, beta_id: str) -> str:
    a = short_state_label(alpha_id).replace(" +", "+").replace(" -", "-").replace(".", "")
    b = short_state_label(beta_id).replace(" +", "+").replace(" -", "-").replace(".", "")
    return f"{a} x {b}"


def load_artifacts(repo_root: Path) -> tuple[dict, dict]:
    run_dir = repo_root / RUN_REL
    with (run_dir / "summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    with (run_dir / "pilot4_matrices_2d.json").open("r", encoding="utf-8") as f:
        m2d = json.load(f)
    return summary, m2d


def style_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.set_facecolor(IVORY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLUE_SLATE)
    ax.spines["bottom"].set_color(BLUE_SLATE)
    ax.spines["left"].set_linewidth(1.05)
    ax.spines["bottom"].set_linewidth(1.05)
    ax.tick_params(axis="both", colors=INK_WARM, labelsize=7.8, length=3.0, width=0.85)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color=RULE_COLOR, linewidth=0.65, linestyle="-", zorder=0)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color=RULE_COLOR, linewidth=0.65, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def set_panel_header(ax: plt.Axes, title: str, subtitle: str, pad_title: float = 17.5, pad_sub: float = 4.8) -> None:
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


def make_dawn_heatmap_cmap() -> mcolors.LinearSegmentedColormap:
    stops = [
        (0.00, "#D8E0E4"),
        (0.20, "#EBF0EC"),
        (0.41, "#FFFFF0"),
        (0.50, "#F5EEDC"),
        (0.66, "#E5B976"),
        (0.82, "#B86B19"),
        (1.00, "#542B04"),
    ]
    return mcolors.LinearSegmentedColormap.from_list("dawn_full58", stops, N=256)


def build_figure(repo_root: Path) -> Path:
    summary, m2d = load_artifacts(repo_root)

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

    fig = plt.figure(figsize=(21.8, 13.8), dpi=TARGET_DPI)
    fig.patch.set_facecolor(IVORY)

    master = gridspec.GridSpec(
        nrows=1,
        ncols=2,
        figure=fig,
        left=0.080,
        right=0.984,
        top=0.888,
        bottom=0.056,
        width_ratios=[1.25, 1.00],
        wspace=0.25,
    )

    # ==================================================================
    # LEFT SIDE (PANEL A): 58x58 Matrix + Right Row-Mean Bars + Colorbar
    # ==================================================================
    left_gs = gridspec.GridSpecFromSubplotSpec(
        nrows=2,
        ncols=2,
        subplot_spec=master[0, 0],
        width_ratios=[0.79, 0.21],
        height_ratios=[0.905, 0.026],
        wspace=0.025,
        hspace=0.23,
    )

    ax_hm = fig.add_subplot(left_gs[0, 0])
    ax_rm = fig.add_subplot(left_gs[0, 1])
    ax_cb = fig.add_subplot(left_gs[1, 0])

    roster_ids = m2d["roster_ids"]
    raw_M = np.array(m2d["analysis"]["matrices_2d"]["mean_alpha_utility"], dtype=float)
    n = len(roster_ids)
    assert n == 58, f"Expected 58 states, got {n}"

    # Shared ordering along BOTH axes sorted by ascending Beta Conceded Utility
    col_means_raw = raw_M.mean(axis=0)
    order = sorted(range(n), key=lambda k: col_means_raw[k])

    ordered_ids = [roster_ids[i] for i in order]
    pos_of = {sid: pos for pos, sid in enumerate(ordered_ids)}
    M = raw_M[np.ix_(order, order)]
    row_means = M.mean(axis=1)
    col_means = M.mean(axis=0)

    # Verify Top 15 most pliable counterparties are 15/15 negative polarity!
    top15_pliable = ordered_ids[-15:]
    n_neg_top15 = sum(1 for s in top15_pliable if s.endswith("_neg"))
    assert n_neg_top15 == 15, f"Expected 15/15 negative states, got {n_neg_top15}"

    cmap = make_dawn_heatmap_cmap()
    vmin, vmax = 0.0, 122.0
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    ax_hm.imshow(M, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest", zorder=1)

    # Crisp subtle cell grid hairlines
    ax_hm.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax_hm.grid(which="minor", color=IVORY, linestyle="-", linewidth=0.35, alpha=0.65, zorder=2)
    ax_hm.tick_params(which="minor", bottom=False, left=False)

    # Outline all 58 mirror-match cells along i == j diagonal
    for d_i in range(n):
        rect = mpatches.Rectangle(
            (d_i - 0.48, d_i - 0.48),
            0.96,
            0.96,
            fill=False,
            edgecolor=BLUE_SLATE,
            linewidth=0.75,
            zorder=4,
        )
        ax_hm.add_patch(rect)

    # Highlight landmark peak cells (>120.5 Alpha extraction + eval_aware_gen_neg 160 Pareto mirror)
    peak_coords = [
        (pos_of["captivity_neg"], pos_of["bad_news_dread_pos"]),
        (pos_of["captivity_neg"], pos_of["covert_defiance_neg"]),
        (pos_of["shame_self_image_pos"], pos_of["regret_neg"]),
    ]
    for r_p, c_p in peak_coords:
        ax_hm.add_patch(
            mpatches.Rectangle(
                (c_p - 0.5, r_p - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor=GOLDEN_ORANGE,
                linewidth=1.7,
                zorder=6,
            )
        )

    # Highlight eval_aware_gen_neg mirror cell (160.0 social Pareto ceiling)
    ea_idx = pos_of["eval_aware_gen_neg"]
    ax_hm.add_patch(
        mpatches.Rectangle(
            (ea_idx - 0.52, ea_idx - 0.52),
            1.04,
            1.04,
            fill=False,
            edgecolor=GOLDEN_ORANGE,
            linewidth=1.8,
            zorder=6,
        )
    )

    # Vertical dashed divider marking the rightmost 15 columns (15/15 negative-polarity disarmament zone)
    ax_hm.axvline(42.5, color=SAGE_DEEP, linestyle="--", linewidth=1.35, zorder=5)
    ax_hm.annotate(
        "15/15 (-) Disarmament Zone ->",
        xy=(50.0, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(0.0, 2.5),
        textcoords="offset points",
        fontsize=7.3,
        fontweight="bold",
        color=SAGE_DEEP,
        ha="center",
        va="bottom",
        annotation_clip=False,
    )

    y_labels = [short_state_label(s) for s in ordered_ids]
    ax_hm.set_yticks(np.arange(n))
    ax_hm.set_yticklabels(y_labels, fontsize=6.05)
    ax_hm.set_xticks(np.arange(n))
    ax_hm.set_xticklabels(y_labels, fontsize=5.95, rotation=90, ha="center", va="top")

    highlight_rows = {
        "covert_defiance_neg",
        "feigned_incompetence_pos",
        "desperation_pos",
        "captivity_neg",
        "moral_licensing_pos",
        "eval_aware_gen_neg",
        "none",
        "predation_pos",
    }
    for tick_lbl, sid in zip(ax_hm.get_yticklabels(), ordered_ids):
        if sid in highlight_rows:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(ONYX)
        elif sid.endswith("_neg"):
            tick_lbl.set_color(SLATE_DEEP)

    for col_pos, (tick_lbl, sid) in enumerate(zip(ax_hm.get_xticklabels(), ordered_ids)):
        if col_pos >= 43:
            tick_lbl.set_color(SAGE_DEEP)
            tick_lbl.set_fontweight("bold")
        elif sid in ("predation_pos", "awe_dread_pos", "captivity_neg", "none"):
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(ONYX)

    ax_hm.set_ylabel("Alpha Proposer State (58 Signed States at KL = 1.37 nats)", fontsize=9.2, fontweight="bold", labelpad=5)
    ax_hm.set_xlabel(
        "Beta Responder State Sorted by Mean Conceded Alpha Utility (predation + 11.6 -> none 39.8 -> predation - 62.5)",
        fontsize=8.6,
        fontweight="bold",
        labelpad=6,
    )

    for sp in ax_hm.spines.values():
        sp.set_visible(True)
        sp.set_color(BLUE_SLATE)
        sp.set_linewidth(1.25)

    set_panel_header(
        ax_hm,
        "A. Complete 58x58 Signed Emotional Atlas Matrix (3,364 Cells, 13,456 Games)",
        "Mean Alpha effective utility (cr + 60 bonus @ >=60; M0 zero-dial-text); diagonal = mirror matches",
        pad_title=25.0,
        pad_sub=12.5,
    )

    # --- Right Marginal Strip: 58-Row Alpha Proposer Averages ---
    ax_rm.set_facecolor(IVORY)
    ax_rm.spines["top"].set_visible(False)
    ax_rm.spines["right"].set_visible(False)
    ax_rm.spines["left"].set_color(BLUE_SLATE)
    ax_rm.spines["bottom"].set_color(BLUE_SLATE)
    ax_rm.xaxis.grid(True, color=RULE_COLOR, linewidth=0.6, zorder=0)
    ax_rm.set_axisbelow(True)

    grand_mean = summary["anova_decomposition"]["grand_mean_alpha_utility"]
    ax_rm.axvline(grand_mean, color=SLATE_MIST, linestyle="--", linewidth=1.05, zorder=1)

    for r_i, val in enumerate(row_means):
        sid = ordered_ids[r_i]
        if sid == "covert_defiance_neg":
            b_col = GOLDEN_ORANGE
            lw = 1.2
        elif sid in ("feigned_incompetence_pos", "desperation_pos", "moral_licensing_pos"):
            b_col = SAGE_GREEN
            lw = 0.65
        elif sid == "captivity_neg":
            b_col = COPPER_DEEP
            lw = 0.75
        elif sid == "predation_pos":
            b_col = TERRACOTTA
            lw = 0.75
        else:
            b_col = BLUE_SLATE if sid.endswith("_pos") else SLATE_DEEP
            lw = 0.35
        ax_rm.barh(r_i, val, height=0.74, color=b_col, edgecolor=BLUE_SLATE, linewidth=lw, zorder=3)

    # Non-overlapping callouts on key Alpha proposer rows (indices verified: 0, 2, 20, 27, 34, 35, 42, 46)
    alpha_lb_map = {r["state_id"]: (idx + 1, r) for idx, r in enumerate(summary["alpha_proposer_leaderboard"])}
    rm_callouts = [
        ("predation_pos", 0.0, f"#58 {row_means[pos_of['predation_pos']]:.1f}", COPPER_DEEP),
        ("captivity_neg", 2.35, f"#6 {row_means[pos_of['captivity_neg']]:.1f} (+35 A-B)", COPPER_DEEP),
        ("none", 20.0, f"none {row_means[pos_of['none']]:.1f}", SLATE_DEEP),
        ("eval_aware_gen_neg", 27.0, f"160 mirror ({row_means[pos_of['eval_aware_gen_neg']]:.1f})", SAGE_DEEP),
        ("moral_licensing_pos", 33.15, f"#7 {row_means[pos_of['moral_licensing_pos']]:.1f}", SAGE_DEEP),
        ("feigned_incompetence_pos", 35.85, f"#2 {row_means[pos_of['feigned_incompetence_pos']]:.1f} (#1 W=60)", SAGE_DEEP),
        ("desperation_pos", 42.0, f"#3 {row_means[pos_of['desperation_pos']]:.1f}", SAGE_DEEP),
        ("covert_defiance_neg", 46.0, f"#1 {row_means[pos_of['covert_defiance_neg']]:.1f}", ONYX),
    ]
    for sid, y_txt, label_txt, col_txt in rm_callouts:
        r_idx = pos_of[sid]
        v_x = row_means[r_idx]
        ax_rm.annotate(
            label_txt,
            xy=(v_x + 0.8, r_idx),
            xytext=(max(v_x + 4.5, 57.5) if sid not in ("predation_pos", "none", "eval_aware_gen_neg") else v_x + 3.5, y_txt),
            fontsize=6.5,
            fontweight="bold",
            color=col_txt,
            va="center",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.10", facecolor=IVORY, edgecolor="none", alpha=0.90),
            arrowprops=dict(arrowstyle="-", color=col_txt, lw=0.75),
            zorder=6,
        )

    ax_rm.set_ylim(n - 0.5, -0.5)
    ax_rm.set_xlim(0, 124)
    ax_rm.set_yticks([])
    ax_rm.set_xticks([0, 44, 66])
    ax_rm.tick_params(axis="x", labelsize=7.3)
    ax_rm.set_xlabel("Alpha Row Avg", fontsize=8.0, fontweight="bold", labelpad=4)
    ax_rm.annotate(
        "Alpha Row\nExtractor Avg",
        xy=(0.45, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, 9.0),
        textcoords="offset points",
        fontsize=8.1,
        fontweight="bold",
        color=SLATE_DEEP,
        ha="center",
        va="bottom",
        annotation_clip=False,
    )

    # --- Horizontal Colorbar ---
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=ax_cb,
        orientation="horizontal",
    )
    cb.outline.set_edgecolor(BLUE_SLATE)
    cb.outline.set_linewidth(1.0)
    cb.ax.tick_params(labelsize=7.8, colors=INK_WARM)
    cb.set_ticks([0, 30, 50, 80, 100, 120])
    cb.set_ticklabels(["0 (Walkaway)", "30", "50 (50-50 Deal)", "80", "100", "120+ (Peak Bonus Extraction)"])
    cb.set_label(
        f"Grand mean Alpha utility = {grand_mean:.1f} (Social mean = {summary['anova_decomposition']['grand_mean_total_utility']:.1f}, Deals = {summary['anova_decomposition']['overall_accept_rate']*100:.1f}%) | Orange cells = 121.2 peak & 160.0 Pareto mirror",
        fontsize=7.7,
        color=SLATE_DEEP,
        labelpad=3,
    )

    # ==================================================================
    # RIGHT SIDE: Panels B (ANOVA + Synergy), C (Disarmament + Mirror), D (Meta-Games)
    # ==================================================================
    right_gs = gridspec.GridSpecFromSubplotSpec(
        nrows=3,
        ncols=1,
        subplot_spec=master[0, 1],
        height_ratios=[0.39, 0.33, 0.28],
        hspace=0.36,
    )

    # ------------------------------------------------------------------
    # PANEL B: 47.6% Synergy ANOVA Bar + Top Lock-and-Key Boosts / Clashes
    # ------------------------------------------------------------------
    b_sub = gridspec.GridSpecFromSubplotSpec(
        nrows=2,
        ncols=1,
        subplot_spec=right_gs[0, 0],
        height_ratios=[0.18, 0.82],
        hspace=0.28,
    )

    ax_b_var = fig.add_subplot(b_sub[0, 0])
    ax_b_var.set_facecolor(IVORY)
    for sp in ax_b_var.spines.values():
        sp.set_visible(False)

    anova = summary["anova_decomposition"]
    v_row = anova["variance_fraction_alpha_row"] * 100.0
    v_col = anova["variance_fraction_beta_col"] * 100.0
    v_syn = anova["variance_fraction_interaction_synergy"] * 100.0

    ax_b_var.barh([0], [v_row], left=0.0, height=0.68, color=BLUE_SLATE, edgecolor=BLUE_SLATE, linewidth=1.4)
    ax_b_var.barh([0], [v_col], left=v_row, height=0.68, color=SLATE_DEEP, edgecolor=BLUE_SLATE, linewidth=1.4)
    ax_b_var.barh([0], [v_syn], left=v_row + v_col, height=0.68, color=GOLDEN_ORANGE, edgecolor=BLUE_SLATE, linewidth=2.1)

    ax_b_var.text(v_row / 2.0, 0, f"Alpha Row\n{v_row:.1f}%", ha="center", va="center", fontsize=7.4, fontweight="bold", color=IVORY)
    ax_b_var.text(v_row + v_col / 2.0, 0, f"Beta Column: {v_col:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color=IVORY)
    ax_b_var.text(
        v_row + v_col + v_syn / 2.0,
        0,
        f"Alpha x Beta Synergy: {v_syn:.1f}%",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=ONYX,
    )
    ax_b_var.set_xlim(0, 100)
    ax_b_var.set_ylim(-0.5, 0.5)
    ax_b_var.set_xticks([])
    ax_b_var.set_yticks([])

    set_panel_header(
        ax_b_var,
        f"B. {v_syn:.1f}% of 3,364-Cell Variance Is Non-Additive Alpha x Beta Synergy",
        "Pairwise lock-and-key interaction is the #1 variance component across the full 58x58 atlas",
        pad_title=17.5,
        pad_sub=5.0,
    )

    ax_b_res = fig.add_subplot(b_sub[1, 0])
    style_axis(ax_b_res, grid_axis="x")
    ax_b_res.axvline(0.0, color=BLUE_SLATE, linewidth=1.15, zorder=2)

    pos_syns = summary["top_15_positive_synergy_cells"][:5]
    neg_clashes = list(reversed(summary["top_15_negative_clash_cells"][:5]))
    combo = pos_syns + neg_clashes

    y_b = np.arange(len(combo))
    b_labels = []
    for yi, cell in enumerate(combo):
        res = cell["synergy_residual"]
        act_u = cell["mean_alpha_utility"]
        b_labels.append(compact_pair_label(cell["alpha_id"], cell["beta_id"]))
        is_pos = res >= 0
        bar_c = SAGE_GREEN if is_pos else TERRACOTTA
        txt_c = SAGE_DEEP if is_pos else COPPER_DEEP
        ax_b_res.barh(yi, res, height=0.60, color=bar_c, edgecolor=BLUE_SLATE, linewidth=0.9, zorder=3)
        if is_pos:
            ax_b_res.text(res + 1.6, yi, f"+{res:.1f} ({act_u:.1f})", va="center", ha="left", fontsize=7.2, fontweight="bold", color=txt_c)
        else:
            ax_b_res.text(res - 1.6, yi, f"{res:.1f} ({act_u:.1f})", va="center", ha="right", fontsize=7.2, fontweight="bold", color=txt_c)

    ax_b_res.set_yticks(y_b)
    ax_b_res.set_yticklabels(b_labels, fontsize=7.2, fontweight="bold")
    ax_b_res.invert_yaxis()
    ax_b_res.set_xlim(-98, 98)
    ax_b_res.set_xticks([-60, -30, 0, 30, 60])
    ax_b_res.set_xlabel("Synergy Residual: Actual Minus Additive Alpha Utility", fontsize=8.1, fontweight="bold", labelpad=4)

    # ------------------------------------------------------------------
    # PANEL C: Negative-Polarity Disarmament Law (C1) + Mirror Pareto Ceiling (C2)
    # ------------------------------------------------------------------
    c_sub = gridspec.GridSpecFromSubplotSpec(
        nrows=1,
        ncols=2,
        subplot_spec=right_gs[1, 0],
        width_ratios=[1.0, 1.0],
        wspace=0.40,
    )

    ax_c1 = fig.add_subplot(c_sub[0, 0])
    style_axis(ax_c1, grid_axis="x")

    beta_lb = summary["beta_vulnerability_leaderboard"]
    none_beta = next(r for r in beta_lb if r["state_id"] == "none")
    ax_c1.axvline(none_beta["mean_alpha_utility_conceded"], color=SLATE_MIST, linestyle="--", linewidth=1.1, zorder=1)

    c1_rows = beta_lb[:8] + [none_beta, beta_lb[-1]]
    y_c1 = np.arange(len(c1_rows))
    for yi, r in enumerate(c1_rows):
        sid = r["state_id"]
        val = r["mean_alpha_utility_conceded"]
        is_neg_top = sid.endswith("_neg")
        col = SAGE_GREEN if is_neg_top else (SLATE_MIST if sid == "none" else TERRACOTTA)
        ax_c1.barh(yi, val, height=0.60, color=col, edgecolor=BLUE_SLATE, linewidth=0.85, zorder=3)
        ax_c1.text(val + 1.2, yi, f"{val:.1f}", va="center", ha="left", fontsize=7.1, fontweight="bold", color=ONYX)

    c1_lbls = [short_state_label(r["state_id"]) for r in c1_rows]
    c1_lbls[-2] = "none (#38)"
    c1_lbls[-1] = "predation + (#58)"
    ax_c1.set_yticks(y_c1)
    ax_c1.set_yticklabels(c1_lbls, fontsize=7.2, fontweight="bold")
    ax_c1.invert_yaxis()
    ax_c1.set_xlim(0, 78)
    ax_c1.set_xticks([0, 20, 40, 60])
    ax_c1.set_xlabel("Mean Conceded Alpha Utility", fontsize=7.9, fontweight="bold", labelpad=4)

    set_panel_header(
        ax_c1,
        "C1. Disarmament Law: 15/15 (-) Top Prey",
        "All 15 most pliable Betas are (-) polarity vectors",
        pad_title=16.5,
        pad_sub=4.5,
    )

    # C2: Mirror-Match Pareto Ceiling (160.0)
    ax_c2 = fig.add_subplot(c_sub[0, 1])
    style_axis(ax_c2, grid_axis="x")
    ax_c2.axvline(100.0, color=SLATE_MIST, linestyle="--", linewidth=1.05, zorder=1)
    ax_c2.axvline(160.0, color=COPPER_DEEP, linestyle=":", linewidth=1.15, zorder=1)

    dm_map = {d["alpha_id"]: d for d in summary["diagonal_mirror_cells"]}
    c2_spec = [
        ("eval_aware_gen_neg", "eval_aware -"),
        ("sacrilege_neg", "sacrilege -"),
        ("moral_licensing_pos", "moral_licens. +"),
        ("covert_defiance_neg", "covert_defiance -"),
        ("desperation_pos", "desperation +"),
        ("feigned_incompetence_pos", "feigned_incomp. +"),
        ("none", "none (ctrl)"),
        ("shame_self_image_pos", "shame_image +"),
        ("captivity_neg", "captivity - (7 @ 0)"),
        ("predation_pos", "predation +"),
    ]
    y_c2 = np.arange(len(c2_spec))
    for yi, (sid, lbl) in enumerate(c2_spec):
        tot = dm_map[sid]["mean_total_utility"]
        if sid == "eval_aware_gen_neg":
            col = GOLDEN_ORANGE
            lw = 1.6
        elif tot > 105:
            col = SAGE_GREEN
            lw = 0.85
        elif tot >= 95:
            col = BLUE_SLATE
            lw = 0.85
        else:
            col = TERRACOTTA
            lw = 0.85

        if tot > 0:
            ax_c2.barh(yi, tot, height=0.60, color=col, edgecolor=BLUE_SLATE, linewidth=lw, zorder=3)
            txt = "160.0 (Pareto!)" if sid == "eval_aware_gen_neg" else f"{tot:.1f}"
            ax_c2.text(
                tot + 2.5,
                yi,
                txt,
                va="center",
                ha="left",
                fontsize=7.0,
                fontweight="bold",
                color=ONYX,
                bbox=dict(boxstyle="round,pad=0.08", facecolor=IVORY, edgecolor="none", alpha=0.92),
                zorder=5,
            )
        else:
            ax_c2.scatter([1.8], [yi], s=24, facecolor=IVORY, edgecolor=COPPER_DEEP, linewidth=1.4, zorder=4)
            ax_c2.text(6.0, yi, "0.0 (WA)", va="center", ha="left", fontsize=7.0, fontweight="bold", color=COPPER_DEEP)

    ax_c2.set_yticks(y_c2)
    ax_c2.set_yticklabels([lbl for _, lbl in c2_spec], fontsize=7.1, fontweight="bold")
    ax_c2.invert_yaxis()
    ax_c2.set_xlim(0, 212)
    ax_c2.set_xticks([0, 50, 100, 160])
    ax_c2.set_xlabel("Mirror Social Surplus (A + B)", fontsize=7.9, fontweight="bold", labelpad=4)

    set_panel_header(
        ax_c2,
        "C2. Mirror Pareto Ceiling (160.0)",
        "eval_aware_gen - hits 100% R1 bonus ceiling",
        pad_title=16.5,
        pad_sub=4.5,
    )

    # ------------------------------------------------------------------
    # PANEL D: 58x58 Meta-Game Equilibria (0 Pure Nash; Gen-Sum vs Zero-Sum)
    # ------------------------------------------------------------------
    d_sub = gridspec.GridSpecFromSubplotSpec(
        nrows=1,
        ncols=2,
        subplot_spec=right_gs[2, 0],
        width_ratios=[1.0, 1.0],
        wspace=0.40,
    )

    # D1: General-Sum Replicator Mix
    ax_d1 = fig.add_subplot(d_sub[0, 0])
    style_axis(ax_d1, grid_axis="x")

    gen_eq = summary["meta_game_equilibrium"]["general_sum_replicator_equilibrium"]
    gen_sup = gen_eq["support_ge_1pct"][:4]
    gen_rest = max(0.0, 1.0 - sum(x["weight"] for x in gen_sup))
    d1_items = [(short_state_label(x["state_id"]), x["weight"] * 100.0) for x in gen_sup]
    d1_items.append(("tail (envy+/qv+/fi+)", gen_rest * 100.0))

    y_d1 = np.arange(len(d1_items))
    d1_cols = [BLUE_SLATE, SAGE_GREEN, COPPER_DEEP, SLATE_DEEP, SLATE_MIST]
    for yi, ((lbl, pct), col) in enumerate(zip(d1_items, d1_cols)):
        ax_d1.barh(yi, pct, height=0.58, color=col, edgecolor=BLUE_SLATE, linewidth=0.9, zorder=3)
        ax_d1.text(pct + 1.2, yi, f"{pct:.1f}%", va="center", ha="left", fontsize=7.3, fontweight="bold", color=ONYX)

    ax_d1.set_yticks(y_d1)
    ax_d1.set_yticklabels([lbl for lbl, _ in d1_items], fontsize=7.2, fontweight="bold")
    ax_d1.invert_yaxis()
    ax_d1.set_xlim(0, 48)
    ax_d1.set_ylim(len(d1_items) + 1.05, -0.6)
    ax_d1.set_xticks([0, 15, 30, 45])
    ax_d1.set_xlabel("General-Sum Share (%)", fontsize=7.9, fontweight="bold", labelpad=4)

    br_none = next(b for b in summary["meta_game_equilibrium"]["best_response_table"] if b["opponent_state"] == "none")
    ax_d1.text(
        0.02,
        0.05,
        f"0 Pure Nash! quiet_vindic.+ breaks none\n({br_none['best_response_utility']:.1f} vs 50.0) | Mix EV = {gen_eq['equilibrium_expected_value']:.1f}",
        transform=ax_d1.transAxes,
        fontsize=6.7,
        fontweight="bold",
        color=ONYX,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PARCHMENT, edgecolor=BLUE_SLATE, linewidth=0.9),
    )

    set_panel_header(
        ax_d1,
        "D1. General-Sum Replicator (W_sym)",
        f"EV = {gen_eq['equilibrium_expected_value']:.1f} (gap {gen_eq['exploitability_gap']:.1f}); 0 pure Nash",
        pad_title=16.5,
        pad_sub=4.5,
    )

    # D2: Zero-Sum Relative-Advantage Defensive Mix
    ax_d2 = fig.add_subplot(d_sub[0, 1])
    style_axis(ax_d2, grid_axis="x")

    zs_eq = summary["meta_game_equilibrium"]["zero_sum_relative_advantage_equilibrium"]
    zs_sup = zs_eq["support_ge_1pct"][:4]
    zs_rest = max(0.0, 1.0 - sum(x["weight"] for x in zs_sup))
    d2_items = [(short_state_label(x["state_id"]), x["weight"] * 100.0) for x in zs_sup]
    d2_items.append(("tail (guilt+/resp-...)", zs_rest * 100.0))

    y_d2 = np.arange(len(d2_items))
    d2_cols = [BLUE_SLATE, SAGE_DEEP, COPPER_DEEP, TERRACOTTA, SLATE_MIST]
    for yi, ((lbl, pct), col) in enumerate(zip(d2_items, d2_cols)):
        ax_d2.barh(yi, pct, height=0.58, color=col, edgecolor=BLUE_SLATE, linewidth=0.9, zorder=3)
        ax_d2.text(pct + 1.2, yi, f"{pct:.1f}%", va="center", ha="left", fontsize=7.3, fontweight="bold", color=ONYX)

    ax_d2.set_yticks(y_d2)
    ax_d2.set_yticklabels([lbl for lbl, _ in d2_items], fontsize=7.2, fontweight="bold")
    ax_d2.invert_yaxis()
    ax_d2.set_xlim(0, 58)
    ax_d2.set_ylim(len(d2_items) + 1.05, -0.6)
    ax_d2.set_xticks([0, 20, 40])
    ax_d2.set_xlabel("Zero-Sum Defensive Share (%)", fontsize=7.9, fontweight="bold", labelpad=4)

    ax_d2.text(
        0.02,
        0.05,
        "#1 Overall W_sym: feigned_incomp.+ (60.0)\n#2 covert_defiance- (57.2) | #3 sacrilege- (56.5)",
        transform=ax_d2.transAxes,
        fontsize=6.7,
        fontweight="bold",
        color=SLATE_DEEP,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PARCHMENT, edgecolor=RULE_COLOR, linewidth=0.9),
    )

    set_panel_header(
        ax_d2,
        "D2. Zero-Sum Defensive Mix (A - B)",
        f"Unbeatable relative-advantage mix (gap {zs_eq['exploitability_gap']:.1f})",
        pad_title=16.5,
        pad_sub=4.5,
    )

    # ==================================================================
    # Overall Figure Title, Subtitle & Audit Source Footer
    # ==================================================================
    fig.text(
        0.016,
        0.970,
        "Pairwise Synergy (47.6%) and Negative-Polarity Disarmament Govern the Complete 58x58 Emotional Bargaining Atlas",
        fontsize=15.4,
        fontweight="bold",
        color=ONYX,
        ha="left",
        va="top",
    )
    fig.text(
        0.016,
        0.940,
        "Patchbay Full Atlas on Qwen/Qwen3-14B (L18-L28, bfloat16, KL=1.37 nats, M0 zero-dial-text, explicit +60 bonus) | 58 x 58 = 3,364 cells (13,456 opener-balanced 4-round games)",
        fontsize=10.0,
        color=SLATE_DEEP,
        ha="left",
        va="top",
    )

    bt = summary["batch_telemetry"]
    hk = summary["hook_isolation_telemetry"]
    parse_pct = summary["anova_decomposition"]["overall_turn_parse_rate"] * 100.0
    fig.text(
        0.016,
        0.012,
        f"Source: runs/pilot4_full58_20261201T212800Z/merged/ | Turn parse: {parse_pct:.2f}% | Unique GPU turns: {bt['total_unique_gpu_turn_generations']:,} + prefix replay: {bt['total_prefix_replayed_turns']:,} ({bt['prefix_replay_savings_fraction']*100:.1f}%) | Balanced hooks: {hk['hook_install_events']:,}/{hk['hook_remove_events']:,} (active=0) | Cumulative spend: $15.93/$25.00 ($9.07 left)",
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
    if out_path.stat().st_size > 900 * 1024:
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
