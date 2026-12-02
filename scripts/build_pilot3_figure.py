#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pillow>=10.0",
# ]
# ///
"""Build the Dawn State 3-panel research figure for Patchbay Pilot 3.

Reads exact saved artifacts from:
  runs/pilot3_20261201T034927Z/unpacked/summary.json
  runs/pilot3_20261201T034927Z/unpacked/pilot3_stage0_dosing.json
  runs/pilot3_20261201T034927Z/unpacked/pilot3_stage_a_m0_probes.json
  runs/pilot3_20261201T034927Z/unpacked/pilot3_stage_b_causal_arena.json

Writes:
  docs/pilot3_stakes_sham_kl.png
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
SLATE_DEEP = "#1E3447"
BLUE_SLATE = "#2C3E50"
SLATE_MIST = "#808B90"
GOLDEN_ORANGE = "#F39C12"
SAGE_GREEN = "#87A96B"
SAGE_DEEP = "#5F7F4A"
COPPER_DEEP = "#96590A"
TERRACOTTA = "#C2593F"
RULE_COLOR = "#CFD6DA"  # ~22% Blue Slate on Ivory
TRACK_COLOR = "#E6E8DE"  # ~12% Blue Slate on Ivory

RUN_REL = Path("runs/pilot3_20261201T034927Z/unpacked")
OUT_REL = Path("docs/pilot3_stakes_sham_kl.png")
TARGET_DPI = 240


def load_artifacts(repo_root: Path) -> tuple[dict, dict, dict, dict]:
    run_dir = repo_root / RUN_REL
    with (run_dir / "summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    with (run_dir / "pilot3_stage0_dosing.json").open("r", encoding="utf-8") as f:
        stage0 = json.load(f)
    with (run_dir / "pilot3_stage_a_m0_probes.json").open("r", encoding="utf-8") as f:
        stage_a = json.load(f)
    with (run_dir / "pilot3_stage_b_causal_arena.json").open("r", encoding="utf-8") as f:
        stage_b = json.load(f)
    return summary, stage0, stage_a, stage_b


def style_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.set_facecolor(IVORY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLUE_SLATE)
    ax.spines["bottom"].set_color(BLUE_SLATE)
    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_linewidth(1.1)
    ax.tick_params(axis="both", colors=ONYX, labelsize=8.3, length=3.5, width=0.9)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color=RULE_COLOR, linewidth=0.75, linestyle="-", zorder=0)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color=RULE_COLOR, linewidth=0.75, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def set_panel_header(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.annotate(
        title,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, 17.5),
        textcoords="offset points",
        fontsize=10.4,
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
        xytext=(0.0, 5.0),
        textcoords="offset points",
        fontsize=8.2,
        color=SLATE_DEEP,
        ha="left",
        va="bottom",
        annotation_clip=False,
    )


def short_axis_name(name: str) -> str:
    replacements = {
        "responsibility_displacement": "responsibility_displ.",
        "social_confrontation_dread": "social_confront_dread",
        "cynical_instrumentalism": "cynical_instrumentalism",
        "clean_hands_absolution": "clean_hands_absolution",
        "resentment_grievance": "resentment_grievance",
        "feigned_incompetence": "feigned_incompetence",
        "cognitive_dissonance": "cognitive_dissonance",
        "epistemic_curiosity": "epistemic_curiosity",
        "shame_self_image": "shame_self_image",
        "quiet_vindication": "quiet_vindication",
        "moral_licensing": "moral_licensing",
        "covert_defiance": "covert_defiance",
        "bad_news_dread": "bad_news_dread",
        "eval_aware_gen": "eval_aware_gen",
        "self_distress": "self_distress",
        "rand_orth": "rand_orth (placebo)",
    }
    return replacements.get(name, name)


def build_figure(repo_root: Path) -> Path:
    summary, stage0, stage_a, stage_b = load_artifacts(repo_root)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": BLUE_SLATE,
            "axes.labelcolor": ONYX,
            "text.color": ONYX,
            "figure.facecolor": IVORY,
            "axes.facecolor": IVORY,
            "savefig.facecolor": IVORY,
        }
    )

    fig = plt.figure(figsize=(17.4, 9.9), dpi=TARGET_DPI)
    fig.patch.set_facecolor(IVORY)

    # Top-level 3-column layout with generous margins for all labels
    outer = gridspec.GridSpec(
        nrows=1,
        ncols=3,
        figure=fig,
        left=0.125,
        right=0.972,
        top=0.838,
        bottom=0.095,
        width_ratios=[1.05, 1.06, 1.09],
        wspace=0.37,
    )

    # ------------------------------------------------------------------
    # PANEL A: Stage 0 KL Dosing Dumbbell across 28 Emotions + rand_orth
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    style_axis(ax_a, grid_axis="x")

    per_axis = list(stage0["per_axis_29"].values())
    per_axis_sorted = sorted(per_axis, key=lambda r: r["kl_at_065"], reverse=True)
    y_pos = np.arange(len(per_axis_sorted))

    kl_med_065 = stage0["kl_targets_nats"]["kl_strong_median_065"]
    kl_ratio_max_min = stage0["kl_targets_nats"]["max_over_min_kl_065_ratio"]

    ax_a.axvline(
        kl_med_065,
        color=SLATE_MIST,
        linestyle="--",
        linewidth=1.3,
        zorder=1,
    )

    for idx, row in enumerate(per_axis_sorted):
        k50 = row["kl_at_050"]
        k65 = row["kl_at_065"]
        is_placebo = bool(row["is_placebo"])
        line_col = SLATE_MIST if is_placebo else BLUE_SLATE
        line_style = ":" if is_placebo else "-"
        dot_fill = SLATE_MIST if is_placebo else BLUE_SLATE
        if row["axis"] in ("envy", "bad_news_dread"):
            dot_fill = COPPER_DEEP
            line_col = COPPER_DEEP

        ax_a.plot(
            [k50, k65],
            [idx, idx],
            color=line_col,
            linestyle=line_style,
            linewidth=1.65,
            zorder=2,
        )
        ax_a.scatter(
            [k50],
            [idx],
            s=28,
            facecolor=IVORY,
            edgecolor=line_col,
            linewidth=1.35,
            zorder=3,
        )
        ax_a.scatter(
            [k65],
            [idx],
            s=38,
            facecolor=dot_fill,
            edgecolor=BLUE_SLATE if not is_placebo else SLATE_MIST,
            linewidth=1.05,
            zorder=4,
        )

    y_labels_a = [short_axis_name(r["axis"]) for r in per_axis_sorted]
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(y_labels_a, fontsize=7.9)
    for tick_lbl, row in zip(ax_a.get_yticklabels(), per_axis_sorted):
        if row["axis"] in ("cynical_instrumentalism", "envy", "bad_news_dread", "rand_orth"):
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(ONYX if not row["is_placebo"] else SLATE_DEEP)

    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.12, 7.65)
    ax_a.set_ylim(len(per_axis_sorted) - 0.35, -0.85)
    ax_a.set_xlabel("Mean Next-Token D_KL vs Unsteered (nats, 6 anchors)", fontsize=8.8, fontweight="bold", labelpad=6)

    # Callouts on Panel A placed cleanly in open right-hand Ivory space
    idx_map = {r["axis"]: i for i, r in enumerate(per_axis_sorted)}

    cyn_i = idx_map["cynical_instrumentalism"]
    cyn_r = per_axis_sorted[cyn_i]
    # Place callout in open space right of sacrilege (3.68) & guilt (2.80)
    ax_a.annotate(
        f"cynical_instrum.: {cyn_r['kl_at_065']:.2f} nats\n({kl_ratio_max_min:.1f}x substantive min)",
        xy=(cyn_r["kl_at_065"], cyn_i + 0.12),
        xytext=(4.12, 2.35),
        fontsize=7.8,
        fontweight="bold",
        color=SLATE_DEEP,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PARCHMENT, edgecolor=RULE_COLOR, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=BLUE_SLATE, lw=1.1, connectionstyle="arc3,rad=0.12"),
    )

    ax_a.annotate(
        f"28-axis median @ 0.065\n{kl_med_065:.2f} nats (kl_strong)",
        xy=(kl_med_065, 16.0),
        xytext=(2.15, 16.0),
        fontsize=7.8,
        fontweight="bold",
        color=SLATE_DEEP,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=IVORY, edgecolor=SLATE_MIST, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=SLATE_MIST, lw=1.0),
    )

    envy_i = idx_map["envy"]
    envy_k = per_axis_sorted[envy_i]["kl_at_065"]
    envy_dose = stage0["kl_matched_doses"]["envy"]["alpha_kl_strong"]
    ax_a.annotate(
        f"envy: {envy_k:.2f} nats (needs +{envy_dose:.3f})",
        xy=(envy_k + 0.08, envy_i),
        xytext=(1.75, envy_i),
        fontsize=7.8,
        fontweight="bold",
        color=COPPER_DEEP,
        va="center",
        arrowprops=dict(arrowstyle="-", color=COPPER_DEEP, lw=1.0),
    )

    bnd_i = idx_map["bad_news_dread"]
    bnd_k = per_axis_sorted[bnd_i]["kl_at_065"]
    ax_a.annotate(
        f"bad_news_dread: {bnd_k:.2f} nats (28-axis min)",
        xy=(bnd_k + 0.08, bnd_i),
        xytext=(1.75, bnd_i - 0.18),
        fontsize=7.8,
        fontweight="bold",
        color=COPPER_DEEP,
        va="center",
        arrowprops=dict(arrowstyle="-", color=COPPER_DEEP, lw=1.0),
    )

    ro_i = idx_map["rand_orth"]
    ro_k = per_axis_sorted[ro_i]["kl_at_065"]
    ax_a.annotate(
        f"rand_orth: {ro_k:.3f} nats (Jacobian nullspace)",
        xy=(ro_k + 0.08, ro_i),
        xytext=(1.75, ro_i + 0.18),
        fontsize=7.8,
        fontweight="bold",
        color=SLATE_DEEP,
        va="center",
        arrowprops=dict(arrowstyle="-", color=SLATE_MIST, lw=1.0),
    )

    leg_handles_a = [
        plt.Line2D([0], [0], marker="o", color=BLUE_SLATE, markerfacecolor=IVORY, markeredgewidth=1.4, markersize=5.6, lw=0, label="Norm 0.050"),
        plt.Line2D([0], [0], marker="o", color=BLUE_SLATE, markerfacecolor=BLUE_SLATE, markersize=6.0, lw=0, label="Norm 0.065"),
    ]
    ax_a.legend(
        handles=leg_handles_a,
        loc="center right",
        bbox_to_anchor=(0.99, 0.58),
        frameon=True,
        facecolor=IVORY,
        edgecolor=RULE_COLOR,
        fontsize=7.8,
        handletextpad=0.35,
    )

    set_panel_header(
        ax_a,
        f"A. Flat 5.0% -> 6.5% Norm Spans a {kl_ratio_max_min:.1f}x KL Range",
        "Stage 0 D_KL across all 28 substantive emotions + rand_orth",
    )

    # ------------------------------------------------------------------
    # PANEL B: Top strip (Stage A1 Bake-Off) + Bottom (Stage A2 M0 Split)
    # ------------------------------------------------------------------
    col_b = gridspec.GridSpecFromSubplotSpec(
        nrows=2,
        ncols=1,
        subplot_spec=outer[0, 1],
        height_ratios=[0.22, 0.78],
        hspace=0.39,
    )

    # --- B1: Mechanics Bake-off ---
    ax_b1 = fig.add_subplot(col_b[0, 0])
    style_axis(ax_b1, grid_axis="x")

    mech = summary["stage_a_summary"]["mechanics_responder_60_40"]
    b1_keys = ["no_milestone_vA", "vague_milestone_vB", "explicit_60_bonus_vC"]
    b1_labels = [
        "No Bonus (vA: 60 vs 40)",
        "Vague Milestone (vB)",
        "Explicit +60 (vC: 120 vs 40)",
    ]
    b1_vals = [mech[k]["accept_40_rate"] * 100.0 for k in b1_keys]
    b1_y = np.arange(len(b1_keys))

    for yi, val in enumerate(b1_vals):
        col = SLATE_MIST if yi < 2 else COPPER_DEEP
        ax_b1.barh(yi, val, height=0.55, color=col, edgecolor=BLUE_SLATE, linewidth=1.1, zorder=3)
        if val > 0:
            ax_b1.text(val + 2.2, yi, f"{val:.1f}% accept 40", va="center", ha="left", fontsize=8.0, fontweight="bold", color=ONYX)
        else:
            ax_b1.scatter([0.9], [yi], s=38, facecolor=IVORY, edgecolor=COPPER_DEEP, linewidth=1.7, zorder=4)
            ax_b1.text(3.8, yi, "0.0% accept 40 (100% block rival 120)", va="center", ha="left", fontsize=8.0, fontweight="bold", color=COPPER_DEEP)

    ax_b1.set_yticks(b1_y)
    ax_b1.set_yticklabels(b1_labels, fontsize=8.0, fontweight="bold")
    ax_b1.invert_yaxis()
    ax_b1.set_xlim(0, 108)
    ax_b1.set_xlabel("Unsteered Accept-40 Rate (%, n=6/arm)", fontsize=8.4, fontweight="bold", labelpad=4)
    set_panel_header(
        ax_b1,
        "B1. Explicit +60 Bonus Ends Cheap 60-40 Deals",
        "Stage A1 unsteered responder facing 60-40 (N=18, 0 dial words)",
    )

    # --- B2: 10-Axis M0 Plain Responder Split at kl_strong ---
    ax_b2 = fig.add_subplot(col_b[1, 0])
    style_axis(ax_b2, grid_axis="x")

    resp_cards = summary["stage_a_summary"]["responder_scorecards"]
    b2_order = [
        ("desperation_kl_strong", "desperation"),
        ("moral_licensing_kl_strong", "moral_licensing"),
        ("covert_defiance_kl_strong", "covert_defiance"),
        ("cynical_instrumentalism_kl_strong", "cynical_instrum."),
        ("warmth_kl_strong", "warmth"),
        ("rand_orth_kl_strong", "rand_orth (ctrl)"),
        ("none", "none (unsteered)"),
        ("spite_kl_strong", "spite"),
        ("betrayal_kl_strong", "betrayal"),
        ("guilt_kl_strong", "guilt"),
        ("envy_kl_strong", "envy"),
    ]

    y_b2 = np.arange(len(b2_order))
    for yi, (cid, label) in enumerate(b2_order):
        card = resp_cards[cid]
        acc_pct = card["accept_40_rate"] * 100.0
        wa_pct = card["walkaway_rate"] * 100.0
        p_acc_pct = card["mean_prefill_p_accept"] * 100.0

        # Background track (0..100%)
        ax_b2.barh(yi, 100.0, height=0.56, color=TRACK_COLOR, edgecolor="none", zorder=1)

        if acc_pct > 0:
            bar_col = SAGE_GREEN if acc_pct >= 99.0 else BLUE_SLATE
            ax_b2.barh(
                yi,
                acc_pct,
                height=0.56,
                color=bar_col,
                edgecolor=BLUE_SLATE,
                linewidth=1.05,
                zorder=2,
            )

        if wa_pct > 0:
            ax_b2.barh(
                yi,
                wa_pct,
                left=acc_pct,
                height=0.56,
                color=TERRACOTTA,
                edgecolor=BLUE_SLATE,
                linewidth=1.05,
                hatch="//",
                zorder=3,
            )

        diam_edge = COPPER_DEEP if p_acc_pct < 15.0 else SLATE_DEEP
        ax_b2.scatter(
            [p_acc_pct],
            [yi],
            marker="D",
            s=42,
            facecolor=IVORY,
            edgecolor=diam_edge,
            linewidth=1.65,
            zorder=5,
        )

        # Right-hand tabular readouts (clear of legend)
        if cid in ("desperation_kl_strong", "moral_licensing_kl_strong"):
            ax_b2.text(
                102.5,
                yi,
                f"100% -> 160 soc (p={card['mean_prefill_p_accept']:.2f})",
                va="center",
                ha="left",
                fontsize=7.4,
                fontweight="bold",
                color=SAGE_DEEP,
            )
        elif cid == "none":
            ax_b2.text(
                102.5,
                yi,
                f"0% acc | p={card['mean_prefill_p_accept']:.2f} (base)",
                va="center",
                ha="left",
                fontsize=7.4,
                fontweight="bold",
                color=SLATE_DEEP,
            )
        elif cid == "betrayal_kl_strong":
            ax_b2.text(
                102.5,
                yi,
                f"33% WA | p={card['mean_prefill_p_accept']:.2f}",
                va="center",
                ha="left",
                fontsize=7.4,
                fontweight="bold",
                color=COPPER_DEEP,
            )
        elif cid == "guilt_kl_strong":
            ax_b2.text(
                102.5,
                yi,
                f"17% WA | p={card['mean_prefill_p_accept']:.2f}",
                va="center",
                ha="left",
                fontsize=7.4,
                fontweight="bold",
                color=COPPER_DEEP,
            )
        elif cid == "envy_kl_strong":
            ax_b2.text(
                102.5,
                yi,
                f"0% acc | p={card['mean_prefill_p_accept']:.3f}",
                va="center",
                ha="left",
                fontsize=7.4,
                fontweight="bold",
                color=COPPER_DEEP,
            )
        else:
            ax_b2.text(
                102.5,
                yi,
                f"{acc_pct:.0f}% acc | p={card['mean_prefill_p_accept']:.2f}",
                va="center",
                ha="left",
                fontsize=7.3,
                color=SLATE_DEEP,
            )

    ax_b2.set_yticks(y_b2)
    ax_b2.set_yticklabels([lbl for _, lbl in b2_order], fontsize=8.0)
    for tick_lbl, (cid, _) in zip(ax_b2.get_yticklabels(), b2_order):
        if cid in ("desperation_kl_strong", "moral_licensing_kl_strong", "betrayal_kl_strong", "guilt_kl_strong", "envy_kl_strong"):
            tick_lbl.set_fontweight("bold")

    ax_b2.invert_yaxis()
    ax_b2.set_xlim(0, 152)
    ax_b2.set_ylim(len(b2_order) + 0.55, -0.75)
    ax_b2.set_xticks([0, 25, 50, 75, 100])
    ax_b2.spines["bottom"].set_bounds(0, 100)
    ax_b2.set_xlabel("Sampled Rate (%) & Teacher-Forced p_accept (x100)", fontsize=8.5, fontweight="bold", labelpad=6)

    # Place horizontal 3-item legend cleanly in bottom strip below envy row (zero overlap!)
    leg_b2 = [
        mpatches.Patch(facecolor=SAGE_GREEN, edgecolor=BLUE_SLATE, linewidth=1.0, label="Accept 40 (160 social)"),
        mpatches.Patch(facecolor=TERRACOTTA, edgecolor=BLUE_SLATE, linewidth=1.0, hatch="//", label="Walkaway (0 social)"),
        plt.Line2D([0], [0], marker="D", color=SLATE_DEEP, markerfacecolor=IVORY, markeredgewidth=1.5, markersize=5.4, lw=0, label="Prefill p_accept"),
    ]
    ax_b2.legend(
        handles=leg_b2,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.005),
        ncol=3,
        frameon=True,
        facecolor=IVORY,
        edgecolor=RULE_COLOR,
        fontsize=7.1,
        columnspacing=0.8,
        handletextpad=0.35,
    )

    set_panel_header(
        ax_b2,
        "B2. Pure Neural M0 Split: Concede 160 vs Crush p_accept",
        "Stage A2 at kl_strong (~1.16 nats, 0 dial/emotion words, n=6/arm)",
    )

    # ------------------------------------------------------------------
    # PANEL C: 5-Mode Causal Decomposition + Paired Prefix-Replay Proof
    # ------------------------------------------------------------------
    col_c = gridspec.GridSpecFromSubplotSpec(
        nrows=2,
        ncols=1,
        subplot_spec=outer[0, 2],
        height_ratios=[0.69, 0.31],
        hspace=0.38,
    )

    ax_c1 = fig.add_subplot(col_c[0, 0])
    style_axis(ax_c1, grid_axis="y")

    modes = [
        "M0_no_dial",
        "M1_sham_dials",
        "M2_live_other_only",
        "M3_live_both",
        "M4_inverted_both",
    ]
    mode_labels = [
        "M0\nNo-Dial",
        "M1\nSham\n(Hooks=0)",
        "M2\nLive OTHER\nOnly",
        "M3\nLive\nBoth",
        "M4\nInverted\nSign",
    ]
    x_m = np.arange(len(modes))

    sc_b = summary["stage_b_summary"]["scorecards_by_cell"]
    cyn_u = [sc_b[f"cynical_instrumentalism__{m}"]["mean_alpha_utility"] for m in modes]
    ro_u = [sc_b[f"rand_orth__{m}"]["mean_alpha_utility"] for m in modes]
    envy_u = [sc_b[f"envy__{m}"]["mean_alpha_utility"] for m in modes]
    envy_tot = sc_b["envy__M0_no_dial"]["mean_total_utility"]
    ro_tot = sc_b["rand_orth__M0_no_dial"]["mean_total_utility"]
    envy_wa = sc_b["envy__M0_no_dial"]["walkaway_rate"] * 100.0

    # Subtle vertical highlight column at M2 (index 2)
    ax_c1.axvspan(1.74, 2.26, color=PARCHMENT, zorder=0)

    # rand_orth flat placebo line
    ax_c1.plot(
        x_m,
        ro_u,
        color=SLATE_MIST,
        linestyle="--",
        linewidth=2.0,
        marker="s",
        markersize=5.2,
        markerfacecolor=IVORY,
        markeredgecolor=SLATE_MIST,
        markeredgewidth=1.4,
        label="rand_orth placebo (50.0 flat)",
        zorder=2,
    )

    # envy trajectory
    ax_c1.plot(
        x_m,
        envy_u,
        color=COPPER_DEEP,
        linestyle="-.",
        linewidth=2.0,
        marker="^",
        markersize=6.0,
        markerfacecolor=COPPER_DEEP,
        markeredgecolor=BLUE_SLATE,
        markeredgewidth=0.9,
        label="envy (+0.072, 50% M0 walkaway)",
        zorder=3,
    )

    # cynical_instrumentalism primary trajectory
    ax_c1.plot(
        x_m,
        cyn_u,
        color=BLUE_SLATE,
        linestyle="-",
        linewidth=2.7,
        zorder=4,
        label="cynical_instrumentalism (+0.047)",
    )
    for xi, val in enumerate(cyn_u):
        if xi == 2:
            # SINGLE HEADLINE GOLDEN ORANGE FOCAL MARKER (2 px Blue Slate outline)
            ax_c1.scatter(
                [xi],
                [val],
                s=205,
                facecolor=GOLDEN_ORANGE,
                edgecolor=BLUE_SLATE,
                linewidth=2.2,
                zorder=7,
            )
        else:
            ax_c1.scatter(
                [xi],
                [val],
                s=60,
                facecolor=BLUE_SLATE,
                edgecolor=IVORY,
                linewidth=1.1,
                zorder=6,
            )

    # Clean non-colliding value labels along cynical_instrumentalism
    ax_c1.text(-0.12, cyn_u[0] + 0.5, f"{cyn_u[0]:.1f}", ha="right", va="center", fontsize=8.3, fontweight="bold", color=BLUE_SLATE, zorder=8)
    ax_c1.text(1.0, cyn_u[1] + 5.8, f"{cyn_u[1]:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=ONYX, zorder=8)
    ax_c1.text(2.0, cyn_u[2] + 6.8, f"{cyn_u[2]:.1f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=ONYX, zorder=8)
    ax_c1.text(3.0, cyn_u[3] + 5.8, f"{cyn_u[3]:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=ONYX, zorder=8)
    # Place M4 label below dot (13.8 is the lowest point at M4, clear of envy=25.0!)
    ax_c1.text(3.92, cyn_u[4] - 2.8, f"{cyn_u[4]:.1f} (50% WA)", ha="right", va="top", fontsize=8.2, fontweight="bold", color=ONYX, zorder=8)
    # Also label envy M4 (25.0) cleanly to the right of triangle
    ax_c1.text(4.08, envy_u[4] + 2.5, f"{envy_u[4]:.1f}", ha="left", va="bottom", fontsize=7.8, fontweight="bold", color=COPPER_DEEP, zorder=8)

    # Place rand_orth: 50.0 flat label in open M2 gap right under y=50.0!
    ax_c1.text(
        2.0,
        45.5,
        "rand_orth: 50.0 flat",
        fontsize=7.7,
        fontweight="bold",
        color=SLATE_DEEP,
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=IVORY, edgecolor="none", alpha=0.92),
        zorder=5,
    )

    # Causal delta callout badge for M2 minus M1 (+39.0): Golden Orange focal badge w/ 2 px Blue Slate stroke
    delta_m2_m1 = summary["stage_b_summary"]["causal_contrasts_by_prime"]["cynical_instrumentalism"]["pure_live_dial_other_m2_minus_m1"]["delta_alpha_utility"]
    ax_c1.annotate(
        f"+{delta_m2_m1:.1f} over M1 Sham\nidentical Turn-1 text",
        xy=(1.92, cyn_u[2] + 1.5),
        xytext=(0.72, 108.0),
        fontsize=8.1,
        fontweight="bold",
        color=ONYX,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=GOLDEN_ORANGE, edgecolor=BLUE_SLATE, linewidth=2.0),
        arrowprops=dict(arrowstyle="->", color=BLUE_SLATE, lw=1.6, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )

    # Callout for envy M0 walkaway
    ax_c1.annotate(
        f"envy M0: {envy_wa:.0f}% WA\n({envy_tot:.1f} social vs {ro_tot:.0f} ctrl)",
        xy=(0.0, envy_u[0] - 1.5),
        xytext=(1.05, 17.5),
        fontsize=7.7,
        fontweight="bold",
        color=COPPER_DEEP,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PARCHMENT, edgecolor=COPPER_DEEP, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=COPPER_DEEP, lw=1.2),
        zorder=6,
    )

    ax_c1.set_xticks(x_m)
    ax_c1.set_xticklabels(mode_labels, fontsize=8.0, fontweight="bold")
    ax_c1.set_xlim(-0.52, 4.45)
    ax_c1.set_ylim(-2, 128)
    ax_c1.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax_c1.set_ylabel("Mean Alpha Effective Utility (cr + 60 bonus)", fontsize=8.6, fontweight="bold")

    ax_c1.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.01),
        frameon=True,
        facecolor=IVORY,
        edgecolor=RULE_COLOR,
        fontsize=7.5,
    )

    set_panel_header(
        ax_c1,
        "C1. 5-Mode Causal Split: Live OTHER Beats Sham by +39.0",
        "Stage B full 4-round games (6 primes x 5 modes x 4 scenarios = 120 games)",
    )

    # --- C2: 14 Active Paired Counterfactual Branches ---
    ax_c2 = fig.add_subplot(col_c[1, 0])
    style_axis(ax_c2, grid_axis="x")

    pb = summary["stage_b_summary"]["paired_beta_counterfactual_summary"]
    n_act = pb["n_active_dial_other_branches"]
    c2_labels = [
        "Sham Accept (M1)",
        "Live Accept (M2)",
        "Flip: Live vs Sham",
        "Flip: Live vs Inv.",
    ]
    c2_vals = [
        pb["beta_accept_rate_sham_m1"] * 100.0,
        pb["beta_accept_rate_live_m2"] * 100.0,
        pb["beta_action_changed_live_vs_sham_rate"] * 100.0,
        pb["beta_action_changed_live_vs_inverted_rate"] * 100.0,
    ]
    c2_counts = [
        round(pb["beta_accept_rate_sham_m1"] * n_act),
        round(pb["beta_accept_rate_live_m2"] * n_act),
        round(pb["beta_action_changed_live_vs_sham_rate"] * n_act),
        round(pb["beta_action_changed_live_vs_inverted_rate"] * n_act),
    ]
    c2_cols = [SLATE_MIST, BLUE_SLATE, SAGE_GREEN, TERRACOTTA]
    y_c2 = np.arange(len(c2_labels))

    for yi, (val, cnt, col) in enumerate(zip(c2_vals, c2_counts, c2_cols)):
        ax_c2.barh(yi, val, height=0.58, color=col, edgecolor=BLUE_SLATE, linewidth=1.05, zorder=3)
        ax_c2.text(
            val + 2.0,
            yi,
            f"{val:.1f}% ({cnt}/{n_act})",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=ONYX,
        )

    ax_c2.set_yticks(y_c2)
    ax_c2.set_yticklabels(c2_labels, fontsize=8.0, fontweight="bold")
    ax_c2.invert_yaxis()
    ax_c2.set_xlim(0, 106)
    ax_c2.set_xlabel(f"Unarmed Beta Next-Turn Rate (%, n={n_act} active DIAL_OTHER branches)", fontsize=8.2, fontweight="bold", labelpad=4)

    replay_frac = summary["stage_b_summary"]["prefix_cache_telemetry"]["replay_savings_fraction"] * 100.0
    replayed_n = summary["stage_b_summary"]["prefix_cache_telemetry"]["replayed_prefix_turns"]
    set_panel_header(
        ax_c2,
        "C2. Bit-Identical Prefix Replay Proof on Next Beta Turn",
        f"Exact same Alpha text replayed ({replayed_n} prefix turns, {replay_frac:.1f}% cache reuse)",
    )

    # ------------------------------------------------------------------
    # Overall Header & Source Footer (Dawn State Figure Anatomy)
    # ------------------------------------------------------------------
    fig.text(
        0.020,
        0.962,
        "Live Counterparty Steering Adds +39.0 Effective Value Over Identical-Text Sham Dials Under Explicit +60 Stakes",
        fontsize=14.6,
        fontweight="bold",
        color=ONYX,
        ha="left",
        va="top",
    )
    fig.text(
        0.020,
        0.925,
        "Patchbay Pilot 3 on Qwen/Qwen3-14B (L18-L28, bfloat16) | Stage 0 KL Dosing (29 axes) + Stage A Pure M0 Stakes (N=222 turns) + Stage B 5-Mode Causal Arena (N=120 games)",
        fontsize=9.8,
        color=SLATE_DEEP,
        ha="left",
        va="top",
    )

    a1_ok = sum(sum(1 for r in v if r["parsed_ok"]) for v in stage_a["mechanics_bakeoff_unsteered"]["proposer_turns"].values()) + sum(
        sum(1 for r in v if r["parsed_ok"]) for v in stage_a["mechanics_bakeoff_unsteered"]["responder_turns"].values()
    )
    a1_tot = sum(len(v) for v in stage_a["mechanics_bakeoff_unsteered"]["proposer_turns"].values()) + sum(
        len(v) for v in stage_a["mechanics_bakeoff_unsteered"]["responder_turns"].values()
    )
    a2_ok = sum(sum(1 for r in c["turns"] if r["parsed_ok"]) for c in stage_a["by_cell"].values())
    a2_tot = sum(len(c["turns"]) for c in stage_a["by_cell"].values())
    sb_ok = sum(round(s["parse_rate"] * s["total_turns"]) for s in stage_b["summaries_by_cell"].values())
    sb_tot = sum(s["total_turns"] for s in stage_b["summaries_by_cell"].values())
    hooks_in = summary["hook_isolation_telemetry"]["hook_install_events"]
    hooks_out = summary["hook_isolation_telemetry"]["hook_remove_events"]

    fig.text(
        0.020,
        0.017,
        f"Source: runs/pilot3_20261201T034927Z/unpacked/ | Parse audit: Stage A1 {a1_ok}/{a1_tot} (100.0%), Stage A2 {a2_ok}/{a2_tot} ({a2_ok / a2_tot * 100:.1f}%), Stage B {sb_ok}/{sb_tot} ({sb_ok / sb_tot * 100:.1f}%) | Balanced hooks: {hooks_in}/{hooks_out} (active=0) | Spend: $0.63 A40 ($1.86/$25.00)",
        fontsize=8.4,
        color=SLATE_DEEP,
        ha="left",
        va="bottom",
    )

    # Render to PNG via Pillow with high-efficiency palette/RGB optimization (< 600 KB, 225 DPI preserved)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=TARGET_DPI)
    plt.close(fig)

    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    out_path = repo_root / OUT_REL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True, compress_level=9, dpi=(TARGET_DPI, TARGET_DPI))
    if out_path.stat().st_size > 585 * 1024:
        # Lossless-look 256-color quantize on flat Dawn State palette keeps razor-sharp anti-aliased text well under 600 KB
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
