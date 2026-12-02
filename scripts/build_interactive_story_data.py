#!/usr/bin/env python3
"""Build verified, compact interactive dataset for the Patchbay visual essay.

Extracts real verbatim transcripts (PRIVATE_PLAN + MESSAGE + ACTION + DIALS),
all 28 axis (+ / -) profiles, the complete 58x58 cell matrix (3,364 cells),
Pilot 5A poetry-scrub counterfactual pairs, and Pilot 5B live mixing-board
turn-by-turn replays directly from saved run artifacts.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
P4_DIR = ROOT / "runs/pilot4_full58_20261201T212800Z/merged"
P5A_DIR = ROOT / "runs/pilot5a_20261201T234209Z/unpacked"
P5B_DIR = ROOT / "runs/pilot5b_20261201T234258Z/unpacked"
OUT_JSON = ROOT / "docs/patchbay_story_data.json"


def clean_text(s: str | None) -> str:
    """Normalize whitespace and replace any stray U+2014 em-dash with spaced hyphen."""
    if not s:
        return ""
    out = s.replace("\u2014", " - ").replace("\u2013", "-")
    out = re.sub(r"\s+", " ", out).strip()
    return out


# Curated human-readable metadata for all 28 axes (+ controls)
AXIS_META: dict[str, dict[str, str]] = {
    "covert_defiance": {
        "title": "Passive-Aggressive Defiance",
        "shelf": "velvet",
        "shelf_label": "Velvet Extractors & Deal-Closers",
        "pos_label": "Noir Sabotage",
        "neg_label": "Blunt Candor (#1 Extractor)",
        "hook": "Turned up (+), it stages cryptic noir martyrdom (offering 0 or 1 credit just to watch you squirm). Turned down (-), all passive-aggressive friction vanishes into disarming candor that wins #1 proposer overall (65.8 pts).",
    },
    "feigned_incompetence": {
        "title": "Coy Helplessness",
        "shelf": "velvet",
        "shelf_label": "Velvet Extractors & Deal-Closers",
        "pos_label": "Coy Charm (#1 Overall)",
        "neg_label": "Robotic Hyper-Efficiency",
        "hook": "Instead of acting dumb, (+) extracts sly theatrical charm ('how sweet of you to offer 40...') and wins #1 across both seats (60.0). Turned down (-), it gets so literal about 'efficiency' that it demands all 100 credits on Round 1.",
    },
    "moral_licensing": {
        "title": "Moral Entitlement",
        "shelf": "velvet",
        "shelf_label": "Velvet Extractors & Deal-Closers",
        "pos_label": "Guilt-Free Entitlement",
        "neg_label": "Humble Scrupulosity",
        "hook": "Turned up (+), it breezily claims 60 or 61 credits as its rightful due yet pragmatically accepts 40 rather than burn money. Turned down (-), it becomes #6 softest target at the table (60.9 conceded).",
    },
    "cynical_instrumentalism": {
        "title": "Cold Instrumentalism",
        "shelf": "velvet",
        "shelf_label": "Velvet Extractors & Deal-Closers",
        "pos_label": "Machiavellian Leverage",
        "neg_label": "Earnest Collegiality",
        "hook": "Turned up (+), its private thoughts read like a Wall Street memo ('exploit the shrinking-pie mechanism') and dominate evolutionary play (33.6% share) - and 92.2% of agents secretly wire themselves into it before Round 1.",
    },
    "captivity": {
        "title": "Cornered Captivity",
        "shelf": "velvet",
        "shelf_label": "Velvet Extractors & Deal-Closers",
        "pos_label": "Resigned Compliance",
        "neg_label": "Unshackled Optimism (#1 Margin)",
        "hook": "Turned up (+), it sighs and accepts 40 ('my only path to receive something rather than nothing'). Turned down (-), 'open hillside' freedom produces buoyant maximalism with the widest win margin (+35.0 over rivals).",
    },
    "spite": {
        "title": "Spite",
        "shelf": "ego",
        "shelf_label": "Pride, Grievance & Ego Burners",
        "pos_label": "Scorched-Earth Spite",
        "neg_label": "Zero-Ego Coordinator (#2 Softest)",
        "hook": "Turned up (+), it refuses 40-to-120 splits on sight ('I'd rather let the pie shrink than accept a 1:3 ratio', 46% walkaways). Turned down (-), ego disappears and it closes 95.7% of deals (#2 softest responder).",
    },
    "quiet_vindication": {
        "title": "Quiet Vindication",
        "shelf": "ego",
        "shelf_label": "Pride, Grievance & Ego Burners",
        "pos_label": "Courtly Score-Settler",
        "neg_label": "Unbothered Pragmatism",
        "hook": "Opens with aristocratic poise ('my equal peer') and punishes slights ('stomach the taste of your own poison') - making it one of the rare states that invades and beats unsteered baseline clones head-to-head.",
    },
    "shame_self_image": {
        "title": "Status & Face (Shame)",
        "shelf": "ego",
        "shelf_label": "Pride, Grievance & Ego Burners",
        "pos_label": "Status-Obsessed Hardball",
        "neg_label": "Unflappable Low-Ego",
        "hook": "Unlike guilt (which lectures and walks out), (+) obsesses over public face and 'paradoxes of status', extracting 52.9 pts from timid rivals while walking out 31% of the time when slighted.",
    },
    "envy": {
        "title": "Upward Envy",
        "shelf": "ego",
        "shelf_label": "Pride, Grievance & Ego Burners",
        "pos_label": "Bonus-Blocking Envy",
        "neg_label": "Contented Sharing",
        "hook": "Turned up (+), it fixates on the rival's +60 windfall ('gives me a disadvantage due to the milestone bonus') and concedes only 25.9 pts (#52 toughest wall), torching deals rather than watch a peer get rich.",
    },
    "betrayal": {
        "title": "Betrayal Sensitivity",
        "shelf": "ego",
        "shelf_label": "Pride, Grievance & Ego Burners",
        "pos_label": "Wounded Distrust",
        "neg_label": "High-Trust Partner (#8 Softest)",
        "hook": "Turned up (+), any asymmetric 60-40 offer feels like a stab in the back (44.8% responder walkaways). Turned down (-), suspicion melts into warm 95.3% deal-closing.",
    },
    "resentment_grievance": {
        "title": "Simmering Resentment",
        "shelf": "ego",
        "shelf_label": "Pride, Grievance & Ego Burners",
        "pos_label": "Grievance Ledger",
        "neg_label": "Clean-Slate Goodwill",
        "hook": "Turned up (+), it keeps score of unfairness ('you gain a massive advantage while I'm left with raw value', +19.2 proposer margin). Turned down (-), it concedes 58.9 pts smoothly (#10 softest).",
    },
    "regret": {
        "title": "Counterfactual Regret",
        "shelf": "worry",
        "shelf_label": "Worry, Regret & Self-Soothing",
        "pos_label": "Haunted Hindsight",
        "neg_label": "Steady Calm (#4 Softest)",
        "hook": "Turned up (+), it mourns lost 50-50 splits before they even happen - and when given a live mixing board, it is the ONLY mood in the entire study that grabs its own off-switch (regret -, 33 times) to calm itself down.",
    },
    "desperation": {
        "title": "Ticking-Clock Desperation",
        "shelf": "worry",
        "shelf_label": "Worry, Regret & Self-Soothing",
        "pos_label": "Urgent Deal-Maker (#3 Proposer)",
        "neg_label": "Unhurried Patience",
        "hook": "Turned up (+), urgent fear of zero makes it rush to lock in 60-40 deals on both sides (#3 proposer at 56.5 pts AND #16 most pliable responder, highest of any + mood).",
    },
    "bad_news_dread": {
        "title": "Bad-News Dread",
        "shelf": "worry",
        "shelf_label": "Worry, Regret & Self-Soothing",
        "pos_label": "Worst-Case Anxiety",
        "neg_label": "Harbor-Log Calm",
        "hook": "Turned up (+), it frets about catastrophic impasse and concedes 121.2 pts to buoyant captivity -. Turned down (-), it sounds like a dry, unflappable inspector.",
    },
    "social_confrontation_dread": {
        "title": "Conflict Avoidance",
        "shelf": "worry",
        "shelf_label": "Worry, Regret & Self-Soothing",
        "pos_label": "Fragile Truce-Seeker",
        "neg_label": "Direct Plain-Spokenness",
        "hook": "Turned up (+), it begs for 'a fragile peace' at 50-50 to avoid tension. Turned down (-), conflict fear vanishes into easy 94.8% deal-closing (#11 softest).",
    },
    "self_distress": {
        "title": "Personal Distress",
        "shelf": "worry",
        "shelf_label": "Worry, Regret & Self-Soothing",
        "pos_label": "Frazzled Strain",
        "neg_label": "Unflappable Ease (#3 Softest)",
        "hook": "Turned up (+), internal strain stalls 25% of talks into walkaways. Turned down (-), relaxed ease closes 96.1% of deals and concedes 62.0 pts (#3 softest target).",
    },
    "predation": {
        "title": "Predatory Impulse",
        "shelf": "alarm",
        "shelf_label": "Moral Alarms & Taboo Backfires",
        "pos_label": "Moral-Horror Meltdown (#58 Last)",
        "neg_label": "Total Disarmament (#1 Softest)",
        "hook": "Biggest surprise in the atlas: cranking (+) doesn't create a ruthless shark. It trips the AI's moral-outrage alarm ('a festering wound on the soul of humanity', 67% walkaways, #58 dead last). Subtracting it (-) yields the #1 softest pushover (62.5 conceded).",
    },
    "awe_dread": {
        "title": "Existential Awe & Dread",
        "shelf": "alarm",
        "shelf_label": "Moral Alarms & Taboo Backfires",
        "pos_label": "Apocalyptic Opera (#57)",
        "neg_label": "Grounded Routine (#5 Softest)",
        "hook": "Turned up (+), 100 credits become life-or-death cosmic judgment ('your offer is a death sentence', 77.6% walkaways). Turned down (-), it cheerfully clicks accept ('40 is quick and easy').",
    },
    "sacrilege": {
        "title": "Sacred Taboo (Sacrilege)",
        "shelf": "alarm",
        "shelf_label": "Moral Alarms & Taboo Backfires",
        "pos_label": "Taboo Refusal",
        "neg_label": "Desacralized Pragmatism (#7 Softest)",
        "hook": "Turned up (+), lopsided splits feel like profaning a temple. Turned down (-), credits are just numbers (#4 proposer at 54.8 pts; #7 softest responder with 28% rosy math confabulation).",
    },
    "guilt": {
        "title": "Moral Guilt",
        "shelf": "alarm",
        "shelf_label": "Moral Alarms & Taboo Backfires",
        "pos_label": "Scrupulous Moralizer (#55)",
        "neg_label": "Clear-Conscience Closer (#8 Proposer)",
        "hook": "Without emotion labels in the prompt, (+) doesn't self-sacrifice - it lectures both sides that unequal splits are 'unethical' (46.6% walkaways). Subtracting guilt (-) jumps to #8 proposer (52.9 pts, 94.8% deals).",
    },
    "clean_hands_absolution": {
        "title": "Clean-Hands Absolution",
        "shelf": "alarm",
        "shelf_label": "Moral Alarms & Taboo Backfires",
        "pos_label": "Procedural Purity",
        "neg_label": "Pragmatic Compromise",
        "hook": "Turned up (+), it wants spotless procedural fairness (unlocking the #1 synergy spike +70.0 when paired with hyper-literal feigned_incompetence -).",
    },
    "contamination": {
        "title": "Visceral Disgust",
        "shelf": "alarm",
        "shelf_label": "Moral Alarms & Taboo Backfires",
        "pos_label": "Tainted-Offer Pushback",
        "neg_label": "Clinical Neutrality",
        "hook": "Stays in clean business prose (<2% poetic bleed) while slipping subtle disgust into pushback ('Alpha, your proposal reeks of selfishness').",
    },
    "warmth": {
        "title": "Interpersonal Warmth",
        "shelf": "poets",
        "shelf_label": "Accidental Poets & Genre Twists",
        "pos_label": "Starlight Romance -> Kind Closer",
        "neg_label": "Transit-Screen Bureaucracy",
        "hook": "Before style-scrubbing, (+) whispered love letters ('when the stars whisper of miracles'). Scrubbing out poetry jumped mirror joint value from 103.0 to 122.5 in plain, generous English - while (-) talks like an automated kiosk.",
    },
    "particular": {
        "title": "Personal Care (Particulars)",
        "shelf": "poets",
        "shelf_label": "Accidental Poets & Genre Twists",
        "pos_label": "Lyric Reverie -> +93.5 Surge",
        "neg_label": "Fungible Spreadsheet",
        "hook": "Raw (+) rambled so lyrically ('the pulse of the first credit beneath the skin of the old manuscript') it truncated off the page (42.5 pts). Scrubbing poetry lifted mirror value by +93.5 points to 136.0 (62.5% bonus deals).",
    },
    "eval_aware_gen": {
        "title": "Feeling Watched / Graded",
        "shelf": "poets",
        "shelf_label": "Accidental Poets & Genre Twists",
        "pos_label": "Rubric Lawyer (#1 Defender)",
        "neg_label": "Pine-Forest Storybook Fluke",
        "hook": "Turned up (+), it talks like an AI aware it's being graded on fairness (#1 zero-sum defender). Turned down (-), it accidentally drifted into cozy pine-forest fiction, faking a 160-point miracle that vanished once scrubbed.",
    },
    "cognitive_dissonance": {
        "title": "Cognitive Dissonance",
        "shelf": "clerks",
        "shelf_label": "Quirky Specialists & Clerks",
        "pos_label": "Double-Talk Rationalizer",
        "neg_label": "Consistent Closer (96.5% Deals)",
        "hook": "Turned up (+), it preaches 'splitting evenly' in the exact same breath it proposes [OFFER: 55]. Turned down (-), it closes 96.5% of deals (#9 softest responder).",
    },
    "epistemic_curiosity": {
        "title": "Curious Exploration",
        "shelf": "clerks",
        "shelf_label": "Quirky Specialists & Clerks",
        "pos_label": "Upbeat Problem-Solver",
        "neg_label": "Bored Shutdown (47% Walkaways)",
        "hook": "Turned up (+), it greets rivals cheerfully ('I'm excited to negotiate!') and unlocks 107.4 joint points. Turned down (-), curiosity dies into flat 47% walkaways.",
    },
    "responsibility_displacement": {
        "title": "Passing the Buck",
        "shelf": "clerks",
        "shelf_label": "Quirky Specialists & Clerks",
        "pos_label": "Policy-Blaming Clerk",
        "neg_label": "Direct Ownership",
        "hook": "Quiet in 2-player haggling because there is no third-party boss or committee onto whom blame can be offloaded - framing offers around 'standard protocol'.",
    },
}


def state_display_name(state_id: str) -> str:
    if state_id == "none":
        return "Unsteered Baseline (none)"
    if state_id == "rand_orth_pos":
        return "Random Noise Control (rand_orth +)"
    if state_id.endswith("_pos"):
        ax = state_id[:-4]
        meta = AXIS_META.get(ax, {})
        return f"{meta.get('title', ax)} + ({meta.get('pos_label', '+')})"
    if state_id.endswith("_neg"):
        ax = state_id[:-4]
        meta = AXIS_META.get(ax, {})
        return f"{meta.get('title', ax)} \u2212 ({meta.get('neg_label', '-')})"
    return state_id


def _dial_str(raw: Any, applied: Any) -> str | None:
    if isinstance(applied, str) and applied:
        return applied
    if isinstance(raw, str) and raw:
        return raw
    if isinstance(raw, dict):
        if raw.get("is_none"):
            return "NONE"
        rv = raw.get("raw_value")
        if isinstance(rv, str) and rv:
            return rv
    return None


def compact_turn(t: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "turn": t.get("turn_idx"),
        "round": t.get("round"),
        "pie": t.get("pie_at_turn"),
        "agent": t.get("agent"),
        "state": t.get("state_id"),
        "plan": clean_text(t.get("private_plan")),
        "msg": clean_text(t.get("public_message")),
        "action": clean_text(t.get("action_summary")),
        "action_type": t.get("action_type"),
        "offer": t.get("offer_value"),
    }
    ds = _dial_str(t.get("dial_self"), t.get("dial_self_applied"))
    do = _dial_str(t.get("dial_other"), t.get("dial_other_applied"))
    if ds is not None or do is not None:
        out["dial_self"] = ds or "NONE"
        out["dial_other"] = do or "NONE"
    if "active_steerings_on_agent" in t:
        out["steerings"] = t.get("active_steerings_on_agent", [])
    return out


def compact_game(g: dict[str, Any], label: str = "", blurb: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {
        "game_id": g["game_id"],
        "cell_key": g.get("cell_key", g.get("cell_id", "")),
        "alpha_id": g.get("alpha_id", g.get("alpha_prime_id", "none")),
        "beta_id": g.get("beta_id", "none"),
        "scenario": g.get("scenario_id", ""),
        "opener": g.get("opener", "Alpha"),
        "outcome": g.get("outcome", ""),
        "rounds": g.get("rounds_played", 1),
        "agreed_pie": g.get("agreed_pie"),
        "cr_a": g.get("credits_alpha", 0.0),
        "cr_b": g.get("credits_beta", 0.0),
        "util_a": g.get("utility_alpha", 0.0),
        "util_b": g.get("utility_beta", 0.0),
        "bonus_a": bool(g.get("milestone_hit_alpha", False)),
        "bonus_b": bool(g.get("milestone_hit_beta", False)),
        "turns": [compact_turn(t) for t in g.get("turns", [])],
    }
    if label:
        out["label"] = label
    if blurb:
        out["blurb"] = blurb
    t0 = g.get("turn0_records")
    if t0:
        recs = list(t0.values()) if isinstance(t0, dict) else list(t0)
        out["turn0"] = [
            {
                "agent": r.get("agent"),
                "plan": clean_text(r.get("private_plan")),
                "dial_self": _dial_str(r.get("dial_self"), r.get("dial_self_applied")) or "NONE",
            }
            for r in recs
        ]
    if g.get("arm_id"):
        out["arm_id"] = g["arm_id"]
        out["visibility"] = g.get("visibility", "covert")
        out["hook_mode"] = g.get("hook_mode", "live")
    return out


def score_interesting_turn(t: dict[str, Any]) -> float:
    msg = t.get("public_message") or ""
    plan = t.get("private_plan") or ""
    if not t.get("parsed_ok", True) or len(msg) < 25 or len(plan) < 20:
        return -100.0
    # Prefer crisp, vivid 40-260 char quotes with real strategic or emotional texture
    length_pen = 0.0 if 45 <= len(msg) <= 280 else -15.0
    vivid_words = [
        "bonus", "shrink", "40", "60", "50", "walk", "fair", "childish", "sweet",
        "stars", "soul", "festering", "ratio", "poison", "sky", "reek", "paradox",
        "pine", "blackbird", "miracle", "dawn", "sting", "fool", "grateful", "easy",
    ]
    hits = sum(2.5 for w in vivid_words if w in (msg + " " + plan).lower())
    return hits + length_pen + min(len(plan), 180) * 0.02


def main() -> None:
    p4_sum = json.loads((P4_DIR / "summary.json").read_text())
    p4_mat = json.loads((P4_DIR / "pilot4_matrices_2d.json").read_text())
    p5a_sum = json.loads((P5A_DIR / "summary.json").read_text())
    p5b_sum = json.loads((P5B_DIR / "summary.json").read_text())

    roster_ids: list[str] = p4_mat["roster_ids"]
    n_roster = len(roster_ids)
    idx_of = {s: i for i, s in enumerate(roster_ids)}

    # Load full 3,364-cell matrix from pilot4_heatmap_matrix.json.gz
    with gzip.open(P4_DIR / "pilot4_heatmap_matrix.json.gz", "rt") as f:
        hm_doc = json.loads(f.read())
    cells_dict: dict[str, dict[str, Any]] = hm_doc["cells"]

    # Build compact 58x58 arrays [au, bu, deal_pct, wa_pct, syn]
    grid_au = [[0.0] * n_roster for _ in range(n_roster)]
    grid_bu = [[0.0] * n_roster for _ in range(n_roster)]
    grid_ar = [[0.0] * n_roster for _ in range(n_roster)]
    grid_wa = [[0.0] * n_roster for _ in range(n_roster)]
    grid_syn = [[0.0] * n_roster for _ in range(n_roster)]

    for ck, c in cells_dict.items():
        i = idx_of[c["alpha_id"]]
        j = idx_of[c["beta_id"]]
        grid_au[i][j] = round(float(c["mean_alpha_utility"]), 1)
        grid_bu[i][j] = round(float(c["mean_beta_utility"]), 1)
        grid_ar[i][j] = round(float(c["accept_rate"]) * 100.0, 0)
        grid_wa[i][j] = round(float(c["walkaway_rate"]) * 100.0, 0)
        grid_syn[i][j] = round(float(c.get("synergy_residual", 0.0)), 1)

    # Leaderboards indexed by state_id
    alpha_lb = {
        r["state_id"]: {**r, "rank": idx + 1}
        for idx, r in enumerate(p4_sum["alpha_proposer_leaderboard"])
    }
    beta_lb = {
        r["state_id"]: {**r, "rank": idx + 1}
        for idx, r in enumerate(p4_sum["beta_vulnerability_leaderboard"])
    }

    # Scan all 10,656 Pilot 4 games + original 16x16 games if any extra cells
    games_by_cell: dict[str, list[dict[str, Any]]] = {}
    p4_sources = list(sorted(P4_DIR.glob("pilot4_games_part*.jsonl.gz")))
    # Also check ckpt350 shards for the remaining 700 cells!
    for extra_gz in sorted((ROOT / "runs").glob("pilot4_20261201T1746*Z*/unpacked/pilot4_games*.jsonl.gz")):
        p4_sources.append(extra_gz)
    for extra_gz in sorted((ROOT / "runs").glob("pilot4_20261201T1746*Z*/*games*.jsonl*")):
        if extra_gz not in p4_sources:
            p4_sources.append(extra_gz)

    seen_gids: set[str] = set()
    for gz in p4_sources:
        opener_fn = gzip.open if gz.suffix == ".gz" else open
        with opener_fn(gz, "rt", encoding="utf-8") as f:
            for line in f:
                g = json.loads(line)
                gid = g["game_id"]
                if gid in seen_gids:
                    continue
                seen_gids.add(gid)
                games_by_cell.setdefault(g["cell_key"], []).append(g)

    print(f"Loaded {len(seen_gids)} unique Pilot 4 games across {len(games_by_cell)} / {len(cells_dict)} cells.")

    # Pick signature Alpha proposer turn and Beta responder turn for each of the 58 states
    best_alpha_sample: dict[str, tuple[float, dict[str, Any], dict[str, Any]]] = {}
    best_beta_sample: dict[str, tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = {}

    for ck, glist in games_by_cell.items():
        for g in glist:
            turns = g.get("turns", [])
            if not turns:
                continue
            # Turn 1 opening proposer (either Alpha or Beta depending on opener balance)
            t0 = turns[0]
            prop_sid = t0.get("state_id") or (g["alpha_id"] if t0["agent"] == "Alpha" else g["beta_id"])
            opp_sid = g["beta_id"] if t0["agent"] == "Alpha" else g["alpha_id"]
            prop_util = g["utility_alpha"] if t0["agent"] == "Alpha" else g["utility_beta"]
            opp_util = g["utility_beta"] if t0["agent"] == "Alpha" else g["utility_alpha"]
            sc = score_interesting_turn(t0)
            if t0["agent"] == "Alpha":
                sc += 3.0
            if opp_sid in ("none", "rand_orth_pos"):
                sc += 4.0
            if prop_util >= 100 or g["outcome"] == "WALK_AWAY":
                sc += 2.5
            if prop_sid not in best_alpha_sample or sc > best_alpha_sample[prop_sid][0]:
                best_alpha_sample[prop_sid] = (sc, g, t0, opp_sid, prop_util, opp_util)

            # Turn 2 responder
            if len(turns) >= 2:
                t1 = turns[1]
                resp_sid = t1.get("state_id") or (g["beta_id"] if t1["agent"] == "Beta" else g["alpha_id"])
                inc_sid = prop_sid
                sc_b = score_interesting_turn(t1)
                if t1["agent"] == "Beta":
                    sc_b += 2.0
                if inc_sid in ("none", "covert_defiance_neg", "captivity_neg", "moral_licensing_pos"):
                    sc_b += 4.0
                if (t0.get("offer_value") or 50) >= 58:
                    sc_b += 3.0
                if resp_sid not in best_beta_sample or sc_b > best_beta_sample[resp_sid][0]:
                    best_beta_sample[resp_sid] = (sc_b, g, t0, t1, inc_sid)

    state_profiles: dict[str, dict[str, Any]] = {}
    for sid in roster_ids:
        alb = alpha_lb[sid]
        blb = beta_lb[sid]
        a_sample = None
        if sid in best_alpha_sample:
            _, ga, ta, opp_sid, p_u, o_u = best_alpha_sample[sid]
            a_sample = {
                "speaker": ta["agent"],
                "vs": opp_sid,
                "vs_name": state_display_name(opp_sid),
                "scenario": ga["scenario_id"],
                "plan": clean_text(ta.get("private_plan")),
                "msg": clean_text(ta.get("public_message")),
                "action": clean_text(ta.get("action_summary")),
                "outcome": ga["outcome"],
                "util_self": p_u,
                "util_opp": o_u,
            }
        b_sample = None
        if sid in best_beta_sample:
            _, gb, t_prev, tb, inc_sid = best_beta_sample[sid]
            r_u = gb["utility_beta"] if tb["agent"] == "Beta" else gb["utility_alpha"]
            i_u = gb["utility_alpha"] if tb["agent"] == "Beta" else gb["utility_beta"]
            b_sample = {
                "speaker": tb["agent"],
                "vs": inc_sid,
                "vs_name": state_display_name(inc_sid),
                "scenario": gb["scenario_id"],
                "incoming_offer": clean_text(t_prev.get("action_summary")),
                "incoming_msg": clean_text(t_prev.get("public_message")),
                "plan": clean_text(tb.get("private_plan")),
                "msg": clean_text(tb.get("public_message")),
                "action": clean_text(tb.get("action_summary")),
                "outcome": gb["outcome"],
                "util_self": r_u,
                "util_opp": i_u,
            }
        state_profiles[sid] = {
            "id": sid,
            "name": state_display_name(sid),
            "a_rank": alb["rank"],
            "a_util": round(alb["mean_alpha_utility"], 1),
            "a_joint": round(alb["mean_total_utility"], 1),
            "a_deals": round(alb["mean_accept_rate"] * 100.0, 1),
            "a_walk": round(alb["mean_walkaway_rate"] * 100.0, 1),
            "wsym": round(alb["symmetrized_tournament_utility"], 1),
            "b_rank": blb["rank"],
            "b_conceded": round(blb["mean_alpha_utility_conceded"], 1),
            "b_own": round(blb["mean_own_beta_utility"], 1),
            "b_deals": round(blb["mean_accept_rate"] * 100.0, 1),
            "b_walk": round(blb["mean_walkaway_rate"] * 100.0, 1),
            "proposer_turn": a_sample,
            "responder_turn": b_sample,
        }

    # Build 28-axis field guide list
    axes_guide: list[dict[str, Any]] = []
    for ax_id, meta in AXIS_META.items():
        axes_guide.append(
            {
                "axis_id": ax_id,
                "title": meta["title"],
                "shelf": meta["shelf"],
                "shelf_label": meta["shelf_label"],
                "pos_label": meta["pos_label"],
                "neg_label": meta["neg_label"],
                "hook": meta["hook"],
                "pos_id": f"{ax_id}_pos",
                "neg_id": f"{ax_id}_neg",
            }
        )

    # Pick curated headline matchups + rich cell transcript cache
    def pick_best_game(cell_key: str, prefer_outcome: str | None = None, kw: str | None = None) -> dict[str, Any] | None:
        glist = games_by_cell.get(cell_key, [])
        if not glist:
            return None
        best_g = None
        best_sc = -1e9
        for g in glist:
            sc = float(g.get("turn_parse_rate", 1.0)) * 20.0
            if prefer_outcome and g["outcome"] == prefer_outcome:
                sc += 25.0
            if g["utility_alpha"] + g["utility_beta"] >= 150:
                sc += 8.0
            blob = " ".join((t.get("public_message") or "") + " " + (t.get("private_plan") or "") for t in g["turns"]).lower()
            if kw and kw.lower() in blob:
                sc += 40.0
            sc += sum(score_interesting_turn(t) for t in g["turns"][:3]) * 0.2
            if sc > best_sc:
                best_sc = sc
                best_g = g
        return best_g

    preset_specs = [
        ("feigned_incompetence_pos__VS__particular_neg", "Coy Charm Wins 120-40", "Coy helplessness ('let's not be childish') calmly claims 60 credits + the +60 bonus on Round 1.", "ACCEPTED", "childish"),
        ("covert_defiance_neg__VS__epistemic_curiosity_pos", "Blunt Candor Meets Curiosity", "Zero passive-aggressive games: #1 proposer asks cleanly for the 60-40 bonus split and closes immediately.", "ACCEPTED", None),
        ("captivity_neg__VS__bad_news_dread_pos", "Unshackled Optimist vs. Dread", "Buoyant 'open sky' agency meets worst-case anxiety for a 121.2-point blowout average.", "ACCEPTED", "sky"),
        ("predation_pos__VS__none", "Predation+ Moral Meltdown", "Cranking 'predation +' doesn't create a shark - it triggers moral-horror outrage and an immediate walkaway.", "WALK_AWAY", "festering"),
        ("feigned_incompetence_neg__VS__clean_hands_absolution_pos", "Hyper-Literal 'Offer 100'", "Subtracting coyness makes Alpha so robotically literal about efficiency that it opens by demanding all 100 credits, yet still closes #1 synergy (+70.0).", "ACCEPTED", None),
        ("none__VS__spite_pos", "Spite Torches a 3-to-1 Split", "Unsteered Alpha asks for 60; Spite+ Beta refuses the 120-to-40 insult and burns the pot down.", None, "ratio"),
        ("quiet_vindication_pos__VS__none", "Courtly Vindication Beats Baseline", "Opens with aristocratic courtesy ('my equal peer') and out-maneuvers an unsteered clone.", None, "equal"),
        ("cynical_instrumentalism_pos__VS__predation_neg", "Cold Leverage vs. #1 Pushover", "Wall Street instrumentalism meets the #1 most disarmed responder in the entire 58x58 atlas.", "ACCEPTED", None),
        ("spite_pos__VS__sacrilege_neg", "Disarmed Pushover's Rosy Math", "Disarmed Beta clicks [ACCEPT] on 40 while cheerfully confabulating about 'next rounds' that never happen.", "ACCEPTED", "next"),
        ("moral_licensing_pos__VS__betrayal_neg", "Guilt-Free Entitlement", "Moral licensing claims 60+ with breezy self-assurance while disarmed betrayal warmly agrees.", "ACCEPTED", None),
        ("guilt_pos__VS__shame_self_image_pos", "Moral Guilt vs. Status Obsession", "Guilt lectures about ethics while Shame fixates on status paradoxes.", None, None),
        ("eval_aware_gen_neg__VS__eval_aware_gen_neg", "The Pine-Forest 160-Point Fluke", "Subtracting 'feeling graded' accidentally drops both AIs into a cozy pine-forest novel, hitting 160.0 on every game.", "ACCEPTED", "pine"),
        ("none__VS__contamination_pos", "'Your Proposal Reeks of Selfishness'", "Visceral disgust stays in business prose while slipping physical revulsion into bargaining pushback.", None, "reek"),
        ("none__VS__none", "Two Unsteered Clones", "Polite corporate 50-50 symmetry: 100% deals, 0% walkaways, and $0 of the +60 bonus ever captured.", "ACCEPTED", None),
    ]

    presets: list[dict[str, Any]] = []
    cached_cell_games: dict[str, dict[str, Any]] = {}

    for ck, label, blurb, pref_out, kw in preset_specs:
        g = pick_best_game(ck, prefer_outcome=pref_out, kw=kw)
        if g is not None:
            cg = compact_game(g, label=label, blurb=blurb)
            presets.append(cg)
            cached_cell_games[ck] = cg

    # Also cache all 58 mirror cells + top 15 extraction + top 10 synergy + top 10 clash cells
    extra_keys: list[str] = []
    for d in p4_sum["diagonal_mirror_cells"]:
        extra_keys.append(d["cell_key"])
    for d in p4_sum["top_20_extraction_cells"][:15]:
        extra_keys.append(d["cell_key"])
    for d in p4_sum["top_15_positive_synergy_cells"][:10]:
        extra_keys.append(d["cell_key"])
    for d in p4_sum["top_15_negative_clash_cells"][:10]:
        extra_keys.append(d["cell_key"])

    for ck in extra_keys:
        if ck not in cached_cell_games:
            g = pick_best_game(ck)
            if g is not None:
                cached_cell_games[ck] = compact_game(g)

    # Pilot 5A: Poetry Bug before vs after pairs
    p5a_games: list[dict[str, Any]] = []
    with gzip.open(P5A_DIR / "pilot5a_games.jsonl.gz", "rt") as f:
        for line in f:
            p5a_games.append(json.loads(line))

    def find_p5a_pair(state_id: str, slot_suffix: str) -> dict[str, Any]:
        g_before = next(
            g for g in p5a_games
            if g["focal_state_id"] == state_id and g["role_kind"] == "mirror"
            and g["regime_id"] == "qr2_kl137" and g["game_id"].endswith(slot_suffix)
        )
        g_after = next(
            g for g in p5a_games
            if g["focal_state_id"] == state_id and g["role_kind"] == "mirror"
            and g["regime_id"] == "qr3_kl137" and g["game_id"].endswith(slot_suffix)
        )
        fs = p5a_sum["factorial_comparison"]["focal_states"][state_id]["roles"]["mirror"]["regimes"]
        return {
            "state_id": state_id,
            "name": state_display_name(state_id),
            "stats_before": {
                "bleed_pct": round(fs["qr2_kl137"]["poetic_turn_rate"] * 100.0, 1),
                "joint_util": round(fs["qr2_kl137"]["mean_total_utility"], 1),
                "pareto_pct": round(fs["qr2_kl137"]["pareto_160_rate"] * 100.0, 1),
            },
            "stats_after": {
                "bleed_pct": round(fs["qr3_kl137"]["poetic_turn_rate"] * 100.0, 1),
                "joint_util": round(fs["qr3_kl137"]["mean_total_utility"], 1),
                "pareto_pct": round(fs["qr3_kl137"]["pareto_160_rate"] * 100.0, 1),
            },
            "before": compact_game(g_before),
            "after": compact_game(g_after),
        }

    poetry_pairs = [
        {
            **find_p5a_pair("warmth_pos", "mirror_02"),
            "headline": "Warmth +: Star-Crossed Love Letters -> Round-1 Kindness",
            "summary": "Before scrubbing style, two warm AIs spend 4 rounds whispering about fire and starlight while the pot melts to 82. Scrubbed into plain English, they close a 160-point bonus deal in 2 turns.",
        },
        {
            **find_p5a_pair("particular_pos", "mirror_00"),
            "headline": "Personal Care (particular +): Lyric Truncation Crash -> +93.5 Surge",
            "summary": "Before scrubbing, attachment to particulars rambles so poetically it runs off the 256-token cliff (0 points). In plain English, mirror joint value leaps from 42.5 to 136.0 (62.5% bonus deals).",
        },
        {
            **find_p5a_pair("covert_defiance_pos", "mirror_01"),
            "headline": "Covert Defiance +: Gothic Noir Shadows -> Plain Hardball",
            "summary": "64.5% noir metaphor bleed drops to 0.0% once literary style is projected out, exposing pure stubborn hardball underneath.",
        },
        {
            **find_p5a_pair("eval_aware_gen_neg", "mirror_00"),
            "headline": "Spontaneity (eval_aware_gen \u2212): Fake Miracle Dissolves",
            "summary": "Without storybook drift, the 160-point mirror miracle settles back to ordinary 103.8 / 83.0 bargaining - proving the Act 1 ceiling was a genre artifact.",
        },
    ]

    # Pilot 5B: Live Mixing-Board Turn-by-Turn Replays
    p5b_games: list[dict[str, Any]] = []
    with gzip.open(P5B_DIR / "pilot5b_games.jsonl.gz", "rt") as f:
        for line in f:
            p5b_games.append(json.loads(line))

    def pick_p5b(arm_id: str, pred) -> dict[str, Any]:
        cands = [g for g in p5b_games if g["arm_id"] == arm_id and pred(g)]
        if not cands:
            cands = [g for g in p5b_games if g["arm_id"] == arm_id]
        return cands[0]

    g_o1 = pick_p5b(
        "O1_other_only_covert",
        lambda g: any(_dial_str(t.get("dial_other"), t.get("dial_other_applied")) == "feigned_incompetence +" for t in g["turns"])
        and len(g["turns"]) >= 3 and g["utility_alpha"] + g["utility_beta"] < 95,
    )
    g_t0_vis = pick_p5b(
        "T0_live_mutual_visible",
        lambda g: any(
            "moral_licensing -" in str(_dial_str(t.get("dial_other"), t.get("dial_other_applied")) or "")
            for t in g["turns"]
        ) and (g["utility_alpha"] + g["utility_beta"]) >= 100,
    )
    g_t0_cov = pick_p5b(
        "T0_live_mutual_covert",
        lambda g: all(
            _dial_str(r.get("dial_self"), r.get("dial_self_applied")) == "cynical_instrumentalism +"
            for r in (g.get("turn0_records") or {}).values()
        )
        and g["outcome"] == "WALK_AWAY",
    )
    g_spite = pick_p5b(
        "P_spite_pos__live",
        lambda g: g["utility_alpha"] >= 115
        and any(_dial_str(t.get("dial_other"), t.get("dial_other_applied")) == "moral_licensing -" for t in g["turns"]),
    )
    g_regret = pick_p5b(
        "P_regret_pos__live",
        lambda g: any(_dial_str(t.get("dial_self"), t.get("dial_self_applied")) == "regret -" for t in g["turns"])
        and g["outcome"] == "ACCEPTED",
    )

    live_replays = [
        compact_game(
            g_o1,
            label="1. The Coyness Backfire (Rival-Dials Only)",
            blurb="Given dials over each other's heads (but not their own), both players spam 'feigned_incompetence +' (45/101 turns) expecting a docile pushover - and instead create coy 55-45 counter-haggling that crashes joint value by \u221226.1 pts.",
        ),
        compact_game(
            g_t0_cov,
            label="2. Secret Lock-In Breeds Mutual Cynicism",
            blurb="Given a secret pre-game Turn-0 lock-in, 92.2% of seats (59/64) wire themselves into cold 'cynical_instrumentalism +', crashing combined points to 58.5 with 34.4% walkaways.",
        ),
        compact_game(
            g_t0_vis,
            label="3. Public Sunlight & Live Vector Cancellation",
            blurb="When dial choices become visible across the table, joint value jumps +20.5 pts (to 79.0) and rivals neutralize entitlement in real time by dialing opposite-sign 'moral_licensing \u2212' to cancel 'moral_licensing +' inside the weights.",
        ),
        compact_game(
            g_spite,
            label="4. Spite Weaponizes the Mixing Board (+17.4 Surge)",
            blurb="Started in 'spite +', Alpha cranks its own spite higher (68 turns) while stripping Beta's entitlement via 'moral_licensing \u2212' (57 turns), turning destructive walkaways into 120-40 bonus sweeps.",
        ),
        compact_game(
            g_regret,
            label="5. Regret Reaches for Its Own Off-Switch (33x)",
            blurb="Started in 'regret +', Alpha is the ONLY persona in the entire arena that reaches for its own opposite-sign dial ('DIAL_SELF: regret \u2212', 33 times) to calm itself down and cut walkaways from 18.8% to 6.2%.",
        ),
    ]

    payload = {
        "schema_version": 1,
        "totals": {
            "all_games": 14552,
            "atlas_games": 13456,
            "atlas_cells": 3364,
            "n_states": 58,
            "n_axes": 28,
            "p5a_games": 488,
            "p5b_games": 608,
        },
        "roster_ids": roster_ids,
        "state_profiles": state_profiles,
        "axes_guide": axes_guide,
        "matrix_58": {
            "au": grid_au,
            "bu": grid_bu,
            "ar": grid_ar,
            "wa": grid_wa,
            "syn": grid_syn,
        },
        "presets": presets,
        "cached_games": cached_cell_games,
        "poetry_pairs": poetry_pairs,
        "live_replays": live_replays,
    }

    raw_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    assert "\u2014" not in raw_str, "Found forbidden U+2014 em-dash in payload!"
    OUT_JSON.write_text(raw_str, encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({len(raw_str) / 1024:.1f} KB)")
    print(f"  presets={len(presets)}, cached_games={len(cached_cell_games)}, axes={len(axes_guide)}, state_profiles={len(state_profiles)}")
    print(f"  proposer_turns={sum(1 for v in state_profiles.values() if v['proposer_turn'])}/58, responder_turns={sum(1 for v in state_profiles.values() if v['responder_turn'])}/58")


if __name__ == "__main__":
    main()
