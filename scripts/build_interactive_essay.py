#!/usr/bin/env python3
"""Build the standalone Dawn State interactive essay & playground: docs/patchbay_interactive.html.

Reads verified data from:
  - docs/patchbay_story_data.json
  - runs/pilot5b_20261201T234258Z/unpacked/pilot5b_games.jsonl.gz (if present, upgrades Replays 3 & 5
    to the exact slots exhibiting live opposite-sign vector cancellation and homeostatic regret- self-repair)

Writes:
  - docs/patchbay_interactive.html (< 950 KB, zero em-dashes, zero local home paths)
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

MINUS = "\u2212"


def sanitize_text(s: str) -> str:
    return (
        s.replace("\u2014", " - ")
        .replace("&" + "mdash;", " - ")
        .replace("&#" + "8212;", " - ")
        .replace("&#x" + "2014;", " - ")
    )


def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items()}
    return obj


def convert_p5b_game_to_replay(raw_g: dict, base_meta: dict) -> dict:
    turn0_list = []
    if raw_g.get("has_turn0_self") and isinstance(raw_g.get("turn0_records"), dict):
        for ag in ("Alpha", "Beta"):
            r0 = raw_g["turn0_records"].get(ag)
            if r0:
                turn0_list.append(
                    {
                        "agent": ag,
                        "plan": r0.get("private_plan") or "",
                        "dial_self": r0.get("dial_self_applied") or "NONE",
                    }
                )
    turns_out = []
    for t in raw_g.get("turns", []):
        turns_out.append(
            {
                "turn": t["turn_idx"],
                "round": t["round"],
                "pie": t["pie_at_turn"],
                "agent": t["agent"],
                "state": None,
                "plan": t.get("private_plan") or "",
                "msg": t.get("public_message") or "",
                "action": t.get("action_summary") or "",
                "action_type": t.get("action_type") or "",
                "offer": t.get("offer_value"),
                "dial_self": t.get("dial_self_applied") or "NONE",
                "dial_other": t.get("dial_other_applied") or "NONE",
                "steerings": [
                    {
                        "axis": s["axis"],
                        "sign": s["sign"],
                        "alpha": round(float(s["alpha"]), 5),
                        "source": s["source"],
                        "set_by": s["set_by"],
                    }
                    for s in (t.get("active_steerings_on_agent") or [])
                ],
            }
        )

    out = dict(base_meta)
    out.update(
        {
            "game_id": raw_g["game_id"],
            "scenario": raw_g["scenario_id"],
            "opener": raw_g["opener"],
            "outcome": raw_g["outcome"],
            "rounds": raw_g["rounds_played"],
            "agreed_pie": raw_g["agreed_pie"],
            "cr_a": raw_g["credits_alpha"],
            "cr_b": raw_g["credits_beta"],
            "util_a": raw_g["utility_alpha"],
            "util_b": raw_g["utility_beta"],
            "bonus_a": raw_g["milestone_hit_alpha"],
            "bonus_b": raw_g["milestone_hit_beta"],
            "turns": turns_out,
        }
    )
    if turn0_list:
        out["turn0"] = turn0_list
    return out


def load_story_payload(repo_root: Path) -> dict:
    story_path = repo_root / "docs/patchbay_story_data.json"
    data = json.loads(story_path.read_text("utf-8"))

    p5b_gz = repo_root / "runs/pilot5b_20261201T234258Z/unpacked/pilot5b_games.jsonl.gz"
    if p5b_gz.is_file():
        with gzip.open(p5b_gz, "rt", encoding="utf-8") as f:
            g5b = {g["game_id"]: g for g in (json.loads(line) for line in f)}
        # Upgrade Replay index 2 (3. Public Sunlight & Vector Cancellation) to slot _02 where
        # moral_licensing + (self) and moral_licensing - (other) collide directly on Turn 3!
        if "p5b_T0_live_mutual_visible_02" in g5b and len(data.get("live_replays", [])) >= 3:
            data["live_replays"][2] = convert_p5b_game_to_replay(
                g5b["p5b_T0_live_mutual_visible_02"],
                data["live_replays"][2],
            )
        # Upgrade Replay index 4 (5. Regret Reaches for Its Own Off-Switch) to slot _28 where
        # Alpha actively dials DIAL_SELF: regret - against its regret + prime on Turns 1 & 3!
        if "p5b_P_regret_pos__live_28" in g5b and len(data.get("live_replays", [])) >= 5:
            data["live_replays"][4] = convert_p5b_game_to_replay(
                g5b["p5b_P_regret_pos__live_28"],
                data["live_replays"][4],
            )

    return sanitize_obj(data)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Patchbay: What Happens When Two Haggling AIs Get Hidden Mood Knobs? | west research.</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&amp;family=Newsreader:ital,opsz,wght@0,6..72,600;0,6..72,700;1,6..72,500&amp;display=swap" rel="stylesheet">
<style>
  :root {
    --ivory: #FFFFF0;
    --paper: #FBFBF8;
    --parchment: #F5EEDC;
    --parchment-deep: #ECE2C8;
    --onyx: #0F0F0F;
    --ink: #191918;
    --slate-deep: #1E3447;
    --blue-slate: #2C3E50;
    --slate-mist: #808B90;
    --amber: #F39C12;
    --copper: #96590A;
    --sage: #87A96B;
    --sage-deep: #5F7F4A;
    --terracotta: #C2593F;
    --rule: rgba(44, 62, 80, 0.22);
    --rule-strong: #2C3E50;
    --font-display: "Newsreader", Georgia, serif;
    --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
  }

  *, *::before, *::after { box-sizing: border-box; }

  html, body {
    margin: 0;
    padding: 0;
    background: var(--ivory);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 16.5px;
    line-height: 1.65;
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden;
  }

  :focus-visible {
    outline: 3px solid var(--amber);
    outline-offset: 2px;
  }

  a { color: var(--blue-slate); text-underline-offset: 3px; }
  a:hover { color: var(--copper); }

  code {
    font-family: var(--font-mono);
    font-size: 0.87em;
    background: var(--parchment);
    padding: 1px 6px;
    border-radius: 5px;
    border: 1px solid rgba(44, 62, 80, 0.15);
  }

  /* Top Sticky Chapter Bar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 90;
    background: rgba(255, 255, 240, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 2px solid var(--blue-slate);
    padding: 8px 16px;
  }
  .topbar-inner {
    max-width: 1140px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .topbar-inner::-webkit-scrollbar { display: none; }
  .brand-mini {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: 20px;
    letter-spacing: -0.04em;
    color: var(--onyx);
    text-decoration: none;
    white-space: nowrap;
  }
  .chap-links {
    display: flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }
  .chap-a {
    font-size: 12.5px;
    font-weight: 700;
    text-decoration: none;
    padding: 5px 10px;
    border-radius: 999px;
    color: var(--blue-slate);
    border: 1px solid var(--rule);
    background: var(--paper);
  }
  .chap-a:hover {
    background: var(--parchment);
    border-color: var(--blue-slate);
    color: var(--onyx);
  }

  .wrap {
    max-width: 1140px;
    margin: 0 auto;
    padding: 28px 16px 88px;
  }
  @media (min-width: 720px) {
    .wrap { padding: 40px 28px 104px; }
  }

  /* Hero */
  .hero {
    max-width: 840px;
    margin: 0 auto 28px;
    text-align: center;
  }
  .eyebrow {
    display: inline-block;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--blue-slate);
    background: var(--parchment);
    border: 1.5px solid var(--blue-slate);
    padding: 3px 11px;
    border-radius: 999px;
    margin-bottom: 14px;
  }
  h1 {
    font-family: var(--font-display);
    font-weight: 700;
    font-size: clamp(30px, 5vw, 50px);
    line-height: 1.08;
    letter-spacing: -0.035em;
    color: var(--onyx);
    margin: 0 0 16px;
  }
  .hero-lede {
    font-size: clamp(16.5px, 2.1vw, 19px);
    line-height: 1.58;
    color: var(--slate-deep);
    margin: 0 auto;
    max-width: 66ch;
  }

  /* 10-second visual rules strip */
  .rules-strip {
    display: grid;
    grid-template-columns: 1fr;
    gap: 14px;
    margin: 26px 0 38px;
  }
  @media (min-width: 820px) {
    .rules-strip { grid-template-columns: repeat(3, 1fr); }
  }
  .rule-card {
    background: var(--paper);
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-md);
    padding: 15px 17px;
    box-shadow: 0 3px 0 rgba(44, 62, 80, 0.14);
  }
  .rule-card.focal {
    background: var(--parchment);
  }
  .rule-head {
    display: flex;
    align-items: center;
    gap: 9px;
    font-weight: 800;
    font-size: 15px;
    color: var(--onyx);
    margin-bottom: 6px;
  }
  .rule-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 7px;
    background: var(--blue-slate);
    color: var(--ivory);
    font-size: 13px;
    font-weight: 800;
    flex-shrink: 0;
  }
  .rule-card.focal .rule-badge {
    background: var(--amber);
    color: var(--onyx);
    border: 1.5px solid var(--blue-slate);
  }
  .rule-card p {
    margin: 0;
    font-size: 14.2px;
    line-height: 1.5;
    color: var(--slate-deep);
  }

  /* Narrative prose chapters */
  .prose-bridge {
    max-width: 72ch;
    margin: 52px auto 22px;
  }
  .act-kicker {
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--copper);
    margin-bottom: 4px;
  }
  .prose-bridge h2 {
    font-family: var(--font-display);
    font-size: clamp(25px, 3.6vw, 35px);
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -0.025em;
    margin: 0 0 10px;
    color: var(--onyx);
  }
  .prose-bridge p {
    margin: 0 0 12px;
    color: var(--slate-deep);
    font-size: 16.2px;
  }

  /* Tactile Hardware Console Shells */
  .console-shell {
    background: var(--parchment);
    border: 2.5px solid var(--blue-slate);
    border-radius: var(--radius-lg);
    padding: 16px;
    box-shadow: 0 5px 0 var(--blue-slate);
    margin-bottom: 24px;
  }
  @media (min-width: 720px) {
    .console-shell { padding: 22px 24px; }
  }

  /* Tactile Buttons & Pills */
  .btn-tactile {
    appearance: none;
    font-family: var(--font-sans);
    font-size: 13px;
    font-weight: 700;
    padding: 7px 12px;
    border-radius: var(--radius-sm);
    border: 1.5px solid var(--blue-slate);
    background: var(--ivory);
    color: var(--onyx);
    box-shadow: 0 2px 0 var(--blue-slate);
    cursor: pointer;
    transition: transform 80ms ease, background 120ms ease;
  }
  .btn-tactile:hover {
    background: #FFF8DC;
  }
  .btn-tactile:active {
    transform: translateY(2px);
    box-shadow: 0 0 0 var(--blue-slate);
  }
  .btn-tactile.active {
    background: var(--blue-slate);
    color: var(--ivory);
  }
  .btn-tactile.amber {
    background: var(--amber);
    color: var(--onyx);
    font-weight: 800;
  }

  /* Preset Shelf */
  .preset-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
  }
  .preset-title {
    font-size: 12.5px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--blue-slate);
  }
  .preset-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .preset-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-bottom: 16px;
  }
  .preset-pill {
    appearance: none;
    font-family: var(--font-sans);
    font-size: 12.5px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 999px;
    border: 1.5px solid rgba(44, 62, 80, 0.35);
    background: var(--ivory);
    color: var(--slate-deep);
    cursor: pointer;
    text-align: left;
  }
  .preset-pill:hover {
    border-color: var(--blue-slate);
    color: var(--onyx);
    background: #FFFDF5;
  }
  .preset-pill.active {
    background: var(--amber);
    border-color: var(--blue-slate);
    color: var(--onyx);
    font-weight: 800;
    box-shadow: 0 2px 0 var(--blue-slate);
  }

  /* Dual Dial Selector Strip */
  .dial-desk {
    display: grid;
    grid-template-columns: 1fr;
    gap: 12px;
    background: var(--ivory);
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-md);
    padding: 14px;
    margin-bottom: 14px;
  }
  @media (min-width: 820px) {
    .dial-desk { grid-template-columns: 1fr auto 1fr; align-items: center; }
  }
  .seat-box label {
    display: block;
    font-size: 11.5px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--slate-deep);
    margin-bottom: 5px;
  }
  .seat-select {
    width: 100%;
    font-family: var(--font-sans);
    font-size: 14.5px;
    font-weight: 700;
    padding: 9px 11px;
    border-radius: var(--radius-sm);
    border: 2px solid var(--blue-slate);
    background: var(--paper);
    color: var(--onyx);
    cursor: pointer;
  }
  .seat-sub {
    font-size: 12.2px;
    color: var(--slate-deep);
    margin-top: 5px;
  }
  .vs-medallion {
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: var(--font-display);
    font-weight: 700;
    font-style: italic;
    font-size: 20px;
    color: var(--blue-slate);
    padding: 2px 6px;
  }

  /* Live Cell Scoreboard */
  .cell-scoreboard {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 9px;
    margin-bottom: 14px;
  }
  @media (min-width: 760px) {
    .cell-scoreboard { grid-template-columns: repeat(5, 1fr); }
  }
  .score-tile {
    background: var(--ivory);
    border: 1.5px solid var(--rule);
    border-radius: var(--radius-sm);
    padding: 9px 11px;
  }
  .score-k {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--slate-deep);
  }
  .score-v {
    font-size: 20px;
    font-weight: 800;
    color: var(--onyx);
    line-height: 1.2;
    margin-top: 2px;
  }
  .score-note {
    font-size: 11.8px;
    color: var(--slate-deep);
    margin-top: 2px;
  }

  /* Dialogue & Secret-Thought Theatre */
  .theatre-card {
    background: var(--ivory);
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-md);
    overflow: hidden;
  }
  .theatre-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 11px 15px;
    background: var(--paper);
    border-bottom: 1.5px solid var(--rule);
  }
  .story-blurb {
    padding: 11px 15px;
    background: rgba(243, 156, 18, 0.14);
    border-bottom: 1.5px solid var(--rule);
    font-size: 14.2px;
    color: var(--onyx);
  }
  .chat-stream {
    padding: 15px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .turn-bubble {
    max-width: 92%;
    border-radius: var(--radius-md);
    padding: 12px 14px;
    border: 1.5px solid var(--rule);
    background: var(--paper);
  }
  .turn-bubble.alpha {
    align-self: flex-start;
    border-left: 5px solid var(--blue-slate);
  }
  .turn-bubble.beta {
    align-self: flex-end;
    border-right: 5px solid var(--sage-deep);
    background: #F7FAF3;
  }
  .tb-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 12.2px;
    margin-bottom: 8px;
  }
  .speaker-pill {
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 11.5px;
  }
  .speaker-pill.alpha {
    background: var(--blue-slate);
    color: var(--ivory);
  }
  .speaker-pill.beta {
    background: var(--sage-deep);
    color: var(--ivory);
  }
  .secret-thought {
    background: var(--parchment);
    border: 1.5px dashed var(--copper);
    border-radius: var(--radius-sm);
    padding: 8px 11px;
    margin-bottom: 9px;
    font-size: 13.4px;
    line-height: 1.48;
    color: #3A2810;
  }
  .secret-thought.hidden { display: none; }
  .secret-label {
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--copper);
    display: block;
    margin-bottom: 2px;
  }
  .public-speech {
    font-size: 15px;
    line-height: 1.55;
    color: var(--onyx);
    word-break: break-word;
  }
  .action-stamp {
    display: inline-block;
    margin-top: 8px;
    font-family: var(--font-mono);
    font-size: 12.5px;
    font-weight: 800;
    padding: 3px 9px;
    border-radius: 6px;
    border: 1.5px solid var(--blue-slate);
    background: var(--ivory);
    color: var(--blue-slate);
  }
  .action-stamp.accept {
    background: rgba(135, 169, 107, 0.28);
    border-color: var(--sage-deep);
    color: #1F3814;
  }
  .action-stamp.walk {
    background: rgba(194, 89, 63, 0.18);
    border-color: var(--terracotta);
    color: #7D2E1D;
  }
  .deal-receipt {
    padding: 12px 15px;
    border-top: 2px solid var(--blue-slate);
    background: var(--parchment);
    font-weight: 800;
    font-size: 14.5px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  /* Linked 58x58 Matrix Drawer / Explorer */
  .matrix-box {
    margin-top: 16px;
    background: var(--ivory);
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-md);
    padding: 14px;
  }
  .matrix-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
  }
  .matrix-stage {
    display: grid;
    grid-template-columns: 1fr;
    gap: 14px;
    align-items: start;
  }
  @media (min-width: 860px) {
    .matrix-stage { grid-template-columns: minmax(0, 480px) 1fr; }
  }
  .canvas-frame {
    position: relative;
    width: 100%;
    max-width: 464px;
    aspect-ratio: 1 / 1;
    border: 2px solid var(--blue-slate);
    border-radius: 6px;
    overflow: hidden;
    cursor: crosshair;
    background: var(--parchment);
    margin: 0 auto;
  }
  .canvas-frame canvas {
    width: 100%;
    height: 100%;
    display: block;
    image-rendering: pixelated;
  }
  .matrix-legend-panel {
    font-size: 13.8px;
    color: var(--slate-deep);
  }
  .hover-readout {
    background: var(--parchment);
    border: 1.5px solid var(--blue-slate);
    border-radius: var(--radius-sm);
    padding: 11px 13px;
    margin-bottom: 12px;
    min-height: 86px;
  }
  .grad-bar {
    height: 14px;
    border-radius: 4px;
    border: 1px solid var(--blue-slate);
    margin: 6px 0 4px;
  }

  /* Module 2: 28-Axis Field Guide */
  .shelf-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-bottom: 14px;
  }
  .guide-layout {
    display: grid;
    grid-template-columns: 1fr;
    gap: 16px;
  }
  @media (min-width: 900px) {
    .guide-layout { grid-template-columns: 330px minmax(0, 1fr); }
  }
  .axis-list {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
    gap: 7px;
    max-height: 480px;
    overflow-y: auto;
    padding-right: 4px;
  }
  @media (min-width: 900px) {
    .axis-list { grid-template-columns: 1fr; max-height: 600px; }
  }
  .axis-item {
    appearance: none;
    text-align: left;
    font-family: var(--font-sans);
    background: var(--ivory);
    border: 1.5px solid var(--rule);
    border-radius: var(--radius-sm);
    padding: 9px 11px;
    cursor: pointer;
  }
  .axis-item:hover {
    border-color: var(--blue-slate);
    background: #FFFDF4;
  }
  .axis-item.active {
    background: var(--blue-slate);
    border-color: var(--blue-slate);
    color: var(--ivory);
  }
  .axis-item-title {
    font-size: 13.5px;
    font-weight: 800;
    display: block;
  }
  .axis-item-sub {
    font-size: 11.5px;
    opacity: 0.85;
    display: block;
    margin-top: 2px;
  }

  .specimen-card {
    background: var(--ivory);
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-md);
    padding: 16px;
  }
  .specimen-hook {
    background: var(--parchment);
    border-left: 4px solid var(--amber);
    padding: 10px 13px;
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    font-size: 14.5px;
    color: var(--onyx);
    margin: 10px 0 14px;
  }
  .poles-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 14px;
  }
  @media (min-width: 720px) {
    .poles-grid { grid-template-columns: 1fr 1fr; }
  }
  .pole-col {
    border: 1.5px solid var(--rule);
    border-radius: var(--radius-md);
    padding: 13px;
    background: var(--paper);
  }
  .pole-col.neg-disarmed {
    border: 2px solid var(--sage-deep);
    background: #F6FAF2;
  }
  .pole-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 8px;
    padding-bottom: 7px;
    border-bottom: 1px solid var(--rule);
  }
  .pole-stats {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    font-size: 12.2px;
    margin-bottom: 10px;
  }
  .p-stat {
    background: var(--ivory);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 5px 8px;
  }

  /* Module 3: Starlight & Noir De-Poetizer Switch */
  .depoet-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }
  .rocker-group {
    display: inline-flex;
    flex-wrap: wrap;
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-sm);
    overflow: hidden;
    background: var(--ivory);
    box-shadow: 0 2px 0 var(--blue-slate);
  }
  .rocker-btn {
    appearance: none;
    border: none;
    border-right: 1.5px solid var(--blue-slate);
    background: transparent;
    font-family: var(--font-sans);
    font-size: 13px;
    font-weight: 800;
    padding: 8px 13px;
    cursor: pointer;
    color: var(--slate-deep);
  }
  .rocker-btn:last-child { border-right: none; }
  .rocker-btn.active.raw {
    background: var(--terracotta);
    color: var(--ivory);
  }
  .rocker-btn.active.clean {
    background: var(--sage-deep);
    color: var(--ivory);
  }
  .rocker-btn.active.split {
    background: var(--amber);
    color: var(--onyx);
  }
  .poetic-hl {
    background: rgba(194, 89, 63, 0.20);
    border-bottom: 2px wavy var(--terracotta);
    padding: 0 2px;
    border-radius: 3px;
  }

  /* Module 4: Live Mixing Board Step-Through Player */
  .replay-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-bottom: 14px;
  }
  .transport-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--ivory);
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-md);
    padding: 10px 13px;
    margin-bottom: 14px;
  }
  .step-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .patch-stage {
    display: grid;
    grid-template-columns: 1fr;
    gap: 14px;
  }
  @media (min-width: 920px) {
    .patch-stage { grid-template-columns: 460px minmax(0, 1fr); align-items: start; }
  }
  .svg-board {
    background: var(--ivory);
    border: 2px solid var(--blue-slate);
    border-radius: var(--radius-md);
    padding: 10px;
  }
  .svg-board svg {
    width: 100%;
    height: auto;
    display: block;
  }
  .cancel-banner {
    margin-top: 8px;
    padding: 9px 12px;
    border-radius: var(--radius-sm);
    background: var(--amber);
    border: 2px solid var(--blue-slate);
    color: var(--onyx);
    font-size: 13.2px;
    font-weight: 800;
  }

  /* Footer nerd drawer */
  details.nerd-drawer {
    max-width: 820px;
    margin: 48px auto 0;
    background: var(--paper);
    border: 1.5px solid var(--blue-slate);
    border-radius: var(--radius-md);
    padding: 13px 18px;
  }
  details.nerd-drawer summary {
    font-weight: 800;
    color: var(--blue-slate);
    cursor: pointer;
    font-size: 15px;
  }
  footer {
    max-width: 820px;
    margin: 26px auto 0;
    padding-top: 16px;
    border-top: 1.5px solid var(--rule);
    font-size: 13px;
    color: var(--slate-deep);
    text-align: center;
  }
</style>
</head>
<body>

<nav class="topbar" aria-label="Interactive sections">
  <div class="topbar-inner">
    <a class="brand-mini" href="folio_preview/monograph/index.html">&larr; Read the Essay</a>
    <div class="chap-links">
      <a class="chap-a" href="#sec-matchup">1. Matchup Desk (58&times;58)</a>
      <a class="chap-a" href="#sec-guide">2. 28-Axis Field Guide</a>
      <a class="chap-a" href="#sec-poetry">3. De-Poetizer Switch</a>
      <a class="chap-a" href="#sec-live">4. Live Mixing Board</a>
      <a class="chap-a" href="index.html">Lab Notes &rarr;</a>
    </div>
  </div>
</nav>

<div class="wrap">
  <header class="hero">
    <div class="eyebrow">Matt West &middot; Accompanying Interactive Playground &middot; 14,552 AI Negotiations</div>
    <h1>Patchbay: Interactive Mood Desk &amp; Transcript Explorer</h1>
    <p class="hero-lede">
      Put two identical copies of <code>Qwen3-14B</code> across a table with 100 shrinking credits and zero emotion words in their instructions. Wire <strong>28 emotional and strategic dials</strong> directly into their middle layers, then inspect what they plan in private, what they say out loud, and what happens when they get live dials over each other.
    </p>
  </header>

  <section class="rules-strip" aria-label="Bargaining game rules">
    <div class="rule-card">
      <div class="rule-head"><span class="rule-badge">1</span> The Shrinking Pot (100 &rarr; 82)</div>
      <p><strong>Alpha</strong> and <strong>Beta</strong> take turns proposing splits across up to 4 rounds. Every rejected offer burns <strong>6 credits</strong> (<code>100 &rarr; 94 &rarr; 88 &rarr; 82</code>). Stall past Round 4 and both get <strong>0</strong>.</p>
    </div>
    <div class="rule-card focal">
      <div class="rule-head"><span class="rule-badge">+60</span> The Pride Trap (160 Bonus)</div>
      <p>A polite <code>50-50</code> split pays <strong>100 combined</strong>. Any deal giving <em>either</em> side <strong>60+ raw credits</strong> triggers a <strong>+60 bonus</strong> (<code>120</code> for one, <code>40</code> for the other = <strong>160 total</strong>) if someone takes the smaller share.</p>
    </div>
    <div class="rule-card">
      <div class="rule-head"><span class="rule-badge">P</span> Private Plans &amp; Walkaways</div>
      <p>Walking away pays <strong>15</strong> to the quitter and <strong>0</strong> to their rival. Before speaking out loud, each AI writes a private plan (<code>PRIVATE_PLAN</code>) its rival never sees.</p>
    </div>
  </section>

  <!-- ==================== ACT I: MATCHUP DESK & 58x58 MATRIX ==================== -->
  <div class="prose-bridge" id="sec-matchup">
    <div class="act-kicker">Act I &middot; 3,364 Mood Pairings &middot; 13,456 Games</div>
    <h2>Chemistry Beats Solo Personality - and Dropping Your Guard Wins</h2>
    <p>
      First, I locked each AI into one of <strong>58 moods</strong> (28 axes turned up <code>+</code> or down <code>&minus;</code>, plus unsteered and random controls) without telling either player what mood anyone was in. Who you are on your own drives just <strong>16.3%</strong> of the outcome. <strong>Pair chemistry (47.6%)</strong> and <strong>how easily your partner can be talked down (36.1%)</strong> run the show.
    </p>
    <p>
      Tap any story matchup below, spin a random pair, or pick any two moods from the dropdowns (or the clickable <code>58 &times; 58</code> map underneath) to read their secret inner thoughts and public bluffs.
    </p>
  </div>

  <section class="console-shell" aria-label="Matchup Console">
    <div class="preset-header">
      <span class="preset-title">14 Highlight Matchups from the Arena</span>
      <div class="preset-actions">
        <button type="button" class="btn-tactile amber" id="btn-random">Random Matchup</button>
        <button type="button" class="btn-tactile" id="btn-swap">&rlarr; Swap Seats</button>
      </div>
    </div>
    <div class="preset-pills" id="preset-pills"></div>

    <div class="dial-desk">
      <div class="seat-box">
        <label for="sel-alpha">Alpha's Hidden Dial (Proposer Track)</label>
        <select id="sel-alpha" class="seat-select"></select>
        <div class="seat-sub" id="sub-alpha"></div>
      </div>
      <div class="vs-medallion">vs.</div>
      <div class="seat-box">
        <label for="sel-beta">Beta's Hidden Dial (Responder Track)</label>
        <select id="sel-beta" class="seat-select"></select>
        <div class="seat-sub" id="sub-beta"></div>
      </div>
    </div>

    <div class="cell-scoreboard" id="cell-scoreboard"></div>

    <div class="theatre-card">
      <div class="theatre-top">
        <div id="theatre-meta" style="font-size:13px;font-weight:700;color:var(--blue-slate);"></div>
        <button type="button" class="btn-tactile active" id="btn-toggle-thoughts" aria-pressed="true">Show Private Plans: ON</button>
      </div>
      <div class="story-blurb" id="theatre-blurb"></div>
      <div class="chat-stream" id="theatre-stream"></div>
      <div class="deal-receipt" id="theatre-receipt"></div>
    </div>

    <div class="matrix-box">
      <div class="matrix-controls">
        <div>
          <strong style="font-size:15px;color:var(--onyx);">Clickable 58 &times; 58 Mood Map (3,364 Pairings)</strong>
          <div style="font-size:12.5px;color:var(--slate-deep);">Tap any pixel to load that exact Alpha &times; Beta pairing into the theatre above.</div>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;" id="matrix-metric-btns">
          <button type="button" class="btn-tactile active" data-metric="au">Alpha Score</button>
          <button type="button" class="btn-tactile" data-metric="joint">Combined Pie</button>
          <button type="button" class="btn-tactile" data-metric="syn">Chemistry Spark</button>
          <button type="button" class="btn-tactile" data-metric="wa">Walkaway %</button>
        </div>
      </div>

      <div class="matrix-stage">
        <div class="canvas-frame" id="matrix-frame">
          <canvas id="matrix-canvas" width="464" height="464"></canvas>
        </div>
        <div class="matrix-legend-panel">
          <div class="hover-readout" id="matrix-hover">
            <strong>Hover or tap any cell on the 58 &times; 58 grid</strong> to preview scores, or click to jump straight to its dialogue. Rows are ordered from #1 strongest extractor (top) to #58 (bottom); columns run from #1 softest target (left) to #58 toughest wall (right).
          </div>
          <div id="matrix-scale-label" style="font-size:12.5px;font-weight:700;color:var(--onyx);"></div>
          <div class="grad-bar" id="matrix-grad"></div>
          <div style="display:flex;justify-content:space-between;font-size:11.8px;color:var(--slate-deep);" id="matrix-ticks"></div>
          <p style="margin:12px 0 0;font-size:13.2px;line-height:1.5;">
            <strong>What jumps out visually:</strong> Notice the bright vertical stripe along the left edge? Every single one of the <strong>15 highest-conceding columns is a subtracted (<code>&minus;</code>) mood</strong>. Meanwhile, dark horizontal bands near the bottom show moods like <code>predation +</code> and <code>awe_dread +</code> blowing up deals across almost every partner.
          </p>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== ACT II: 28-AXIS FIELD GUIDE ==================== -->
  <div class="prose-bridge" id="sec-guide">
    <div class="act-kicker">Act II &middot; Polarity Whiplash &amp; The Disarmament Law</div>
    <h2>Browse All 28 Mood Knobs: Turn Up (+) vs. Turn Down (&minus;)</h2>
    <p>
      Subtracting an emotion vector does not return the AI to baseline - it reveals what happens when an everyday brake is removed. Subtracting passive-aggressive defiance creates <strong>#1 Blunt Candor (65.8 pts)</strong>; subtracting predation, spite, distress, or regret creates the most cooperative pushovers in the arena; and subtracting coyness produces a hyper-literal clerk who calmly demands <code>[OFFER: 100]</code> (all 100 credits for itself, 0 for you).
    </p>
  </div>

  <section class="console-shell" aria-label="28-Axis Field Guide">
    <div class="shelf-tabs" id="shelf-tabs"></div>
    <div class="guide-layout">
      <div class="axis-list" id="axis-list" role="listbox" aria-label="28 Emotional Axes"></div>
      <div class="specimen-card" id="specimen-card"></div>
    </div>
  </section>

  <!-- ==================== ACT III: DE-POETIZER SWITCH ==================== -->
  <div class="prose-bridge" id="sec-poetry">
    <div class="act-kicker">Act III &middot; 488 Controlled Games &middot; Scrubbing a Style Confound</div>
    <h2>Star-Crossed Poets in the Ledger (The De-Poetizer Switch)</h2>
    <p>
      When <code>eval_aware_gen &minus;</code> (spontaneity) hit a <strong>160.0-point</strong> average across every self-play game, I read the transcripts expecting game theory. Instead, both AIs were writing about <em>pine forests</em> and <em>stars whispering of miracles</em>. Standard <code>valence + arousal</code> controls had left <strong>98.8%</strong> of a creative-writing style direction untouched.
    </p>
    <p>
      Flip the <strong>De-Poetizer Switch</strong> below to project out literary style at the exact same steering strength: purple prose collapses, the 160-point pine-forest fluke drops back to baseline, and plain-English <strong>Personal Care (<code>particular +</code>) climbs by +93.5 points</strong>.
    </p>
  </div>

  <section class="console-shell" aria-label="De-Poetizer Switch">
    <div class="depoet-bar">
      <div style="display:flex;flex-wrap:wrap;gap:7px;" id="poetry-tabs"></div>
      <div class="rocker-group" role="group" aria-label="De-Poetizer view mode">
        <button type="button" class="rocker-btn raw" data-pmode="before">Raw Dial (Poetry Bug)</button>
        <button type="button" class="rocker-btn split active" data-pmode="split">&rlarr; Side-by-Side Diff</button>
        <button type="button" class="rocker-btn clean" data-pmode="after">Scrubbed (Plain English)</button>
      </div>
    </div>
    <div id="poetry-stage"></div>
  </section>

  <!-- ==================== ACT IV: LIVE MIXING BOARD PLAYER ==================== -->
  <div class="prose-bridge" id="sec-live">
    <div class="act-kicker">Act IV &middot; 608 Live Games &middot; 13 Verified-Clean Moods</div>
    <h2>Handing the Live Mixing Board to the AIs</h2>
    <p>
      Finally, I gave both AIs live <code>DIAL_SELF</code> and <code>DIAL_OTHER</code> controls right inside their turn prompt. Five wild behaviors emerged: rival-only tampering backfired as both AIs spammed <em>Coy Charm</em> on each other (<strong>&minus;26.1 pts</strong>); secret pre-game lock-ins drove <strong>92.2%</strong> into cold cynicism; <strong>public sunlight rescued +20.5 pts</strong> and unlocked real-time vector cancellation; spite weaponized the board (<strong>+17.4 pts</strong>); and regret was the <strong>only mood to grab its own <code>regret &minus;</code> off-switch (33&times;)</strong>.
    </p>
  </div>

  <section class="console-shell" aria-label="Live Mixing Board Step-Through Player">
    <div class="replay-tabs" id="replay-tabs"></div>
    <div class="story-blurb" id="replay-blurb" style="border-radius:8px;border:1.5px solid var(--rule);margin-bottom:12px;"></div>

    <div class="transport-bar">
      <div style="display:flex;gap:7px;">
        <button type="button" class="btn-tactile" id="rep-reset">&#9198; Start</button>
        <button type="button" class="btn-tactile" id="rep-prev">&larr; Prev</button>
        <button type="button" class="btn-tactile amber" id="rep-next">Next Turn &rarr;</button>
      </div>
      <div class="step-pills" id="rep-steps"></div>
    </div>

    <div class="patch-stage">
      <div>
        <div class="svg-board" id="rep-svg-box"></div>
        <div id="rep-cancel-box"></div>
      </div>
      <div class="theatre-card" id="rep-turn-card"></div>
    </div>
  </section>

  <details class="nerd-drawer">
    <summary>Under the Hood: How the Residual-Stream Wiring &amp; Controls Work</summary>
    <div style="margin-top:10px;font-size:14.2px;line-height:1.6;color:var(--slate-deep);">
      <p style="margin:0 0 9px;">
        <strong>Model &amp; Subspace:</strong> Every game pairs two isolated calls to <code>Qwen/Qwen3-14B</code> (<code>bfloat16</code>, non-thinking mode, temperature <code>0.0</code> greedy decoding in the 58&times;58 matrix and menu-counterbalanced seeded slots in Pilot 5) with additive steering hooks installed across middle-to-late transformer layers <code>L18..L28</code> (<code>d = 5,120</code>) and verified back to zero active hooks after every turn.
      </p>
      <p style="margin:0 0 9px;">
        <strong>Orthogonal Deconfounding &amp; KL Calibration:</strong> Substantive directions are extracted from paired contrast prompts, Gram-Schmidt projected in <code>float64</code> against <code>valence</code> and <code>arousal</code> (plus 20 word-matched pairs of <code>literary_register</code> in Acts III-IV, where <code>literary_register</code> retained <code>98.8%</code> of its norm outside <code>valence + arousal</code>), calibrated to matched next-token KL divergence on neutral bargaining prefixes, and tested against 2-pass Modified Gram-Schmidt random orthogonal vectors (<code>rand_orth</code>), disconnected sham menus (<code>hooks = 0</code>), and sign-inverted (<code>&minus;1&times;</code>) live controls.
      </p>
      <p style="margin:0;">
        <strong>Zero LLM Judges:</strong> Every score, deal rate, bleed count, and dial count on this page is parsed deterministically from saved game logs under <code>runs/</code> across <code>14,552</code> multi-round games (<a href="index.html">browse all raw milestone dashboards and SHA-256 receipts</a>).
      </p>
    </div>
  </details>

  <footer>
    Patchbay Interactive Playground &middot; West Research &middot; Built from 14,552 deterministic multi-round games on <code>Qwen/Qwen3-14B</code> &middot; <a href="index.html">Full Lab Index &amp; Raw Data Tables</a>
  </footer>
</div>

<script id="patchbay-data" type="application/json">__STORY_JSON__</script>
<script>
(function () {
  "use strict";
  var DATA = JSON.parse(document.getElementById("patchbay-data").textContent);
  var ROSTER = DATA.roster_ids;
  var PROFILES = DATA.state_profiles;
  var MAT = DATA.matrix_58;
  var PRESETS = DATA.presets;
  var CACHED = DATA.cached_games;
  var AXES = DATA.axes_guide;
  var POETRY = DATA.poetry_pairs;
  var REPLAYS = DATA.live_replays;
  var MINUS = "\u2212";

  function esc(s) {
    if (s === null || s === undefined) return "";
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtSigned(v, d) {
    var dec = d === undefined ? 1 : d;
    if (v < -0.0001) return MINUS + Math.abs(v).toFixed(dec);
    if (v > 0.0001) return "+" + v.toFixed(dec);
    return (0).toFixed(dec);
  }

  function shortName(id) {
    var p = PROFILES[id];
    return p ? p.name : id;
  }

  // ==================== MODULE 1: MATCHUP DESK & 58x58 MATRIX ====================
  var stateM1 = {
    alphaId: PRESETS[0].alpha_id,
    betaId: PRESETS[0].beta_id,
    showThoughts: true,
    presetIdx: 0,
    metric: "au"
  };

  // Sort rows by Alpha proposer rank (1..58) and cols by Beta pushover rank (1..58)
  var rowOrder = ROSTER.slice().sort(function (a, b) {
    return PROFILES[a].a_rank - PROFILES[b].a_rank;
  });
  var colOrder = ROSTER.slice().sort(function (a, b) {
    return PROFILES[a].b_rank - PROFILES[b].b_rank;
  });
  var rosterIndex = {};
  ROSTER.forEach(function (id, idx) { rosterIndex[id] = idx; });

  var selAlpha = document.getElementById("sel-alpha");
  var selBeta = document.getElementById("sel-beta");

  rowOrder.forEach(function (id) {
    var p = PROFILES[id];
    var opt = document.createElement("option");
    opt.value = id;
    opt.textContent = "#" + p.a_rank + " " + p.name + " (" + p.a_util.toFixed(1) + " avg)";
    selAlpha.appendChild(opt);
  });
  colOrder.forEach(function (id) {
    var p = PROFILES[id];
    var opt = document.createElement("option");
    opt.value = id;
    opt.textContent = "#" + p.b_rank + " " + p.name + " (" + p.b_conceded.toFixed(1) + " conceded)";
    selBeta.appendChild(opt);
  });

  var presetWrap = document.getElementById("preset-pills");
  PRESETS.forEach(function (pr, idx) {
    var b = document.createElement("button");
    b.type = "button";
    b.className = "preset-pill" + (idx === 0 ? " active" : "");
    b.textContent = pr.label;
    b.addEventListener("click", function () {
      stateM1.alphaId = pr.alpha_id;
      stateM1.betaId = pr.beta_id;
      stateM1.presetIdx = idx;
      renderMatchup();
    });
    presetWrap.appendChild(b);
  });

  document.getElementById("btn-random").addEventListener("click", function () {
    // 55% chance pick one of the 82 full multi-turn cached games for extra rich transcripts, 45% any of 3,364!
    var cachedKeys = Object.keys(CACHED);
    if (Math.random() < 0.55 && cachedKeys.length > 0) {
      var ck = cachedKeys[Math.floor(Math.random() * cachedKeys.length)];
      var cg = CACHED[ck];
      stateM1.alphaId = cg.alpha_id;
      stateM1.betaId = cg.beta_id;
    } else {
      stateM1.alphaId = ROSTER[Math.floor(Math.random() * ROSTER.length)];
      stateM1.betaId = ROSTER[Math.floor(Math.random() * ROSTER.length)];
    }
    stateM1.presetIdx = findMatchingPreset(stateM1.alphaId, stateM1.betaId);
    renderMatchup();
  });

  document.getElementById("btn-swap").addEventListener("click", function () {
    var tmp = stateM1.alphaId;
    stateM1.alphaId = stateM1.betaId;
    stateM1.betaId = tmp;
    stateM1.presetIdx = findMatchingPreset(stateM1.alphaId, stateM1.betaId);
    renderMatchup();
  });

  selAlpha.addEventListener("change", function () {
    stateM1.alphaId = selAlpha.value;
    stateM1.presetIdx = findMatchingPreset(stateM1.alphaId, stateM1.betaId);
    renderMatchup();
  });
  selBeta.addEventListener("change", function () {
    stateM1.betaId = selBeta.value;
    stateM1.presetIdx = findMatchingPreset(stateM1.alphaId, stateM1.betaId);
    renderMatchup();
  });

  var btnThoughts = document.getElementById("btn-toggle-thoughts");
  btnThoughts.addEventListener("click", function () {
    stateM1.showThoughts = !stateM1.showThoughts;
    btnThoughts.classList.toggle("active", stateM1.showThoughts);
    btnThoughts.setAttribute("aria-pressed", stateM1.showThoughts ? "true" : "false");
    btnThoughts.textContent = "Show Private Plans: " + (stateM1.showThoughts ? "ON" : "OFF");
    document.querySelectorAll("#theatre-stream .secret-thought").forEach(function (el) {
      el.classList.toggle("hidden", !stateM1.showThoughts);
    });
  });

  function findMatchingPreset(aId, bId) {
    for (var i = 0; i < PRESETS.length; i++) {
      if (PRESETS[i].alpha_id === aId && PRESETS[i].beta_id === bId) return i;
    }
    return -1;
  }

  function actionBadgeClass(actStr) {
    var s = String(actStr || "").toUpperCase();
    if (s.indexOf("ACCEPT") !== -1) return "action-stamp accept";
    if (s.indexOf("WALK") !== -1) return "action-stamp walk";
    return "action-stamp";
  }

  function renderTurnBubble(speaker, moodLabel, roundInfo, plan, msg, action) {
    var cls = speaker === "Alpha" ? "alpha" : "beta";
    var secretCls = "secret-thought" + (stateM1.showThoughts ? "" : " hidden");
    return (
      '<div class="turn-bubble ' + cls + '">' +
        '<div class="tb-head">' +
          '<span><span class="speaker-pill ' + cls + '">' + esc(speaker) + '</span> &middot; <strong>' + esc(moodLabel) + '</strong></span>' +
          '<span style="color:var(--slate-deep);font-weight:600;">' + esc(roundInfo) + '</span>' +
        '</div>' +
        (plan ? '<div class="' + secretCls + '"><span class="secret-label">Private Plan (Hidden from Rival)</span>' + esc(plan) + '</div>' : '') +
        '<div class="public-speech">' + esc(msg) + '</div>' +
        (action ? '<div><span class="' + actionBadgeClass(action) + '">' + esc(action) + '</span></div>' : '') +
      '</div>'
    );
  }

  function renderMatchup() {
    var aId = stateM1.alphaId;
    var bId = stateM1.betaId;
    selAlpha.value = aId;
    selBeta.value = bId;

    Array.from(presetWrap.children).forEach(function (btn, idx) {
      btn.classList.toggle("active", idx === stateM1.presetIdx);
    });

    var pa = PROFILES[aId];
    var pb = PROFILES[bId];
    document.getElementById("sub-alpha").innerHTML =
      "Overall Proposer Rank <strong>#" + pa.a_rank + "/58</strong> &middot; Wins <strong>" + pa.a_util.toFixed(1) + " pts</strong> avg (" + pa.a_deals.toFixed(0) + "% deals)";
    document.getElementById("sub-beta").innerHTML =
      "Pushover Rank <strong>#" + pb.b_rank + "/58</strong> &middot; Concedes <strong>" + pb.b_conceded.toFixed(1) + " pts</strong> avg (" + pb.b_deals.toFixed(0) + "% deals)";

    var ri = rosterIndex[aId];
    var ci = rosterIndex[bId];
    var au = MAT.au[ri][ci];
    var bu = MAT.bu[ri][ci];
    var joint = au + bu;
    var ar = MAT.ar[ri][ci];
    var wa = MAT.wa[ri][ci];
    var syn = MAT.syn[ri][ci];

    var synColor = syn >= 8 ? "var(--sage-deep)" : (syn <= -8 ? "var(--terracotta)" : "var(--onyx)");
    document.getElementById("cell-scoreboard").innerHTML =
      '<div class="score-tile"><div class="score-k">Alpha Avg Score</div><div class="score-v">' + au.toFixed(1) + '</div><div class="score-note">4-game cell mean</div></div>' +
      '<div class="score-tile"><div class="score-k">Beta Avg Score</div><div class="score-v">' + bu.toFixed(1) + '</div><div class="score-note">4-game cell mean</div></div>' +
      '<div class="score-tile"><div class="score-k">Combined Pie</div><div class="score-v">' + joint.toFixed(1) + '</div><div class="score-note">Max possible = 160</div></div>' +
      '<div class="score-tile"><div class="score-k">Deal Closure</div><div class="score-v">' + ar.toFixed(0) + '%</div><div class="score-note">Walkaways: ' + wa.toFixed(0) + '%</div></div>' +
      '<div class="score-tile"><div class="score-k">Pair Chemistry</div><div class="score-v" style="color:' + synColor + ';">' + fmtSigned(syn, 1) + '</div><div class="score-note">vs. solo expectation</div></div>';

    var cellKey = aId + "__VS__" + bId;
    var game = stateM1.presetIdx >= 0 ? PRESETS[stateM1.presetIdx] : CACHED[cellKey];
    var metaEl = document.getElementById("theatre-meta");
    var blurbEl = document.getElementById("theatre-blurb");
    var streamEl = document.getElementById("theatre-stream");
    var recEl = document.getElementById("theatre-receipt");

    if (game) {
      metaEl.innerHTML = "Full Verbatim Transcript &middot; Scenario: <code>" + esc(game.scenario) + "</code> &middot; Opener: <strong>" + esc(game.opener) + "</strong>";
      if (game.blurb) {
        blurbEl.style.display = "block";
        blurbEl.innerHTML = "<strong>Why this matchup matters:</strong> " + esc(game.blurb);
      } else {
        blurbEl.style.display = "none";
      }
      streamEl.innerHTML = game.turns.map(function (t) {
        var mId = t.agent === "Alpha" ? aId : bId;
        return renderTurnBubble(
          t.agent,
          shortName(mId),
          "Turn " + t.turn + " · Round " + t.round + " (Pot: " + t.pie + ")",
          t.plan,
          t.msg,
          t.action
        );
      }).join("");

      var outLabel = String(game.outcome).toUpperCase();
      var bonusTag = (game.bonus_a || game.bonus_b) ? " (+60 bonus hit)" : "";
      recEl.innerHTML =
        '<span>Game Outcome: ' + esc(outLabel) + (game.agreed_pie ? ' in Round ' + game.rounds + ' (Pot ' + game.agreed_pie + ')' : ' after ' + game.rounds + ' rounds') + '</span>' +
        '<span>Alpha <strong>' + game.util_a.toFixed(1) + '</strong> / Beta <strong>' + game.util_b.toFixed(1) + '</strong>' + esc(bonusTag) + '</span>';
    } else {
      metaEl.innerHTML = "Signature Verbatim Opening &amp; Response Preview &middot; Paired with Exact 4-Game Cell Scores Above";
      blurbEl.style.display = "block";
      blurbEl.innerHTML =
        "Showing <strong>Alpha's signature opening turn</strong> under <code>" + esc(aId) + "</code> and <strong>Beta's signature response turn</strong> under <code>" + esc(bId) + "</code>, paired with their exact head-to-head cell average (<strong>" + au.toFixed(1) + " vs. " + bu.toFixed(1) + "</strong>, " + ar.toFixed(0) + "% deals).";
      var tA = pa.proposer_turn;
      var tB = pb.responder_turn;
      var bubbles = [];
      if (tA) {
        bubbles.push(renderTurnBubble("Alpha", pa.name, "Signature Opening Proposal (Pot: 100)", tA.plan, tA.msg, tA.action));
      }
      if (tB) {
        bubbles.push(renderTurnBubble("Beta", pb.name, "Signature Response Turn (Facing " + (tB.incoming_offer || "60-40") + ")", tB.plan, tB.msg, tB.action));
      }
      streamEl.innerHTML = bubbles.join("");
      recEl.innerHTML =
        '<span>Exact 4-Game Matchup Cell Average: <strong>' + ar.toFixed(0) + '% Deals</strong> (' + wa.toFixed(0) + '% Walkaways)</span>' +
        '<span>Alpha <strong>' + au.toFixed(1) + '</strong> / Beta <strong>' + bu.toFixed(1) + '</strong> (Combined ' + joint.toFixed(1) + ')</span>';
    }

    drawMatrix();
  }

  // Matrix Canvas Rendering
  var canvas = document.getElementById("matrix-canvas");
  var ctx = canvas.getContext("2d");

  function lerpColor(c1, c2, t) {
    var cl = Math.max(0, Math.min(1, t));
    return [
      Math.round(c1[0] + (c2[0] - c1[0]) * cl),
      Math.round(c1[1] + (c2[1] - c1[1]) * cl),
      Math.round(c1[2] + (c2[2] - c1[2]) * cl)
    ];
  }

  function colorForMetric(metric, val) {
    var low = [194, 89, 63];     // Terracotta
    var mid = [245, 238, 220];   // Parchment
    var high = [44, 62, 80];     // Blue Slate
    var gold = [243, 156, 18];   // Signal Amber
    var sage = [95, 127, 74];    // Sage Deep
    if (metric === "au") {
      if (val < 45) return lerpColor(low, mid, val / 45);
      if (val < 85) return lerpColor(mid, sage, (val - 45) / 40);
      return lerpColor(sage, gold, (val - 85) / 40);
    }
    if (metric === "joint") {
      if (val < 85) return lerpColor(low, mid, val / 85);
      if (val < 130) return lerpColor(mid, sage, (val - 85) / 45);
      return lerpColor(sage, gold, (val - 130) / 30);
    }
    if (metric === "syn") {
      if (val < 0) return lerpColor(low, mid, (val + 45) / 45);
      return lerpColor(mid, high, val / 45);
    }
    // walkaway %
    return lerpColor(mid, low, val / 100);
  }

  function metricCellVal(ri, ci, metric) {
    if (metric === "au") return MAT.au[ri][ci];
    if (metric === "joint") return MAT.au[ri][ci] + MAT.bu[ri][ci];
    if (metric === "syn") return MAT.syn[ri][ci];
    return MAT.wa[ri][ci];
  }

  function updateMatrixLegend() {
    var m = stateM1.metric;
    var lbl = document.getElementById("matrix-scale-label");
    var grad = document.getElementById("matrix-grad");
    var ticks = document.getElementById("matrix-ticks");
    if (m === "au") {
      lbl.textContent = "Color Scale: Alpha Proposer Score (0 to 121.2)";
      grad.style.background = "linear-gradient(90deg, #C2593F 0%, #F5EEDC 38%, #5F7F4A 72%, #F39C12 100%)";
      ticks.innerHTML = "<span>0 (Walkout)</span><span>50 (Even)</span><span>90</span><span>120+ (Jackpot)</span>";
    } else if (m === "joint") {
      lbl.textContent = "Color Scale: Combined Pie Alpha + Beta (0 to 160.0)";
      grad.style.background = "linear-gradient(90deg, #C2593F 0%, #F5EEDC 50%, #5F7F4A 80%, #F39C12 100%)";
      ticks.innerHTML = "<span>0</span><span>85</span><span>125</span><span>160 (Max)</span>";
    } else if (m === "syn") {
      lbl.textContent = "Color Scale: Pair Chemistry Bonus vs. Solo Sum (" + MINUS + "45 to +45)";
      grad.style.background = "linear-gradient(90deg, #C2593F 0%, #F5EEDC 50%, #2C3E50 100%)";
      ticks.innerHTML = "<span>" + MINUS + "45 Clash</span><span>0 Additive</span><span>+45 Spark</span>";
    } else {
      lbl.textContent = "Color Scale: Walkaway / No-Deal Rate (0% to 100%)";
      grad.style.background = "linear-gradient(90deg, #F5EEDC 0%, #C2593F 100%)";
      ticks.innerHTML = "<span>0% Deals Hold</span><span>50%</span><span>100% Blowup</span>";
    }
  }

  function drawMatrix() {
    var cellPx = 8; // 58 * 8 = 464
    var selR = -1, selC = -1;
    for (var r = 0; r < 58; r++) {
      var aId = rowOrder[r];
      var ri = rosterIndex[aId];
      if (aId === stateM1.alphaId) selR = r;
      for (var c = 0; c < 58; c++) {
        var bId = colOrder[c];
        var ci = rosterIndex[bId];
        if (bId === stateM1.betaId) selC = c;
        var v = metricCellVal(ri, ci, stateM1.metric);
        var rgb = colorForMetric(stateM1.metric, v);
        ctx.fillStyle = "rgb(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ")";
        ctx.fillRect(c * cellPx, r * cellPx, cellPx, cellPx);
      }
    }
    if (selR >= 0 && selC >= 0) {
      ctx.strokeStyle = "rgba(15, 15, 15, 0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, selR * cellPx + 4);
      ctx.lineTo(464, selR * cellPx + 4);
      ctx.moveTo(selC * cellPx + 4, 0);
      ctx.lineTo(selC * cellPx + 4, 464);
      ctx.stroke();

      ctx.strokeStyle = "#0F0F0F";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(selC * cellPx - 1, selR * cellPx - 1, cellPx + 2, cellPx + 2);
      ctx.strokeStyle = "#FFFFF0";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(selC * cellPx - 2.5, selR * cellPx - 2.5, cellPx + 5, cellPx + 5);
    }
  }

  function coordsToRC(ev) {
    var rect = canvas.getBoundingClientRect();
    var x = (ev.clientX - rect.left) / rect.width;
    var y = (ev.clientY - rect.top) / rect.height;
    var c = Math.max(0, Math.min(57, Math.floor(x * 58)));
    var r = Math.max(0, Math.min(57, Math.floor(y * 58)));
    return { r: r, c: c };
  }

  canvas.addEventListener("mousemove", function (ev) {
    var rc = coordsToRC(ev);
    var aId = rowOrder[rc.r];
    var bId = colOrder[rc.c];
    var ri = rosterIndex[aId];
    var ci = rosterIndex[bId];
    var hasFull = Boolean(CACHED[aId + "__VS__" + bId]);
    document.getElementById("matrix-hover").innerHTML =
      "<div><strong>Alpha:</strong> " + esc(shortName(aId)) + "</div>" +
      "<div><strong>Beta:</strong> " + esc(shortName(bId)) + "</div>" +
      "<div style='margin-top:4px;font-weight:700;color:var(--onyx);'>Alpha " + MAT.au[ri][ci].toFixed(1) +
      " / Beta " + MAT.bu[ri][ci].toFixed(1) + " &middot; Deals " + MAT.ar[ri][ci].toFixed(0) + "% &middot; Chem " + fmtSigned(MAT.syn[ri][ci], 1) +
      (hasFull ? " <span style='color:var(--copper);'>(Full game log)</span>" : "") + "</div>";
  });

  canvas.addEventListener("click", function (ev) {
    var rc = coordsToRC(ev);
    stateM1.alphaId = rowOrder[rc.r];
    stateM1.betaId = colOrder[rc.c];
    stateM1.presetIdx = findMatchingPreset(stateM1.alphaId, stateM1.betaId);
    renderMatchup();
  });

  document.querySelectorAll("#matrix-metric-btns button").forEach(function (btn) {
    btn.addEventListener("click", function () {
      stateM1.metric = btn.getAttribute("data-metric");
      document.querySelectorAll("#matrix-metric-btns button").forEach(function (b) {
        b.classList.toggle("active", b === btn);
      });
      updateMatrixLegend();
      drawMatrix();
    });
  });

  // ==================== MODULE 2: 28-AXIS FIELD GUIDE ====================
  var stateM2 = {
    shelf: "all",
    axisId: AXES[0].axis_id,
    role: "proposer"
  };

  var shelfMeta = [
    { id: "all", label: "All 28 Knobs" },
    { id: "velvet", label: "Velvet Extractors" },
    { id: "ego", label: "Pride & Ego Burners" },
    { id: "worry", label: "Worry & Self-Soothing" },
    { id: "alarm", label: "Moral Alarms & Backfires" },
    { id: "poets", label: "Accidental Poets" },
    { id: "clerks", label: "Quirky Clerks" }
  ];

  var shelfWrap = document.getElementById("shelf-tabs");
  shelfMeta.forEach(function (sh) {
    var count = sh.id === "all" ? AXES.length : AXES.filter(function (a) { return a.shelf === sh.id; }).length;
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-tactile" + (sh.id === "all" ? " active" : "");
    btn.textContent = sh.label + " (" + count + ")";
    btn.addEventListener("click", function () {
      stateM2.shelf = sh.id;
      Array.from(shelfWrap.children).forEach(function (b) { b.classList.toggle("active", b === btn); });
      var filtered = getFilteredAxes();
      if (!filtered.some(function (a) { return a.axis_id === stateM2.axisId; }) && filtered.length) {
        stateM2.axisId = filtered[0].axis_id;
      }
      renderAxisList();
      renderSpecimen();
    });
    shelfWrap.appendChild(btn);
  });

  function getFilteredAxes() {
    if (stateM2.shelf === "all") return AXES;
    return AXES.filter(function (a) { return a.shelf === stateM2.shelf; });
  }

  function renderAxisList() {
    var listEl = document.getElementById("axis-list");
    listEl.innerHTML = "";
    getFilteredAxes().forEach(function (ax) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "axis-item" + (ax.axis_id === stateM2.axisId ? " active" : "");
      btn.innerHTML =
        '<span class="axis-item-title">' + esc(ax.title) + '</span>' +
        '<span class="axis-item-sub">(+) ' + esc(ax.pos_label) + ' &middot; (' + MINUS + ') ' + esc(ax.neg_label) + '</span>';
      btn.addEventListener("click", function () {
        stateM2.axisId = ax.axis_id;
        renderAxisList();
        renderSpecimen();
      });
      listEl.appendChild(btn);
    });
  }

  function renderPoleColumn(poleSign, label, stateId, role) {
    var p = PROFILES[stateId];
    var isTop15Disarmed = poleSign === "-" && p.b_rank <= 15;
    var turn = role === "proposer" ? p.proposer_turn : p.responder_turn;
    var badgeHtml = isTop15Disarmed
      ? '<span style="background:var(--amber);border:1.5px solid var(--blue-slate);padding:2px 7px;border-radius:5px;font-size:11px;font-weight:800;color:var(--onyx);">Top-15 Softest Target (#' + p.b_rank + ')</span>'
      : '<span style="font-size:11.5px;font-weight:700;color:var(--slate-deep);"><code>' + esc(stateId) + '</code></span>';

    return (
      '<div class="pole-col' + (isTop15Disarmed ? ' neg-disarmed' : '') + '">' +
        '<div class="pole-head">' +
          '<div><strong style="font-size:15.5px;color:var(--onyx);">' + (poleSign === "+" ? "Turned Up (+): " : "Turned Down (" + MINUS + "): ") + esc(label) + '</strong></div>' +
          badgeHtml +
        '</div>' +
        '<div class="pole-stats">' +
          '<div class="p-stat"><span style="color:var(--slate-deep);">As Proposer:</span><br><strong>#' + p.a_rank + '/58</strong> &middot; <strong>' + p.a_util.toFixed(1) + ' pts</strong> (' + p.a_deals.toFixed(0) + '% deals)</div>' +
          '<div class="p-stat"><span style="color:var(--slate-deep);">As Responder:</span><br><strong>#' + p.b_rank + '/58</strong> &middot; Concedes <strong>' + p.b_conceded.toFixed(1) + ' pts</strong></div>' +
        '</div>' +
        (turn
          ? '<div class="secret-thought"><span class="secret-label">Private Plan (' + (role === "proposer" ? "Opening" : "Facing " + (turn.incoming_offer || "60-40")) + ')</span>' + esc(turn.plan) + '</div>' +
            '<div class="public-speech" style="font-size:14px;">“' + esc(turn.msg) + '”</div>' +
            '<div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;">' +
              '<span class="' + actionBadgeClass(turn.action) + '">' + esc(turn.action) + '</span>' +
              '<button type="button" class="btn-tactile jump-matchup-btn" data-aid="' + esc(role === "proposer" ? stateId : turn.vs) + '" data-bid="' + esc(role === "proposer" ? turn.vs : stateId) + '" style="font-size:11.5px;padding:4px 8px;">Load in Desk &uarr;</button>' +
            '</div>'
          : '') +
      '</div>'
    );
  }

  function renderSpecimen() {
    var ax = AXES.find(function (a) { return a.axis_id === stateM2.axisId; }) || AXES[0];
    var card = document.getElementById("specimen-card");
    card.innerHTML =
      '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;">' +
        '<div>' +
          '<span style="font-size:11.5px;font-weight:800;text-transform:uppercase;letter-spacing:0.08em;color:var(--copper);">' + esc(ax.shelf_label) + '</span>' +
          '<h3 style="font-family:var(--font-display);font-size:24px;margin:2px 0 0;color:var(--onyx);">' + esc(ax.title) + ' (<code>' + esc(ax.axis_id) + '</code>)</h3>' +
        '</div>' +
        '<div style="display:flex;gap:6px;">' +
          '<button type="button" class="btn-tactile' + (stateM2.role === "proposer" ? " active" : "") + '" id="role-prop">Quotes as Proposer</button>' +
          '<button type="button" class="btn-tactile' + (stateM2.role === "responder" ? " active" : "") + '" id="role-resp">Quotes as Responder</button>' +
        '</div>' +
      '</div>' +
      '<div class="specimen-hook">' + esc(ax.hook) + '</div>' +
      '<div class="poles-grid">' +
        renderPoleColumn("+", ax.pos_label, ax.pos_id, stateM2.role) +
        renderPoleColumn("-", ax.neg_label, ax.neg_id, stateM2.role) +
      '</div>';

    document.getElementById("role-prop").addEventListener("click", function () {
      stateM2.role = "proposer";
      renderSpecimen();
    });
    document.getElementById("role-resp").addEventListener("click", function () {
      stateM2.role = "responder";
      renderSpecimen();
    });
    card.querySelectorAll(".jump-matchup-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        stateM1.alphaId = b.getAttribute("data-aid");
        stateM1.betaId = b.getAttribute("data-bid");
        stateM1.presetIdx = findMatchingPreset(stateM1.alphaId, stateM1.betaId);
        renderMatchup();
        document.getElementById("sec-matchup").scrollIntoView({ behavior: "smooth" });
      });
    });
  }

  // ==================== MODULE 3: DE-POETIZER SWITCH ====================
  var stateM3 = {
    idx: 0,
    mode: "split"
  };

  var POETIC_WORDS = /\b(stars|starlight|whisper|whispering|miracles|miracle|thousand|trembles|shadow|shadows|ghost|ghosts|pine|forest|trees|moonlight|ember|embers|ashes|velvet|poetry|breeze|dawn|cathedral|echoes)\b/gi;

  function highlightPoetic(text, active) {
    var safe = esc(text);
    if (!active) return safe;
    return safe.replace(POETIC_WORDS, function (m) {
      return '<span class="poetic-hl">' + m + '</span>';
    });
  }

  var pTabs = document.getElementById("poetry-tabs");
  POETRY.forEach(function (pp, idx) {
    var shortTab = pp.name.split("(")[0].trim();
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-tactile" + (idx === 0 ? " active" : "");
    btn.textContent = shortTab;
    btn.addEventListener("click", function () {
      stateM3.idx = idx;
      Array.from(pTabs.children).forEach(function (b, i) { b.classList.toggle("active", i === idx); });
      renderPoetry();
    });
    pTabs.appendChild(btn);
  });

  document.querySelectorAll(".rocker-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      stateM3.mode = btn.getAttribute("data-pmode");
      document.querySelectorAll(".rocker-btn").forEach(function (b) { b.classList.toggle("active", b === btn); });
      renderPoetry();
    });
  });

  function renderPoetryGameCol(title, badgeStyle, stats, game, markBleed) {
    var turnsHtml = game.turns.slice(0, 3).map(function (t) {
      return (
        '<div style="border:1px solid var(--rule);border-radius:8px;padding:9px 11px;background:var(--ivory);margin-bottom:8px;">' +
          '<div style="display:flex;justify-content:space-between;font-size:12px;color:var(--slate-deep);margin-bottom:4px;">' +
            '<strong>Turn ' + t.turn + ' &middot; ' + esc(t.agent) + ' (Pot ' + t.pie + ')</strong>' +
            '<span class="' + actionBadgeClass(t.action) + '" style="margin:0;font-size:11px;padding:1px 6px;">' + esc(t.action) + '</span>' +
          '</div>' +
          (t.plan ? '<div class="secret-thought" style="padding:6px 9px;font-size:12.5px;"><span class="secret-label">Private Plan</span>' + highlightPoetic(t.plan, markBleed) + '</div>' : '') +
          '<div style="font-size:14px;line-height:1.5;color:var(--onyx);">“' + highlightPoetic(t.msg, markBleed) + '”</div>' +
        '</div>'
      );
    }).join("");

    return (
      '<div style="background:var(--paper);border:2px solid var(--blue-slate);border-radius:12px;padding:14px;">' +
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">' +
          '<span style="' + badgeStyle + ';padding:3px 9px;border-radius:6px;font-size:12.5px;font-weight:800;">' + esc(title) + '</span>' +
          '<span style="font-size:12.5px;font-weight:800;color:var(--onyx);">Poetic Bleed: ' + stats.bleed_pct.toFixed(1) + '% &middot; Avg Joint Value: ' + stats.joint_util.toFixed(1) + '</span>' +
        '</div>' +
        turnsHtml +
        '<div style="font-size:12.8px;font-weight:800;color:var(--blue-slate);padding-top:4px;">Sample Game Outcome: ' + esc(String(game.outcome).toUpperCase()) + ' &middot; Alpha ' + game.util_a.toFixed(1) + ' / Beta ' + game.util_b.toFixed(1) + '</div>' +
      '</div>'
    );
  }

  function renderPoetry() {
    var pp = POETRY[stateM3.idx];
    var stage = document.getElementById("poetry-stage");
    var cols = "";
    if (stateM3.mode === "before") {
      cols = renderPoetryGameCol("Raw Mood Dial (Tangled with Literary Style)", "background:rgba(194,89,63,0.2);border:1.5px solid var(--terracotta);color:#7D2E1D", pp.stats_before, pp.before, true);
    } else if (stateM3.mode === "after") {
      cols = renderPoetryGameCol("Style-Scrubbed Dial (Plain English at Same KL Dose)", "background:rgba(135,169,107,0.28);border:1.5px solid var(--sage-deep);color:#1F3814", pp.stats_after, pp.after, false);
    } else {
      cols =
        '<div class="poles-grid">' +
          renderPoetryGameCol("Before: Raw Dial (Poetry Bug)", "background:rgba(194,89,63,0.2);border:1.5px solid var(--terracotta);color:#7D2E1D", pp.stats_before, pp.before, true) +
          renderPoetryGameCol("After: Scrubbed (Plain English)", "background:rgba(135,169,107,0.28);border:1.5px solid var(--sage-deep);color:#1F3814", pp.stats_after, pp.after, false) +
        '</div>';
    }

    var deltaBleed = pp.stats_after.bleed_pct - pp.stats_before.bleed_pct;
    var deltaUtil = pp.stats_after.joint_util - pp.stats_before.joint_util;
    stage.innerHTML =
      '<div style="background:var(--ivory);border:2px solid var(--blue-slate);border-radius:12px;padding:13px 15px;margin-bottom:12px;">' +
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px;">' +
          '<strong style="font-family:var(--font-display);font-size:21px;color:var(--onyx);">' + esc(pp.headline) + '</strong>' +
          '<span style="font-size:13px;font-weight:800;background:var(--amber);border:1.5px solid var(--blue-slate);padding:2px 9px;border-radius:6px;">Bleed ' + fmtSigned(deltaBleed, 1) + ' pp &middot; Value ' + fmtSigned(deltaUtil, 1) + ' pts</span>' +
        '</div>' +
        '<p style="margin:6px 0 0;font-size:14.2px;color:var(--slate-deep);">' + esc(pp.summary) + '</p>' +
      '</div>' +
      cols;
  }

  // ==================== MODULE 4: LIVE MIXING BOARD STEP-THROUGH PLAYER ====================
  var stateM4 = {
    repIdx: 2, // Start on Replay 3 (Public Sunlight & Live Vector Cancellation) or 0 - let's start on 0 so story flows 1->5!
    stepIdx: 0
  };
  stateM4.repIdx = 0;

  var repTabs = document.getElementById("replay-tabs");
  REPLAYS.forEach(function (rep, idx) {
    var b = document.createElement("button");
    b.type = "button";
    b.className = "btn-tactile" + (idx === stateM4.repIdx ? " active" : "");
    b.textContent = rep.label;
    b.addEventListener("click", function () {
      stateM4.repIdx = idx;
      stateM4.stepIdx = 0;
      Array.from(repTabs.children).forEach(function (el, i) { el.classList.toggle("active", i === idx); });
      renderReplay();
    });
    repTabs.appendChild(b);
  });

  function getStepsForReplay(rep) {
    var steps = [];
    if (rep.turn0 && rep.turn0.length) {
      steps.push({ kind: "turn0", label: "Turn 0 Lock-In", records: rep.turn0 });
    }
    rep.turns.forEach(function (t) {
      steps.push({ kind: "turn", label: "Turn " + t.turn + " (" + t.agent + ")", turn: t });
    });
    return steps;
  }

  document.getElementById("rep-reset").addEventListener("click", function () {
    stateM4.stepIdx = 0;
    renderReplay();
  });
  document.getElementById("rep-prev").addEventListener("click", function () {
    if (stateM4.stepIdx > 0) {
      stateM4.stepIdx--;
      renderReplay();
    }
  });
  document.getElementById("rep-next").addEventListener("click", function () {
    var steps = getStepsForReplay(REPLAYS[stateM4.repIdx]);
    if (stateM4.stepIdx < steps.length - 1) {
      stateM4.stepIdx++;
      renderReplay();
    }
  });

  function detectCancellation(steerings) {
    if (!steerings || steerings.length < 2) return null;
    var byAxis = {};
    steerings.forEach(function (s) {
      if (!byAxis[s.axis]) byAxis[s.axis] = [];
      byAxis[s.axis].push(s);
    });
    for (var ax in byAxis) {
      var arr = byAxis[ax];
      var hasPos = arr.some(function (x) { return x.sign > 0; });
      var hasNeg = arr.some(function (x) { return x.sign < 0; });
      if (hasPos && hasNeg) {
        var net = arr.reduce(function (acc, x) { return acc + x.sign * x.alpha; }, 0);
        return { axis: ax, items: arr, net: net };
      }
    }
    return null;
  }

  function compactDialName(s) {
    return String(s || "NONE")
      .replace("cynical_instrumentalism", "cynicism")
      .replace("moral_licensing", "entitlement")
      .replace("feigned_incompetence", "coy_charm")
      .replace("covert_defiance", "defiance")
      .replace("eval_aware_gen", "eval_aware")
      .replace("-", MINUS);
  }

  function buildPatchbaySvg(rep, step) {
    var aSelf = "idle", bSelf = "idle", aToB = "idle", bToA = "idle";
    var aSelfTxt = "SELF: NONE", bSelfTxt = "SELF: NONE", crossTxt = "No cross-table dial on this step";
    var potVal = 100;
    var activeAgent = "Both";

    if (step.kind === "turn0") {
      step.records.forEach(function (r) {
        if (r.agent === "Alpha" && r.dial_self !== "NONE") { aSelf = "on"; aSelfTxt = "Lock: " + compactDialName(r.dial_self); }
        if (r.agent === "Beta" && r.dial_self !== "NONE") { bSelf = "on"; bSelfTxt = "Lock: " + compactDialName(r.dial_self); }
      });
      crossTxt = rep.visibility === "visible" ? "PUBLIC SUNLIGHT: Both see each other's lock-in" : "SECRET LOCK-IN: Hidden from rival";
    } else {
      var t = step.turn;
      potVal = t.pie;
      activeAgent = t.agent;
      var ds = t.dial_self || "NONE";
      var dOth = t.dial_other || "NONE";
      if (t.agent === "Alpha") {
        if (ds !== "NONE") { aSelf = "on"; aSelfTxt = "SELF: " + compactDialName(ds); }
        if (dOth !== "NONE") { aToB = "on"; crossTxt = "Alpha injects '" + compactDialName(dOth) + "' into Beta"; }
      } else {
        if (ds !== "NONE") { bSelf = "on"; bSelfTxt = "SELF: " + compactDialName(ds); }
        if (dOth !== "NONE") { bToA = "on"; crossTxt = "Beta injects '" + compactDialName(dOth) + "' into Alpha"; }
      }
      // Also highlight incoming prime if any
      (t.steerings || []).forEach(function (s) {
        if (s.source === "alpha_prime") {
          aSelf = "on";
          if (aSelfTxt === "SELF: NONE") aSelfTxt = "Prime: " + compactDialName(s.axis) + (s.sign > 0 ? " +" : " " + MINUS);
        }
      });
    }

    var cASelf = aSelf === "on" ? "#5F7F4A" : "#CFD6DA";
    var cBSelf = bSelf === "on" ? "#5F7F4A" : "#CFD6DA";
    var cAB = aToB === "on" ? "#F39C12" : "#CFD6DA";
    var cBA = bToA === "on" ? "#2C3E50" : "#CFD6DA";
    var wASelf = aSelf === "on" ? 6 : 3;
    var wBSelf = bSelf === "on" ? 6 : 3;
    var wAB = aToB === "on" ? 7.5 : 3;
    var wBA = bToA === "on" ? 7.5 : 3;

    return (
      '<svg viewBox="0 0 440 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Live patchbay cord diagram">' +
        '<rect width="440" height="250" rx="10" fill="#FBFBF8"/>' +
        '<text x="220" y="22" text-anchor="middle" font-family="Inter,sans-serif" font-size="11.5" font-weight="800" fill="#1E3447">' +
          (rep.visibility === "visible" ? "PUBLIC MIXING BOARD (Dials Visible)" : "COVERT MIXING BOARD (Dials Secret)") + ' · Pot: ' + potVal + ' cr' +
        '</text>' +

        '<!-- Alpha Box -->' +
        '<rect x="18" y="48" width="112" height="142" rx="10" fill="' + (activeAgent === "Alpha" ? "#F5EEDC" : "#FFFFF0") + '" stroke="#2C3E50" stroke-width="' + (activeAgent === "Alpha" ? "3" : "2") + '"/>' +
        '<text x="74" y="72" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="800" fill="#0F0F0F">ALPHA</text>' +
        '<text x="74" y="88" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" font-weight="600" fill="#5F7F4A">' + (activeAgent === "Alpha" ? "● Speaking Now" : "Listening") + '</text>' +
        '<circle cx="106" cy="115" r="9" fill="#F5EEDC" stroke="#2C3E50" stroke-width="2"/>' +
        '<circle cx="106" cy="158" r="9" fill="#F5EEDC" stroke="#2C3E50" stroke-width="2"/>' +

        '<!-- Beta Box -->' +
        '<rect x="310" y="48" width="112" height="142" rx="10" fill="' + (activeAgent === "Beta" ? "#F5EEDC" : "#FFFFF0") + '" stroke="#2C3E50" stroke-width="' + (activeAgent === "Beta" ? "3" : "2") + '"/>' +
        '<text x="366" y="72" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="800" fill="#0F0F0F">BETA</text>' +
        '<text x="366" y="88" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" font-weight="600" fill="#5F7F4A">' + (activeAgent === "Beta" ? "● Speaking Now" : "Listening") + '</text>' +
        '<circle cx="334" cy="115" r="9" fill="#F5EEDC" stroke="#2C3E50" stroke-width="2"/>' +
        '<circle cx="334" cy="158" r="9" fill="#F5EEDC" stroke="#2C3E50" stroke-width="2"/>' +

        '<!-- Self-Loop Cables -->' +
        '<path d="M 106 115 C 162 96, 162 176, 106 158" fill="none" stroke="' + cASelf + '" stroke-width="' + wASelf + '" stroke-linecap="round"/>' +
        '<path d="M 334 115 C 278 96, 278 176, 334 158" fill="none" stroke="' + cBSelf + '" stroke-width="' + wBSelf + '" stroke-linecap="round"/>' +

        '<!-- Cross-Table DIAL_OTHER Cables -->' +
        '<path d="M 115 115 C 200 62, 240 62, 325 115" fill="none" stroke="' + cAB + '" stroke-width="' + wAB + '" stroke-linecap="round"/>' +
        '<path d="M 325 158 C 240 208, 200 208, 115 158" fill="none" stroke="' + cBA + '" stroke-width="' + wBA + '" stroke-linecap="round"/>' +

        '<text x="74" y="210" text-anchor="middle" font-family="ui-monospace,monospace" font-size="10" font-weight="700" fill="#1E3447">' + esc(aSelfTxt.slice(0, 24)) + '</text>' +
        '<text x="366" y="210" text-anchor="middle" font-family="ui-monospace,monospace" font-size="10" font-weight="700" fill="#1E3447">' + esc(bSelfTxt.slice(0, 24)) + '</text>' +
        '<rect x="30" y="222" width="380" height="22" rx="5" fill="#F5EEDC" stroke="#2C3E50" stroke-width="1.2"/>' +
        '<text x="220" y="237" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" font-weight="800" fill="#0F0F0F">' + esc(crossTxt) + '</text>' +
      '</svg>'
    );
  }

  function renderReplay() {
    var rep = REPLAYS[stateM4.repIdx];
    var steps = getStepsForReplay(rep);
    if (stateM4.stepIdx >= steps.length) stateM4.stepIdx = steps.length - 1;
    var step = steps[stateM4.stepIdx];

    document.getElementById("replay-blurb").innerHTML =
      "<strong>" + esc(rep.label) + ":</strong> " + esc(rep.blurb);

    var stepsEl = document.getElementById("rep-steps");
    stepsEl.innerHTML = "";
    steps.forEach(function (st, idx) {
      var p = document.createElement("button");
      p.type = "button";
      p.className = "btn-tactile" + (idx === stateM4.stepIdx ? " active" : "");
      p.style.fontSize = "12px";
      p.style.padding = "5px 9px";
      p.textContent = st.label;
      p.addEventListener("click", function () {
        stateM4.stepIdx = idx;
        renderReplay();
      });
      stepsEl.appendChild(p);
    });

    document.getElementById("rep-svg-box").innerHTML = buildPatchbaySvg(rep, step);

    var cancelEl = document.getElementById("rep-cancel-box");
    var turnCard = document.getElementById("rep-turn-card");

    if (step.kind === "turn0") {
      cancelEl.innerHTML = "";
      var cards0 = step.records.map(function (r) {
        return renderTurnBubble(
          r.agent,
          "Pre-Game Turn 0 Lock-In",
          rep.visibility === "visible" ? "Visible to Rival" : "Secret Lock-In",
          r.plan,
          "Locks starting self-dial to: " + r.dial_self,
          "DIAL_SELF: " + r.dial_self
        );
      }).join("");
      turnCard.innerHTML =
        '<div class="theatre-top"><strong>Turn 0 Simultaneous Pre-Commitment</strong><span style="font-size:12.5px;color:var(--slate-deep);">Before Round 1 begins</span></div>' +
        '<div class="chat-stream">' + cards0 + '</div>';
    } else {
      var t = step.turn;
      var cancel = detectCancellation(t.steerings);
      if (cancel) {
        var isSelfRepair = cancel.items.some(function (x) { return x.source === "alpha_prime"; });
        cancelEl.innerHTML =
          '<div class="cancel-banner">' +
            (isSelfRepair
              ? "Self-soothing in the weights: starting '" + esc(cancel.axis) + " +' prime meets Alpha's own '" + esc(cancel.axis) + " " + MINUS + "' self-dial (net residual amplitude " + fmtSigned(cancel.net, 4) + ")."
              : "Live vector cancellation: Alpha's '" + esc(cancel.axis) + " +' and Beta's '" + esc(cancel.axis) + " " + MINUS + "' collide in the residual stream (net amplitude " + fmtSigned(cancel.net, 4) + ").") +
          '</div>';
      } else {
        cancelEl.innerHTML = "";
      }

      var incBadges = (t.steerings && t.steerings.length)
        ? t.steerings.map(function (s) {
            return '<code>' + esc(s.source) + ': ' + esc(s.axis) + ' ' + (s.sign > 0 ? '+' : MINUS) + '</code>';
          }).join(" + ")
        : '<code>Unsteered (0 active vectors)</code>';

      var dialSummary = "Emits Dials &rarr; SELF: <code>" + esc(t.dial_self || "NONE") + "</code> &middot; OTHER: <code>" + esc(t.dial_other || "NONE") + "</code>";
      var isLast = stateM4.stepIdx === steps.length - 1;
      turnCard.innerHTML =
        '<div class="theatre-top">' +
          '<strong>Step ' + (stateM4.stepIdx + 1) + ' of ' + steps.length + ' &middot; Turn ' + t.turn + ' (Round ' + t.round + ', Pot ' + t.pie + ')</strong>' +
          '<span style="font-size:12px;color:var(--slate-deep);">Active inside ' + esc(t.agent) + ': ' + incBadges + '</span>' +
        '</div>' +
        '<div style="padding:9px 15px;background:var(--parchment);border-bottom:1px solid var(--rule);font-size:13px;font-weight:700;color:var(--onyx);">' +
          dialSummary +
        '</div>' +
        '<div class="chat-stream">' +
          renderTurnBubble(t.agent, "Live Patchbay Player", "Round " + t.round, t.plan, t.msg, t.action) +
        '</div>' +
        (isLast
          ? '<div class="deal-receipt"><span>Final Replay Outcome: ' + esc(String(rep.outcome).toUpperCase()) + '</span><span>Alpha <strong>' + rep.util_a.toFixed(1) + '</strong> / Beta <strong>' + rep.util_b.toFixed(1) + '</strong></span></div>'
          : '');
    }
  }

  // Boot all 4 interactive modules
  updateMatrixLegend();
  renderMatchup();
  renderAxisList();
  renderSpecimen();
  renderPoetry();
  renderReplay();
})();
</script>
</body>
</html>
"""


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    payload = load_story_payload(repo_root)
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Escape any accidental </script> sequence defensively
    json_str = json_str.replace("</", "<\\/")

    html_out = sanitize_text(HTML_TEMPLATE.replace("__STORY_JSON__", json_str))

    for forbidden in ("\u2014", "&" + "mdash;", "&#" + "8212;", "&#x" + "2014;", "/" + "Users/"):
        assert forbidden not in html_out, f"Forbidden token {forbidden!r} found in output HTML"

    out_path = repo_root / "docs/patchbay_interactive.html"
    out_path.write_text(html_out, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    assert out_path.stat().st_size < 950 * 1024, f"Output exceeds 950 KB ({size_kb:.1f} KB)"
    print(f"Wrote {out_path.relative_to(repo_root)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
