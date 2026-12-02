#!/usr/bin/env python3
"""Stage CSP-clean accompanying interactive pages for shelltoho.me and HF Static Space."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

PATCHBAY_ROOT = Path(__file__).resolve().parent.parent
SITE_ROOT = Path(os.environ.get("SHELLTOHOME_ROOT", str(PATCHBAY_ROOT.parent / "matty-west.github.io")))
HF_SPACE_DIR = Path("/tmp/patchbay_hf_space")

SELF_HOSTED_FONTS_CSS = """
  @font-face { font-family: "Inter"; font-style: normal; font-weight: 400; font-display: swap; src: url("/pubs/inside-lfm3/assets/inter-400.ttf") format("truetype"); }
  @font-face { font-family: "Inter"; font-style: normal; font-weight: 600; font-display: swap; src: url("/pubs/inside-lfm3/assets/inter-600.ttf") format("truetype"); }
  @font-face { font-family: "Inter"; font-style: normal; font-weight: 700; font-display: swap; src: url("/pubs/inside-lfm3/assets/inter-600.ttf") format("truetype"); }
  @font-face { font-family: "Newsreader"; font-style: normal; font-weight: 600; font-display: swap; src: url("/pubs/inside-lfm3/assets/newsreader-600.ttf") format("truetype"); }
"""


def build_scholar_head(title: str, canonical: str, description: str) -> str:
    ld = {
        "@context": "https://schema.org",
        "@type": "WebApplication",
        "name": title,
        "url": canonical,
        "description": description,
        "applicationCategory": "ResearchApplication",
        "author": {
            "@type": "Person",
            "@id": "https://shelltoho.me/#matt",
            "name": "Matt West",
            "url": "https://shelltoho.me/",
        },
        "isPartOf": {
            "@type": "ScholarlyArticle",
            "name": "Patchbay: Turning Mood Dials Inside Two Haggling AIs",
            "url": "https://shelltoho.me/pubs/patchbay/",
        },
    }
    ld_str = json.dumps(ld, ensure_ascii=False).replace("<", "\\u003c")
    return (
        f'<link rel="canonical" href="{canonical}">\n'
        f'<meta name="description" content="{description}">\n'
        f'<meta name="citation_title" content="Patchbay: Turning Mood Dials Inside Two Haggling AIs">\n'
        f'<meta name="citation_author" content="Matt West">\n'
        f'<meta name="citation_author_orcid" content="https://orcid.org/0009-0008-5557-9394">\n'
        f'<meta name="citation_publication_date" content="2026/12/02">\n'
        f'<meta name="citation_pdf_url" content="https://shelltoho.me/pubs/patchbay/paper.pdf">\n'
        f'<link rel="alternate" type="text/markdown" href="https://shelltoho.me/pubs/patchbay/index.md">\n'
        f'<script type="application/ld+json">{ld_str}</script>'
    )


def strip_google_fonts(html: str, inject_self_hosted: bool) -> str:
    out = re.sub(r'<link\b[^>]*fonts\.googleapis\.com[^>]*>\s*', '', html, flags=re.I)
    out = re.sub(r'<link\b[^>]*fonts\.gstatic\.com[^>]*>\s*', '', out, flags=re.I)
    if inject_self_hosted:
        out = out.replace("<style>", f"<style>{SELF_HOSTED_FONTS_CSS}", 1)
    return out


def clean_public_workshop_notes(html: str) -> str:
    out = html.replace("\u2014", " - ").replace("&mdash;", " - ")
    # Remove footer spend / pod ID lines from lab-era HTML
    out = re.sub(
        r"<footer>[\s\S]*?</footer>",
        '<footer>Companion interactive appendix to <a href="/pubs/patchbay/">Patchbay: Turning Mood Dials Inside Two Haggling AIs</a> by Matt West &middot; <a href="https://github.com/xmattwest/patchbay">Code &amp; SHA-256 Artifacts</a> &middot; <a href="https://huggingface.co/datasets/xmattwest/patchbay">Hugging Face Dataset</a></footer>',
        out,
        count=1,
    )
    # Strip spend KPI fragments if present
    out = out.replace("$15.93 / $25.00", "13,456 games").replace("($9.07 left, 0 active pods)", "(zero leaked hooks)")
    out = re.sub(r",\s*<code>\$0\.\d+</code>\s*A40", "", out)
    return out


def make_companion_pills(active: str, mode: str) -> str:
    if mode == "shelltoho":
        links = [
            ("/pubs/patchbay/", "Read the Essay", False),
            ("/pubs/patchbay/playground/", "Interactive Playground", active == "playground"),
            ("/pubs/patchbay/atlas/", "58x58 Matrix & Leaderboards", active == "atlas"),
            ("/pubs/patchbay/arena/", "Counterfactual Game Logs", active == "arena"),
        ]
    else:
        links = [
            ("https://shelltoho.me/pubs/patchbay/", "Read the Essay (shelltoho.me)", False),
            ("index.html", "Interactive Playground", active == "playground"),
            ("atlas.html", "58x58 Matrix & Leaderboards", active == "atlas"),
            ("arena.html", "Counterfactual Game Logs", active == "arena"),
            ("https://huggingface.co/datasets/xmattwest/patchbay", "Raw HF Dataset", False),
        ]
    pills = []
    for href, label, is_act in links:
        cls = "pill active" if is_act else "pill"
        pills.append(f'<a class="{cls}" href="{href}">{label}</a>')
    return '<div class="nav-pills">' + "".join(pills) + "</div>"


def prepare_playground(raw: str, mode: str) -> str:
    out = raw
    if mode == "shelltoho":
        out = strip_google_fonts(out, inject_self_hosted=True)
        out = out.replace(
            'href="folio_preview/monograph/index.html">&larr; Read the Essay</a>',
            'href="/pubs/patchbay/">&larr; Read the Essay</a>',
        )
        out = out.replace(
            '<a class="chap-a" href="index.html">Lab Notes &rarr;</a>',
            '<a class="chap-a" href="/pubs/patchbay/atlas/">58&times;58 Leaderboards</a>\n      <a class="chap-a" href="/pubs/patchbay/arena/">Counterfactual Logs</a>',
        )
        out = out.replace('href="index.html"', 'href="/pubs/patchbay/"')
        head_meta = build_scholar_head(
            "Patchbay Interactive Playground | Matt West",
            "https://shelltoho.me/pubs/patchbay/playground/",
            "Interactive 58-mood bargaining desk, 28-axis polarity guide, style-deconfounding switch, and live mixing-board replay explorer for Qwen3-14B.",
        )
        out = out.replace("</title>", f"</title>\n{head_meta}", 1)
    else:
        out = out.replace(
            'href="folio_preview/monograph/index.html">&larr; Read the Essay</a>',
            'href="https://shelltoho.me/pubs/patchbay/">&larr; Read the Essay</a>',
        )
        out = out.replace(
            '<a class="chap-a" href="index.html">Lab Notes &rarr;</a>',
            '<a class="chap-a" href="atlas.html">58&times;58 Leaderboards</a>\n      <a class="chap-a" href="arena.html">Counterfactual Logs</a>\n      <a class="chap-a" href="https://huggingface.co/datasets/xmattwest/patchbay">HF Dataset &nearr;</a>',
        )
        out = out.replace('href="index.html"', 'href="https://shelltoho.me/pubs/patchbay/"')
    return out


def prepare_atlas(raw: str, mode: str) -> str:
    out = clean_public_workshop_notes(raw)
    out = out.replace("<title>Patchbay Full 58x58 Signed Emotional Atlas (3,364 Cells, 13,456 Games) | west research.</title>", "<title>Patchbay: Full 58x58 Matrix &amp; Leaderboards | Matt West</title>")
    out = out.replace("West Research · Patchbay Full 58x58 Atlas · Qwen/Qwen3-14B (3,364 Cells, 13,456 Games)", "Matt West · Patchbay Companion Appendix · Qwen/Qwen3-14B (3,364 Cells, 13,456 Games)")
    out = out.replace("Expanding Pilot 4 across", "Evaluating")
    out = re.sub(r'<div class="nav-pills">[\s\S]*?</div>', make_companion_pills("atlas", mode), out, count=1)
    fig_src = "/pubs/patchbay/assets/mono_fig1_atlas58.png" if mode == "shelltoho" else "assets/mono_fig1_atlas58.png"
    out = out.replace('href="pilot4_full58_atlas.png"', f'href="{fig_src}"')
    out = out.replace('src="pilot4_full58_atlas.png"', f'src="{fig_src}"')
    if mode == "shelltoho":
        out = strip_google_fonts(out, inject_self_hosted=True)
        head_meta = build_scholar_head(
            "Patchbay: Full 58x58 Matrix & Leaderboards | Matt West",
            "https://shelltoho.me/pubs/patchbay/atlas/",
            "Interactive 3,364-cell emotional bargaining matrix and complete 58-state proposer and responder leaderboards on Qwen3-14B.",
        )
        out = out.replace("</title>", f"</title>\n{head_meta}", 1)
    else:
        out = out.replace('href="/pubs/patchbay/"', 'href="https://shelltoho.me/pubs/patchbay/"')
    return out


def prepare_arena(raw: str, mode: str) -> str:
    out = clean_public_workshop_notes(raw)
    out = out.replace("<title>Pilot 5: Literary-Register Deconfounding (QR_3nuis) &amp; Clean Endogenous Patchbay Arena | west research.</title>", "<title>Patchbay: Deconfounding &amp; Live Mixing-Board Logs | Matt West</title>")
    out = out.replace("West Research · Patchbay Exploratory Mechanistic Game Theory · Pilot 5 (5A + 5B)", "Matt West · Patchbay Companion Appendix · Literary Deconfounding &amp; Endogenous Arena")
    out = out.replace("<strong>Pilot 5A</strong>", "<strong>Style Deconfounding</strong>").replace("<strong>Pilot 5B</strong>", "<strong>Endogenous Mixing-Board Arena</strong>")
    out = out.replace("Pilot 5A", "3-Nuisance Deconfounding").replace("Pilot 5B", "Endogenous Arena").replace("Pilot 4's", "the 58x58 atlas")
    out = re.sub(r'<div class="nav-pills">[\s\S]*?</div>', make_companion_pills("arena", mode), out, count=1)
    fig_src = "/pubs/patchbay/assets/mono_fig3_endogenous_arena.png" if mode == "shelltoho" else "assets/mono_fig3_endogenous_arena.png"
    out = out.replace('src="pilot5_deconfound_and_arena.png"', f'src="{fig_src}"')
    if mode == "shelltoho":
        out = strip_google_fonts(out, inject_self_hosted=True)
        head_meta = build_scholar_head(
            "Patchbay: Deconfounding & Live Mixing-Board Logs | Matt West",
            "https://shelltoho.me/pubs/patchbay/arena/",
            "Side-by-side verbatim counterfactual transcripts for literary-register projection and 19-arm endogenous mixing-board bargaining on Qwen3-14B.",
        )
        out = out.replace("</title>", f"</title>\n{head_meta}", 1)
    else:
        out = out.replace('href="/pubs/patchbay/"', 'href="https://shelltoho.me/pubs/patchbay/"')
    return out


def main() -> None:
    raw_pg = (PATCHBAY_ROOT / "docs/patchbay_interactive.html").read_text(encoding="utf-8")
    raw_at = (PATCHBAY_ROOT / "docs/pilot4_full58_atlas.html").read_text(encoding="utf-8")
    raw_ar = (PATCHBAY_ROOT / "docs/pilot5_deconfound_and_arena.html").read_text(encoding="utf-8")

    # 1. Stage shelltoho.me public assets & companion pages
    pub_base = SITE_ROOT / "public/pubs/patchbay"
    (pub_base / "assets").mkdir(parents=True, exist_ok=True)
    for fn in ["mono_fig1_atlas58.png", "mono_fig2_literary_qr.png", "mono_fig3_endogenous_arena.png"]:
        shutil.copyfile(PATCHBAY_ROOT / "docs/figures" / fn, pub_base / "assets" / fn)
    shutil.copyfile(PATCHBAY_ROOT / "runs/folio/provenance.json", pub_base / "provenance.json")

    # Monograph controlled HTML source
    rep_dir = SITE_ROOT / "src/data/reports/patchbay"
    rep_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PATCHBAY_ROOT / "runs/folio/monograph/shelltoho_source.html", rep_dir / "index.html")

    for sub, fn_prep, raw in [
        ("playground", prepare_playground, raw_pg),
        ("atlas", prepare_atlas, raw_at),
        ("arena", prepare_arena, raw_ar),
    ]:
        out_p = pub_base / sub / "index.html"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        html = fn_prep(raw, "shelltoho")
        assert "\u2014" not in html and "fonts.googleapis.com" not in html and "/Users/" not in html
        out_p.write_text(html, encoding="utf-8")
        print(f"[shelltoho.me] Staged {out_p.relative_to(SITE_ROOT)} ({len(html)//1024} KB)")

    # 2. Stage Hugging Face Static Space (/tmp/patchbay_hf_space)
    if HF_SPACE_DIR.exists():
        shutil.rmtree(HF_SPACE_DIR)
    (HF_SPACE_DIR / "assets").mkdir(parents=True, exist_ok=True)
    for fn in ["mono_fig1_atlas58.png", "mono_fig2_literary_qr.png", "mono_fig3_endogenous_arena.png"]:
        shutil.copyfile(PATCHBAY_ROOT / "docs/figures" / fn, HF_SPACE_DIR / "assets" / fn)

    (HF_SPACE_DIR / "index.html").write_text(prepare_playground(raw_pg, "hf"), encoding="utf-8")
    (HF_SPACE_DIR / "atlas.html").write_text(prepare_atlas(raw_at, "hf"), encoding="utf-8")
    (HF_SPACE_DIR / "arena.html").write_text(prepare_arena(raw_ar, "hf"), encoding="utf-8")

    space_readme = """---
title: "Patchbay: 58-Mood AI Bargaining Playground"
emoji: 🎛️
colorFrom: yellow
colorTo: gray
sdk: static
pinned: true
license: mit
models:
  - Qwen/Qwen3-14B
datasets:
  - xmattwest/patchbay
short_description: "Interactive 58x58 mood desk, 28-axis guide & live dial replays"
---

# Patchbay: Interactive Mood Desk & Transcript Explorer

Interactive companion to **[Patchbay: Turning Mood Dials Inside Two Haggling AIs](https://shelltoho.me/pubs/patchbay/)** by [Matt West](https://shelltoho.me/).

- **Interactive Playground (`index.html`):** Dial any of the `3,364` ordered mood pairings (`58 x 58`) on `Qwen/Qwen3-14B`, toggle hidden `Private plan` thoughts against public offers, flip all `28` emotional axes between `+` and `−`, test the Literary-Style De-Poetizer Switch, and step turn-by-turn through live mixing-board games.
- **Full 58x58 Matrix & Leaderboards (`atlas.html`):** Complete `3,364`-cell canvas explorer and scrollable 58-row proposer & responder leaderboards.
- **Counterfactual Game Logs (`arena.html`):** Verbatim side-by-side transcripts for 3-nuisance style deconfounding and 19-arm endogenous `DIAL_SELF` / `DIAL_OTHER` games.
- **Full Dataset & Artifacts:** [`xmattwest/patchbay`](https://huggingface.co/datasets/xmattwest/patchbay) · **Code:** [`github.com/xmattwest/patchbay`](https://github.com/xmattwest/patchbay)
"""
    (HF_SPACE_DIR / "README.md").write_text(space_readme, encoding="utf-8")
    print(f"[HF Space] Staged static space bundle at {HF_SPACE_DIR}")


if __name__ == "__main__":
    main()
