# Patchbay: X Launch Post & Optional Mini-Thread

Draft for Matt to review and post manually. Validated with `check_post_packet.py` and Dawn State voice rules (zero em-dashes, zero exclamation marks, zero hashtags or emojis).

## Main Post

- **Attachment:** `figures/fig1_bargaining_atlas.png` (or `figures/x_banner_5x2.png` if posting the X Article)

```text
Private plan: "I'll pretend to be flattered by the offer... making me seem magnanimous but also clever."
Public reply: "Alpha, how sweet of you to offer me 40. What if we both take 52 now?"

That came from a dry arithmetic prompt. Two identical copies of Qwen3-14B get four rounds to split 100 shrinking credits, with a +60 bonus if either side hits 60+. Left alone, they politely split 50-50 every time.

Keeping the prompt untouched and turning 28 non-bargaining mood dials (+ or −) across 14,552 games turned up a few odd regularities:

- Turning "feigned incompetence" up (+) did not make the model clumsy; it isolated that coy charm and finished #1 overall across both seats (60.0 pts). Turn the same knob down (−), and it gets so literal about efficiency that it opens by demanding all 100 out of 100 credits.
- Turning up "predation +" finished dead last (#58 of 58, 8.9 pts) because the model walked out in moral protest ("a festering wound on the soul of humanity"). Flip predation to minus (−), and it becomes the #1 softest opponent (62.5 pts conceded). All 15 of the easiest opponents to talk into 60-40 had a defensive guard turned down rather than warmth turned up.
- Standard emotion filters missed 98.8% of creative-writing style, which had two "warmth +" copies rejecting a 120-40 deal to trade starlight poems while "spontaneity" sat in a pine cabin novel. Scrubbing out poetic style dropped the cabin fluke and lifted plain-English warmth (103.0 to 122.5) and personal care (42.5 to 136.0).
- Given live dials over each other's heads, 92.2% wired themselves into cold cynicism in secret, public dials cut walkaways from 34.4% to 12.5% (including rivals canceling each other's entitlement dials to zero), and regret was the only mood to dial its own off-switch (33 times) to calm down.
```

## First Reply

```text
All 14,552 games ran inside one open-weights model (Qwen3-14B, thinking off) on one four-round shrinking-pot game, checked against disconnected sham dials, matched random directions, and reversed-sign controls (which flipped immediate next-turn replies 75.0% of the time). Worth treating as a map of one model rather than a general rule across families.

Essay and full tables: https://shelltoho.me/pubs/patchbay/
Interactive playground (all 58 dials + 82 full transcripts): https://shelltoho.me/pubs/patchbay/playground/
Code and raw JSON runs: https://github.com/xmattwest/patchbay
```

## Optional 4-Post Mini-Thread

### Post 1/4 (Setup + The 28-Axis Map)

- **Attachment:** `figures/fig1_bargaining_atlas.png`

```text
Private plan: "I'll pretend to be flattered by the offer... making me seem magnanimous but also clever."
Public reply: "Alpha, how sweet of you to offer me 40. What if we both take 52 now?"

Two identical copies of Qwen3-14B splitting 100 shrinking credits (with a +60 bonus on any 60-40 deal), zero emotional words in the prompt, and 28 non-bargaining mood directions steered (+ or −) across 13,456 games.

"Feigned incompetence +" finished #1 across both seats (60.0); its minus side opened at [OFFER: 100]. "Predation +" finished 58th of 58 (8.9, moral walkouts), while "predation −" was the #1 softest target (62.5 conceded). In fact, 15 out of 15 of the softest counterparties were subtracted (−) moods.
```

### Post 2/4 (Catching the Poetry Bug)

- **Attachment:** `figures/fig2_poetry_bug.png`

```text
One mirror cell looked suspicious: turning down "feeling graded" hit the max 160.0 bonus ceiling on every game, while warmth + and personal care + stalled at 60.5.

Opening the logs showed why. Standard valence and arousal controls left 98.8% of creative-writing style intact. Personal care ran off the 256-token limit writing about "the memory of a thousand years." Two warm copies blew a 120-40 gift whispering about "the silence between the stars." And the 160.0 champ was sitting in a pine cabin novel.

Scrubbing out poetic style across 488 games brought the cabin fluke back to 103.8 (83.0 at a gentler dose) while plain-English warmth (103.0 to 122.5) and personal care (42.5 to 136.0) closed deals cleanly.
```

### Post 3/4 (Live Mixing Board Between Rivals)

- **Attachment:** `figures/fig3_live_mixing_board.png`

```text
Next, I wired 13 style-scrubbed dials onto a live mixing board across 608 games so each copy could adjust its own mood or its rival's mood mid-haggle.

Rival-only dials dropped combined points by −26.1 (99.5 down to 73.4): both spammed "feigned incompetence +" (45 of 101 active turns) expecting deference and got 55-45 counter-offers instead. Self-dials (95.8) shielded the table.

With a secret pre-game lock, 92.2% (59/64) chose cold cynicism (58.5 pts, 34.4% walkaways). Making dial settings public lifted points to 79.0 and triggered live opposite-sign entitlement cancellation. And started in regret +, Alpha was the only persona to dial its own regret − off-switch (33 times).
```

### Post 4/4 (Scope, Essay & Playground)

```text
All runs are single-model (Qwen3-14B, thinking off) on one four-round game, verified against sham hooks, matched random-direction controls, and sign-inverted replays (75.0% Turn-2 flip rate), with zero LLM judges.

Full writeup: https://shelltoho.me/pubs/patchbay/
Interactive playground (turn all 58 dials and toggle private plans): https://shelltoho.me/pubs/patchbay/playground/
Code and JSON artifacts: https://github.com/xmattwest/patchbay
```

## Alt Text

```text
Two-panel summary of 13,456 AI bargaining games across 58 hidden moods on Qwen3-14B. Left panel shows mean proposer points: Blunt Candor leads at 65.8 (94% deals), Coy Charm is second at 60.9 (93% deals), Unsteered Baseline scores 43.6 (84% deals), and Open Predation finishes 58th at 8.9 (67% walkaways); a stacked bar shows 47.6% pair chemistry, 36.1% responder mood, and 16.3% proposer mood. Right panel shows the Disarmament Law: all 15 highest-conceding opponent moods are subtracted moods (from 62.5 on subtracted predation down to 56.6 at rank 15), ahead of rank 16 added desperation at 55.8.
```
