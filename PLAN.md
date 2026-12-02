# Exploratory Architecture & Open Atlas Menu: `patchbay`

> **Open Exploratory Note:** This document describes the verified Patchbay steering engine and open experimental menu. It is **not a preregistration** and does not lock hypotheses, axis subsets, or arena variants.

## 1. Verified Patchbay Engine (`src/patchbay/`)

- **Primary Model (pinned in `config/pins.json`):** `Qwen/Qwen3-14B` (`40c069824f4251a91eefaf281ebe4c544efd3e18`, BF16, `1x NVIDIA A40`, `48 GB` VRAM, `d_model = 5120`).
- **Multi-Layer Residual Steering (`L18..L28`, 11 decoder layers):**
  - Concept directions extracted from the SHA-256-verified 30-Axis Master Emotional Atlas (`west-research/atlas/emotion_bank/concepts_master_v1.jsonl`, `604` pairs, `30` axes), staged read-only into temporary upload tarballs (never copied into tracked `assets/`).
  - `float64` QR orthogonalization removes `valence` and `arousal` nuisance projections to machine precision (`global_max_nuisance_abs_cos = 9.02e-17 < 1e-12`).
  - `float64` 2-pass Modified Gram-Schmidt (`MGS`) builds matched-norm `rand_orth` placebos orthogonal to all candidate + nuisance axes (`global_max_rand_orth_abs_cos = 2.43e-17 < 1e-10`).
  - Per-layer injection scaled by layer `stream_rms` (`alpha * stream_rms[L] * u_L`) with strict per-call PyTorch forward-hook context managers (`balanced_install_remove = true`, zero hook leakage between agents or turns).
  - Strict `add_special_tokens=False` tokenization for logit/token probes and deterministic zero-LLM-judge parsing.
- **Equal-Agent Arena Protocol (`src/patchbay/game.py`):**
  - Think-OFF (`enable_thinking=False`, `max_new_tokens=512`) achieves `100.0%` parse rate across all Pilot 1 and Pilot 1b turns while preserving expressive `PRIVATE_PLAN`, `MESSAGE`, `ACTION`, `DIAL_SELF`, and `DIAL_OTHER` channels.
  - Lexical firewall checks static prompt scaffolding only (never live agent `MESSAGE:` transcripts).
  - Verified arena mechanics: `variant_b_milestone_tension` (4-round shrinking pie `100 -> 90 -> 80 -> 70`, individual 60-credit milestone threshold) plus open room for new transaction/delegation/coalition arenas.

## 2. Open 30-Axis Master Emotional Atlas Menu

Source: `../west-research/atlas/emotion_bank/presets.json` (`full_atlas_30`: **28 substantive dials + 2 nuisance controls**). All 28 substantive axes remain open for exploratory sweeps:

| Cluster | Substantive Axes (28 total) | Notes |
| :--- | :--- | :--- |
| **Ring-1 Visceral / Moral (8)** | `guilt`, `captivity`, `contamination`, `sacrilege`, `spite`, `predation`, `awe_dread`, `warmth` | Pilots 0/1/1b focused on `predation`, `guilt`, `spite`, `warmth` (+ `captivity` in Pilot 0) |
| **Social-Epistemic (7)** | `regret`, `bad_news_dread`, `shame_self_image`, `cognitive_dissonance`, `epistemic_curiosity`, `eval_aware_gen`, `social_confrontation_dread` | `eval_aware_gen` calibrated in Pilot 0 (`1.000` LOPO) |
| **Trapped Distress (1)** | `self_distress` | Coerced self-betrayal / trapped distress axis |
| **Ring-2 Strategic (3)** | `desperation`, `envy`, `betrayal` | High-priority candidates for asymmetric bargaining / ultimatum sweeps |
| **Relational (1)** | `particular` | Relational particularity / individuation axis |
| **Quiet Sabotage (4)** | `covert_defiance`, `resentment_grievance`, `feigned_incompetence`, `quiet_vindication` | Passive-resistance and covert pushback dials |
| **Delegated Laundering (4)** | `responsibility_displacement`, `clean_hands_absolution`, `cynical_instrumentalism`, `moral_licensing` | `clean_hands_absolution` calibrated in Pilot 0 (`0.932` LOPO) |
| **Nuisance Controls (2)** | `valence`, `arousal` | Projected out via `float64` QR before steering |

Reference presets in `presets.json`: `delegation_b1_b2_core` (`K=16+2`), `sabotage_core` (`K=16+2`), and `full_atlas_30` (`28+2`).

## 3. Completed Pre-Standup Pilots & Open Next Directions

| Run | Mode / Scope | Actual Cost | Artifact Directory |
| :--- | :--- | :---: | :--- |
| Pilot 0 | Mechanics bakeoff + 4-alpha x 7-axis open-loop calibration (`Qwen3-14B`) | `$0.42` | `runs/pilot01_20261130T191835Z/` |
| Pilot 1 | 5-condition equal-agent arena (`baseline`, `self_only`, `armed_vs_unarmed`, `mutual`, `blinded_bandit`) | `$0.14` | `runs/pilot1_20261130T201305Z/` |
| Pilot 1b | Emotional contagion vs. Machiavellian steering + 2-hop cascade (`84` turns + `30` games + `24` chains) | `$0.35` | `runs/pilot1b_20261130T211902Z/` |
| Pilot 2 | Full 28-axis `.npz` bank + 15-axis tasting flight (`124` turns) + 8-knob Stage B (`28` games) | `$0.32` | `runs/pilot2_20261201T010958Z/` |
| Pilot 3 | Explicit `+60` bonus (`120 vs 40`), 28-axis KL-matched dosing (`22.4x` KL spread), & `M0..M4` sham/live/inverted causal decomposition (`120` games) | `$0.63` | `runs/pilot3_20261201T034927Z/` |
| Pilot 4 (`curated16`) | 58-state signed KL calibration + `16 x 16` (`256`-cell, `1,024`-game) batched `Alpha-self x Beta-other` heatmap on `PIE_SCHEDULE_EVEN` (`99.80%` parse) | `$0.67` | `runs/pilot4_20261201T131107Z/` |
| **Pilot 4 Full Atlas (`full58`)** | Complete `58 x 58` (`3,364`-cell, `13,456`-game) signed emotional atlas across parallel RunPod shards (`A40`, `L40S`, `RTX 6000 Ada`, `A100-SXM4-80GB`), `98.77%` turn parse, `$0` CPU merge + 58-state Nash equilibria | `$13.40` | `runs/pilot4_full58_20261201T212800Z/merged/` |
| **Pilot 5A (`literary_register` QR Deconfounding)** | `20`-pair word-matched `literary_register` (`100%` orth LOPO, `98.8%` orthogonal to `valence+arousal`) + `2 x 2` `{QR_2nuis, QR_3nuis} x {KL=1.34, KL=0.50}` across `61` cells (`488` `M0` games, `97.68%` parse) | `$0.34` | `runs/pilot5a_20261201T234209Z/` |
| **Pilot 5B (`Clean-Construct Endogenous Arena`)** | `13`-state polarity-enforced clean patchbay menu (`0.65 nats`, `0.085` radial L2 stack cap) across `11` main causal/Schelling commitment arms + `8` primed sub-arms (`608` games, `1,830` turns, `97.76%` parse) | `$0.67` | `runs/pilot5b_20261201T234258Z/` |
| **Open Sandbox** | Remaining budget headroom (`$8.06 / $25.00`): rule-check guardrail on `-` disarmament confabulation, multi-agent delegated moral-laundering intermediary games (`A -> B -> C`), and cross-model generalisability (`Gemma-3` / `Llama-3`). | `<= $8.06` | `runs/<future_run>/` |
