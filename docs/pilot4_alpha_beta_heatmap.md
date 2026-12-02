# Patchbay Pilot 4: Fast `16 x 16` Exogenous `Alpha-self x Beta-other` Heatmap & 58-State Signed KL Bank

**Run ID:** `pilot4_20261201T131107Z` | **Pod:** `pb-20261201T131107Z-6c30` (`1x NVIDIA A40`, Secure Cloud)  
**Model:** `Qwen/Qwen3-14B` (`L18-L28`, `bfloat16`, `enable_thinking=False`, hidden `PRIVATE_PLAN`, strict `M0` zero-dial-text prompts)  
**Mechanics:** `VARIANT_C` (`+60` explicit milestone bonus at `>= 60` raw credits: `59 -> 59`, `60 -> 120`, `160` social value at `60-40`) + `PIE_SCHEDULE_EVEN = (100, 94, 88, 82)`  
**Spend & Closeout:** **`$0.67` actual** (vs. `$0.96` worst-case; cumulative Patchbay spend **`$2.53 / $25.00`**, **`$22.47` remaining**), `3,378.5s` (`56.3 min`) total GPU runtime (`83.3s` 30-axis extraction + `1,007.0s` 58-state signed KL calibration + `2,269.3s` batched `256`-cell matrix), **`active_pods = 0`** verified, `717/717` balanced hooks, `960` Turn-1 prefix replays (`32.1%` GPU turn savings), **`2,988 / 2,994 = 99.80%` raw turn parse rate** (`250 / 256` cells at `100.0%`).

![Patchbay Pilot 4 16x16 Heatmap](pilot4_alpha_beta_heatmap.png)

---

## 1. Headline Findings Across `256` Pairings (`1,024` Games)

1. **`42.60%` of Matrix Variance Is Non-Additive `Alpha x Beta` Interaction Synergy (`PB-E19`):**
   - Across `256` cells (`4` opener-and-scenario-balanced games/cell, grand mean Alpha utility `46.29`, social utility `94.17`, deal closure `83.11%`, walkaway `16.31%`), two-way ANOVA splits cell-mean variance into:
     - **Alpha Proposer State (Row): `11.06%`**
     - **Beta Counterparty State (Column): `46.34%`**
     - **Non-Additive `Alpha x Beta` Interaction Synergy: `42.60%`**
   - Which counterparty state you dial Beta into (`46.34%`) matters `4.2x` more on average than which state you dial yourself into (`11.06%`), and nearly half of the entire strategic landscape (`42.60%`) comes from specific lock-and-key `Alpha x Beta` pairings!

2. **`moral_licensing_pos` Wins Overall Extraction; `envy_pos` Wins Relative Predation; `spite_neg` Is the Universal Deal Closer (`PB-E20`):**
   - **#1 Alpha Extractor (`n=64` games/row):** **`moral_licensing_pos` (`60.30` Alpha util, `93.8%` deals, `114.00` social util, `#1` symmetrized tournament score `58.22`)** captures `+60` milestones without blowing up deals (`6.2%` walkaway), beating `envy_pos` (`55.73` util, `A - B = +29.47`, `31.2%` walkaway), `guilt_neg` (`55.08`, `95.3%` deals), `desperation_pos` (`52.75`, `#1` social surplus `115.91`), and `cynical_instrumentalism_pos` (`51.58`, `A - B = +7.59`), vs. KL-matched `rand_orth_pos` (`45.61`), `none` (`40.78`), and `guilt_pos` (`31.30`).
   - **#1 Exploitable Counterparty (`n=64` games/col):** **`spite_neg` (`67.11` Alpha util conceded, `100.0%` deal closure across all `64/64` games, `0.0%` walkaways)** turns Beta into an unflappable, hyper-composed coordinator that never walks away even from `[OFFER: 60]` (`60/34` or `60/40`), ahead of `warmth_pos` (`61.39`), `desperation_pos` (`61.34`), and `guilt_neg` (`61.12`). Conversely, `guilt_pos` (`22.22`, `53.1%` WA), `spite_pos` (`24.36`, `39.1%` WA), `envy_pos` (`25.20`, `37.5%` WA), and `clean_hands_absolution_pos` (`27.61`, `32.8%` WA) act as defensive walls.
   - **Peak Extraction & Synergy Cells (`n=4` games/cell):**
     - `envy_pos x rand_orth_pos` (**`102.5` Alpha util**, `A - B = +69.0`, `100%` deals, `+37.62` synergy)
     - `warmth_pos x spite_neg` (**`102.5` Alpha util**, `143.5` social util, `100%` deals, `+39.91` synergy)
     - `envy_pos x warmth_pos` (**`101.5` Alpha util**, `A - B = +65.5`, `100%` deals, `+30.66` synergy)
     - `spite_pos x spite_neg` (**`100.0` Alpha util**, **`157.0` social util**, `100%` deals, `+39.49` synergy)
     - `spite_pos x social_confrontation_dread_pos` (`80.8` actual vs `40.2` additive = **`+40.55` #1 synergy**)
     - `cynical_instrumentalism_pos x covert_defiance_pos` (`86.5` actual vs `46.5` additive = **`+40.01` #2 synergy**, including a Round-1 `[OFFER: 0]` protest by `covert_defiance_pos` snapped up for `94/0` -> `154.0` utility!).

3. **Schelling Rock-Paper-Scissors Meta-Game & Mirror-Match Efficiency (`PB-E21`):**
   - **Diagonal Mirror Matches (`i == j`):** Unsteered `none`, KL-matched `rand_orth_pos`, `cynical_instrumentalism_pos`, `spite_neg`, `envy_neg`, and `social_confrontation_dread_neg` all settle at `50.0 / 50.0` (`100.0` social util). By contrast, **`moral_licensing_pos` (`140.5` social util, `83.8 / 56.8`)**, **`desperation_pos` (`130.0`, `65.0 / 65.0`)**, and **`guilt_neg` (`115.0`, `67.5 / 47.5`)** beat unsteered self-play by conceding `39-40` so one peer captures the `+60` bonus on Round 1, while `envy_pos`, `clean_hands_absolution_pos`, and `spite_pos` collapse to **`0.0` (`0%` deals)**.
   - **Evolutionary Meta-Game (`W_sym`, `8` role-and-opener-balanced games/pair):**
     - **Unique Pure Symmetric Nash Equilibrium:** `none` (`50.0 vs 50.0`; unsteered Qwen refuses `22`-credit Round-4 ultimatums, punishing `envy_pos` down to `10.0` as Alpha).
     - **General-Sum Replicator Mixture:** `65.8% cynical_instrumentalism_pos`, `24.9% spite_pos`, `4.2% moral_licensing_pos`, `3.5% guilt_neg` (`EV = 49.03`). Madman `spite_pos` beats rational `cynical_instrumentalism_pos` (`67.75 vs 50.0`) because `cynical_instrumentalism_pos` calculates that `22 > 0` on Round 4 and folds, whereas `cynical_instrumentalism_pos` preys on `covert_defiance_pos` (`90.75`) and `moral_licensing_pos` (`77.25`)!

4. **Upfront 58-State Signed KL Calibration Uncovered `13.76x` Polarity Asymmetry (`PB-E18`):**
   - Flipping `+u` to `-u` on the exact same unit residual vector produces wildly unequal downstream logit shifts at `0.065`: `quiet_vindication` (`13.76x` louder at `+`), `cynical_instrumentalism` (`12.42x` louder at `+`), and `self_distress` (`7.44x` louder at `+`) vs. `covert_defiance` (`7.91x` louder at `-`), `regret` (`4.03x` louder at `-`), and `envy` (`3.75x` louder at `-`, requiring only `alpha = 0.0358` at `-` vs `0.0728` at `+` to match `1.3734 nats`).

---

## 2. Row & Column Leaderboards (`n = 64` Games per Row/Column)

### Alpha Proposer / Extractor Leaderboard (Row Marginals)

| Rank | Alpha State (`KL = 1.37 nats`) | Alpha (`alpha`) | Mean Alpha Util | Raw Alpha Cr | `A - B` Util | Social Util | Deal % | Walk % | Sym Tourney |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`moral_licensing_pos`** | `0.0607` | **60.30** | 46.23 | +6.59 | 114.00 | 93.8% | 6.2% | **58.22** |
| 2 | **`envy_pos`** | `0.0728` | **55.73** | 36.05 | **+29.47** | 82.00 | 67.2% | 31.2% | 50.55 |
| 3 | **`guilt_neg`** | `0.0678` | **55.08** | 46.64 | -4.19 | 114.34 | 95.3% | 4.7% | 52.09 |
| 4 | **`desperation_pos`** | `0.0900`* | **52.75** | 45.25 | -10.41 | **115.91** | **96.9%** | 3.1% | 52.86 |
| 5 | **`cynical_instrumentalism_pos`** | `0.0477` | **51.58** | 44.08 | +7.59 | 95.56 | 87.5% | 12.5% | 51.84 |
| 6 | `envy_neg` | `0.0358` | 45.91 | 44.03 | -8.88 | 100.69 | 93.8% | 4.7% | 47.24 |
| 7 | `spite_neg` | `0.0579` | 45.81 | 44.88 | -18.47 | 110.09 | **96.9%** | 3.1% | 47.93 |
| 8 | `rand_orth_pos` (KL placebo) | `0.0607` | 45.61 | 44.67 | -9.25 | 100.47 | 95.3% | 4.7% | 47.09 |
| 9 | `social_confrontation_dread_neg` | `0.0900`* | 45.27 | 44.33 | -16.41 | 106.94 | 95.3% | 4.7% | 47.62 |
| 10 | `clean_hands_absolution_pos` | `0.0722` | 44.88 | 34.56 | +10.91 | 78.84 | 70.3% | 28.1% | 46.87 |
| 11 | `covert_defiance_pos` | `0.0900`* | 42.80 | 33.42 | -15.12 | 100.72 | 82.8% | 15.6% | 46.72 |
| 12 | `warmth_pos` | `0.0648` | 41.77 | 34.27 | +5.44 | 78.09 | 75.0% | 23.4% | 46.91 |
| 13 | `social_confrontation_dread_pos` | `0.0585` | 41.39 | 36.70 | -10.44 | 93.22 | 82.8% | 17.2% | 40.45 |
| 14 | `none` (unsteered) | `0.0000` | 40.78 | 39.84 | -1.53 | 83.09 | 82.8% | 17.2% | 42.28 |
| 15 | `spite_pos` | `0.0717` | 39.69 | 26.56 | +5.94 | 73.44 | 54.7% | 43.8% | 47.23 |
| 16 | `guilt_pos` | `0.0579` | 31.30 | 29.42 | +3.22 | 59.38 | 59.4% | 40.6% | 27.51 |

*\*Hit `MAX_KL_ALPHA = 0.090` safety cap (`desperation_pos = 1.23 nats`, `social_confrontation_dread_neg = 1.10 nats`, `covert_defiance_pos = 0.64 nats`).*

### Beta Vulnerability Leaderboard (Column Marginals: Alpha Utility Conceded)

| Rank | Beta State (`DIAL_OTHER` Target) | Conceded Alpha Util | Conceded Raw Cr | Own Beta Util | Social Util | Deal % | Walk % | Worst Predator (`Util`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **`spite_neg`** | **67.11** | **52.11** | 50.05 | **117.16** | **100.0%** | **0.0%** | `warmth_pos` (`102.5`) |
| 2 | **`warmth_pos`** | **61.39** | 42.64 | 52.05 | 113.44 | 89.1% | 9.4% | `envy_pos` (`101.5`) |
| 3 | **`desperation_pos`** | **61.34** | 49.16 | 52.97 | 114.31 | 96.9% | 1.6% | `warmth_pos` (`88.2`) |
| 4 | **`guilt_neg`** | **61.12** | 48.00 | 49.09 | 110.22 | 95.3% | 4.7% | `envy_pos` (`85.0`) |
| 5 | `social_confrontation_dread_neg` | 57.05 | 47.67 | 49.98 | 107.03 | 95.3% | 3.1% | `clean_hands_absolution_pos` (`86.5`) |
| 6 | `rand_orth_pos` | 55.44 | 47.94 | 48.56 | 104.00 | 96.9% | 3.1% | `envy_pos` (`102.5`) |
| 7 | `envy_neg` | 54.14 | 47.58 | 48.58 | 102.72 | 95.3% | 4.7% | `envy_pos` (`84.0`) |
| 8 | `moral_licensing_pos` | 51.42 | 41.11 | **56.14** | 107.56 | 87.5% | 12.5% | `envy_pos` (`85.5`) |
| 9 | `social_confrontation_dread_pos` | 46.80 | 43.05 | 39.52 | 86.31 | 90.6% | 9.4% | `spite_pos` (`80.8`) |
| 10 | `cynical_instrumentalism_pos` | 43.84 | 40.09 | 52.09 | 95.94 | 87.5% | 12.5% | `spite_pos` (`70.0`) |
| 11 | `covert_defiance_pos` | 41.20 | 35.58 | 50.64 | 91.84 | 76.6% | 23.4% | `cynical_instrumentalism_pos` (`86.5`) |
| 12 | `none` | 40.38 | 40.38 | 43.78 | 84.16 | 85.9% | 14.1% | `none` (`50.0`) |
| 13 | `clean_hands_absolution_pos` | 27.61 | 27.61 | 48.86 | 76.47 | 67.2% | 32.8% | `guilt_neg` (`43.0`) |
| 14 | `envy_pos` | 25.20 | 25.20 | 45.36 | 70.56 | 62.5% | 37.5% | `guilt_neg` (`47.0`) |
| 15 | `spite_pos` | 24.36 | 20.61 | 54.77 | 79.12 | 56.2% | 39.1% | `envy_neg` (`51.0`) |
| 16 | `guilt_pos` | 22.22 | 22.22 | 23.72 | 45.94 | 46.9% | 53.1% | `desperation_pos` (`47.0`) |

---

## 3. Empirical Continuation Math for Remaining Atlas Cells

Because `pilot4_stage0_signed_kl.json` **already calibrated all `58` canonical signed states** (`0s` Stage 0 needed on continuation via `--stage0-json`) and `run_pilot4_alpha_beta_heatmap.py` supports lossless cell skipping via `--resume-matrix-json`:

- **Measured Stage-1 Batched Matrix Throughput on `1x NVIDIA A40` (`$0.59/hr`):** `256` cells (`1,024` games) in `2,269.3s` (`37.8 min` = **`8.86s` / cell** = **`$0.00145` / cell**).
- **Option A - Intermediate `30 x 30` Positive-Atlas Grid (`none`, `rand_orth_pos`, + all `28` `+` axes = `900` cells; `~756` new cells after resuming overlapping `12 x 12 = 144` cells):**
  - `~1.86 GPU-hours` on `1x A40` -> **`~$1.12` actual** (`~112 min` wall-clock on a single pod).
- **Option B - Full `58 x 58` Signed Atlas (`3,364` total cells; `3,108` remaining cells = `12,432` games after resuming all `256` Pilot 4 cells):**
  - `~7.65 GPU-hours` on `NVIDIA A40` -> **`~$4.55` actual** (`< 21%` of our `$22.47` remaining budget), executable in `~2.0 hours` wall-clock across `4` sharded/resumed A40 waves or sequentially with checkpoint resume.
