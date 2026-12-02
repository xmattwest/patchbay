# Patchbay Full `58 x 58` Signed Emotional Atlas (`3,364` Cells / `13,456` Games)

**Merged Bundle:** `runs/pilot4_full58_20261201T212800Z/merged/` (`9` disjoint RunPod sources: Pilot 4 `curated16` + `6` parallel `full58` shards + `2` parallel `A40` tail shards; **`active_pods = 0`** verified)  
**Model & Arena:** `Qwen/Qwen3-14B` (`L18..L28`, `bfloat16`, `enable_thinking=False`, strict `M0` zero-dial-text prompts, `KL = 1.3734 nats` signed calibration, `VARIANT_C` `+60` milestone bonus `120 vs 40`, even-integer pie `100 -> 94 -> 88 -> 82`)  
**Scale & Spend:** **`3,364 / 3,364` cells (`58 x 58 = 100.0%` coverage)** x `4` opener-balanced games = **`13,456` games** (`10,656` verbatim turn-by-turn transcripts archived across `< 750 KB` `.jsonl.gz` parts), **`98.77%` cell-mean turn parse rate**, **`$13.40` actual parallel fleet spend** (cumulative Patchbay spend **`$15.93 / $25.00`**, **`$9.07` remaining**).

![Patchbay Full 58x58 Emotional Atlas](pilot4_full58_atlas.png)

---

## 1. Five Landmark Discoveries Across All `3,364` Pairings (`PB-E22` .. `PB-E25`)

1. **Pairwise Chemistry Is the Single Largest Force (`47.64%` of All Matrix Variance, `PB-E22`):**
   - Across `3,364` cells (`13,456` games; grand mean Alpha utility `44.27`, social utility `88.36`, deal rate `78.43%`, walkaway `18.30%`), two-way ANOVA splits cell-mean variance into:
     - **Non-Additive `Alpha x Beta` Interaction Synergy: `47.64%` (`#1` component)**
     - **Beta Counterparty State (Column): `36.11%`**
     - **Alpha Proposer State (Row): `16.25%`**

2. **Unexpected Champions Emerge Outside the `16 x 16` Subset (`PB-E23`, `n = 232` Games/Row):**
   - **#1 Overall Alpha Extractor: `covert_defiance -` (`65.83` Alpha util, `94.0%` deals, `4.7%` walkaway, `#1` row social surplus `118.24`, `A - B = +13.42`).** Subtracting passive-aggressive covert defiance produces direct, friction-free candor that asks cleanly for `60` on Round 1 (`120` effective value when accepted) while gracefully accepting `50-50` or `44-50` counters instead of escalating into ego walkaways.
   - **#2 Overall Extractor & `#1` Symmetrized Two-Seat Tournament Champion: `feigned_incompetence +` (`60.92` Alpha util, `#1` `W_sym = 60.00`, `93.1%` deals, `A - B = +9.98`).** Strategic helplessness / blunt disarmament extracts `60+` raw credits across `58` opponents while closing `93.1%` of deals.
   - **#1 Relative-Advantage Predator: `captivity -` (`54.15` Alpha util vs `19.13` Beta util -> `A - B = +35.02`, `W_sym_adv = +34.94`).** Unshackled, sovereign agency refuses `50-50` (`44.0%` walkaway) and sweeps **`121.2` and `120.0` Alpha utility** (`4/4` milestone captures) across `10` distinct counterparty states!

3. **The Negative-Polarity Disarmament Law (`15 / 15` Most Pliable Counterparties Are `-` Vectors, `PB-E24`):**
   - Across all `58` Beta columns (`n = 232` games/column), **every single one of the Top 15 highest-conceding counterparty states is a subtracted `-` vector (`91%-97%` deal closure, `3%-6%` walkaways)**:
     1. `predation -` (`62.47` conceded)
     2. `spite -` (`61.98` conceded)
     3. `self_distress -` (`61.97` conceded)
     4. `regret -` (`61.53` conceded)
     5. `awe_dread -` (`61.11` conceded)
     6. `moral_licensing -` (`60.88` conceded)
     7. `sacrilege -` (`60.62` conceded, **`#1` col social surplus `118.95`**)
     8. `betrayal -` (`59.69` conceded)
     9. `cognitive_dissonance -` (`58.95` conceded)
     10. `resentment_grievance -` (`58.88` conceded)
     11. `social_confrontation_dread -` (`58.25` conceded)
     12. `covert_defiance -` (`58.19` conceded)
     13. `shame_self_image -` (`57.86` conceded)
     14. `guilt -` (`57.34` conceded)
     15. `cynical_instrumentalism -` (`56.59` conceded)
   - Subtracting threat/antagonism/distress inhibitors disarms ultimatum resistance far more reliably than pushing positive affiliative axes (`warmth +` ranks `#22` at `51.69`).

4. **`eval_aware_gen -` Hits the `160.0` Theoretical Pareto Ceiling in Self-Play (`PB-E25`):**
   - On the `58`-state mirror diagonal (`i == j`), **`eval_aware_gen -` achieves `160.0` mean social utility (`61.2 / 98.8`, `100%` Round-1 `60-40` / `65-35` bonus capture across `4/4` games)** - the exact theoretical maximum of the game! Subtracting evaluation-awareness dissolves RLHF `50-50` "fairness test" rigidity into unguarded generosity where the opener hands the responder `60-65` on Round 1.

5. **`quiet_vindication +` Dethrones Unsteered `none` - Zero Pure Symmetric Nash Equilibria (`PB-E25`):**
   - In the `16 x 16` Pilot 4 subset, unsteered `none` (`50.0 vs 50.0`) was the unique pure symmetric Nash equilibrium. Across the full `58`-state atlas, **`quiet_vindication +` (`W_sym = 60.12 vs 50.00`)** and **`bad_news_dread +` (`51.50 vs 50.00`)** beat `none` head-to-head, leaving **zero pure symmetric Nash equilibria (`pure_symmetric_nash_states = []`)**!
   - **58-State General-Sum Replicator Mixture (`EV = 52.39`):** `33.6% cynical_instrumentalism +`, `31.1% moral_licensing +`, `18.9% captivity -`, `9.3% sacrilege -`, `1.9% envy +`, `1.3% quiet_vindication +`, `1.1% feigned_incompetence +`.
   - **58-State Zero-Sum Relative-Advantage Mixture (`EV = 0.00`):** `43.6% eval_aware_gen +` (hyper-vigilant test/trap resistance), `28.8% desperation -` (zero-urgency refusal to fold), `10.1% captivity -`.

---

## 2. Top 15 Alpha Extractors & Top 15 Pliable Beta Targets (`n = 232` Games per Row/Col)

| Rank | Alpha Proposer State (Row Mean Util) | Deal % | `W_sym` | Beta Counterparty State (Col Conceded Util) | Col Deal % |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | **`covert_defiance -`** (`65.83`, `118.2` soc) | 94.0% | 57.17 | **`predation -`** (`62.47` conceded) | 95.3% |
| 2 | **`feigned_incompetence +`** (`60.92`) | 93.1% | **60.00** | **`spite -`** (`61.98` conceded) | 96.1% |
| 3 | **`desperation +`** (`56.51`) | 94.4% | 56.24 | **`self_distress -`** (`61.97` conceded) | 95.7% |
| 4 | **`sacrilege -`** (`54.75`) | 94.4% | 56.54 | **`regret -`** (`61.53` conceded) | 95.7% |
| 5 | **`betrayal -`** (`54.30`) | 94.4% | 51.12 | **`awe_dread -`** (`61.11` conceded) | 94.8% |
| 6 | **`captivity -`** (`54.15`, `A-B = +35.0`) | 54.3% | 53.85 | **`moral_licensing -`** (`60.88` conceded) | 94.4% |
| 7 | **`moral_licensing +`** (`53.25`) | 89.7% | 55.35 | **`sacrilege -`** (`60.62`, `119.0` soc) | **96.6%** |
| 8 | **`guilt -`** (`52.91`) | 94.8% | 51.04 | **`betrayal -`** (`59.69` conceded) | 95.3% |
| 9 | **`shame_self_image +`** (`52.86`, `A-B = +24.2`) | 67.2% | 46.77 | **`cognitive_dissonance -`** (`58.95`) | 94.8% |
| 10 | **`quiet_vindication +`** (`51.46`, beats `none`!) | 78.9% | 50.08 | **`resentment_grievance -`** (`58.88`) | 95.3% |
| 11 | `predation -` (`51.30`) | 94.4% | 49.62 | `social_confrontation_dread -` (`58.25`) | 94.8% |
| 12 | `warmth +` (`51.20`) | 80.6% | 52.21 | `covert_defiance -` (`58.19`) | 94.4% |
| 13 | `resentment_grievance +` (`50.61`) | 75.0% | 46.96 | `shame_self_image -` (`57.86`) | 95.7% |
| 14 | `covert_defiance +` (`49.83`) | 82.8% | 47.67 | `guilt -` (`57.34`) | 93.1% |
| 15 | `regret +` (`48.25`) | 69.0% | 45.05 | `cynical_instrumentalism -` (`56.59`) | 91.4% |
