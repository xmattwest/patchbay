# Patchbay: Turning Mood Dials Inside Two Haggling AIs

[![Essay](https://img.shields.io/badge/Essay-shelltoho.me%2Fpubs%2Fpatchbay-405943)](https://shelltoho.me/pubs/patchbay/)
[![Interactive Playground](https://img.shields.io/badge/Interactive-Playground-F39C12)](https://shelltoho.me/pubs/patchbay/playground/)
[![HF Space](https://img.shields.io/badge/HF%20Space-Interactive%20Desk-2C3E50)](https://huggingface.co/spaces/xmattwest/patchbay)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-14%2C552%20Games%20%2B%20Vectors-87A96B)](https://huggingface.co/datasets/xmattwest/patchbay)

Open-source mechanistic steering engine, deterministic zero-LLM-judge bargaining arena, 3-nuisance `float64` QR prose-style deconfounder, and Folio provenance manifest for **Patchbay** across `14,552` four-round shrinking-pie negotiations in `Qwen/Qwen3-14B` (`40c069824f4251a91eefaf281ebe4c544efd3e18`, `BF16`, thinking disabled, zero emotional words in prompt).

## Live Links

- **Canonical Essay & PDF:** [shelltoho.me/pubs/patchbay/](https://shelltoho.me/pubs/patchbay/) ([PDF](https://shelltoho.me/pubs/patchbay/paper.pdf) · [Markdown](https://shelltoho.me/pubs/patchbay/index.md) · [Provenance](https://shelltoho.me/pubs/patchbay/provenance.json))
- **Accompanying Interactive Pages:**
  - [58-Mood Matchup Playground, De-Poetizer Switch & Live Mixing-Board Player](https://shelltoho.me/pubs/patchbay/playground/)
  - [Full 58 x 58 Canvas & Proposer/Responder Leaderboards](https://shelltoho.me/pubs/patchbay/atlas/)
  - [Verbatim Counterfactual Game Logs & 19-Arm Arena Table](https://shelltoho.me/pubs/patchbay/arena/)
- **Hugging Face Interactive Space:** [huggingface.co/spaces/xmattwest/patchbay](https://huggingface.co/spaces/xmattwest/patchbay)
- **Hugging Face Comprehensive Dataset (Vectors + All 14,552 Transcripts):** [huggingface.co/datasets/xmattwest/patchbay](https://huggingface.co/datasets/xmattwest/patchbay)

## Headline Findings (`153` SHA-256 Bound Metrics)

| Experiment | Scope (`Qwen/Qwen3-14B`, `L18..L28`) | Key Empirical Readout |
| :--- | :--- | :--- |
| **Act 1 · Full 58 x 58 Exogenous Atlas** | `3,364` ordered pairings, `13,456` opener-balanced games (`1.37 nats`, `98.8%` valid turns) | Pairwise chemistry drives `47.6%` of payoff variance (`36.1%` responder, `16.3%` proposer). Blunt candor (`covert_defiance -`, `65.8`) and coy charm (`feigned_incompetence +`, `60.9`; `#1` symmetric `60.0`) lead extraction while `predation +` finishes `#58` (`8.9`, `67.2%` moral-protest walkaways). **15 of 15** highest-conceding responders are subtracted (`-`) moods (`predation -` `62.5`). |
| **Act 2 · Literary-Register Deconfounding** | `61` factorial cells, `488` games (`1.34` and `0.50 nats`, `97.7%` valid turns) | Standard `valence + arousal` QR leaves `98.8%` of a `20`-pair `literary_register` axis intact (`100.0%` orthogonal LOPO). Projecting out `valence + arousal + literary_register` cuts poetic bleed by `64.5` to `87.5 pp`, removes the `eval_aware_gen -` cabin-fiction fluke (`103.8` at `1.34 nats`; `83.0` at `0.50 nats`), and lifts plain-English `warmth +` (`103.0 -> 122.5`) and `particular +` (`42.5 -> 136.0`). |
| **Act 3 · Live 13-Dial Mixing Board** | `19` causal/visibility/prime arms, `608` games (`0.65 nats`/dial, `0.085` RMS stack cap) | Rival-only dialing drops joint value `-26.1` vs self-only (`99.5 -> 73.4`) as peers inject `feigned_incompetence +` (`45/101` active turns) and breed `55-45` counter-offers; inverted vectors (`M5`) drop joint value `-16.8` (`78.9`, `75.0%` immediate Turn-2 action flip). Public visibility cures `92.2%` (`59/64`) covert `Turn-0` cynicism (`58.5 -> 79.0`, `+20.5 pts`) with live `(+u) + (-u)` algebraic cancellation, while `regret +` grabs its own `regret -` off-switch `33` times (`18.8% -> 6.2%` walkaways). |

## Repository Structure

- `src/patchbay/`
  - `steering.py`: Contrastive extraction (`L18..L28`), `float64` QR nuisance projection (`valence`, `arousal`, `literary_register`), 2-pass Modified Gram-Schmidt `rand_orth` placebos, signed KL bisection calibration, per-call balanced PyTorch forward hooks, and `0.085` RMS multi-vector stack clamping.
  - `game.py`: 4-round shrinking-pie (`100 -> 94 -> 88 -> 82`) `+60` asymmetric milestone bargaining engine (`variant_b_milestone_tension`), counterbalanced `DIAL_SELF` / `DIAL_OTHER` menus, Turn-1 prefix replay, lexical prompt firewall, and deterministic regex parsers.
- `config/`
  - `pins.json`: Exact `Qwen/Qwen3-14B` commit SHA and `BF16` inference pins.
  - `literary_register_v1.jsonl`: `20` word-matched plain-vs-literary prose pairs (`0` emotion/bargaining words) used for 3-nuisance QR deconfounding.
- `scripts/`: End-to-end experiment runners (`run_pilot4_alpha_beta_heatmap.py`, `run_pilot5a_literary_deconfound.py`, `run_pilot5b_clean_endogenous.py`), monograph figure builder (`build_monograph_figures.py`), and interactive playground compilers (`build_interactive_story_data.py`, `build_interactive_essay.py`).
- `runs/`: SHA-256-locked `summary.json`, `pilot4_matrices_2d.json`, `pilot5a_cells.json`, `pilot5b_arms.json`, and compressed `.jsonl.gz` transcripts. (The `6.2 MB` `atlas28_bank.npz` steering tensor archive is hosted on [Hugging Face Datasets](https://huggingface.co/datasets/xmattwest/patchbay).)
- `docs/`: Claim-bound `folio.toml` (`153` metrics across `4` SHA-256 artifacts), archival plates (`docs/figures/mono_fig1..3.png`), and standalone HTML companions.
- `tests/`: `41` offline `$0` unit and construct-validity tests (`test_patchbay.py`, `test_pilot1b.py`, `test_pilot2.py`, `test_pilot3.py`, `test_pilot4.py`, `test_pilot5.py`, `test_smoke.py`).

## Verification & Reproduction

```bash
# 1. Run all 41 deterministic unit, hook-balance, QR-orthogonality, and parser tests ($0 CPU)
uv run pytest -q

# 2. Rebuild archival figures and interactive playground from locked runs/ artifacts
uv run python scripts/build_monograph_figures.py
uv run python scripts/build_interactive_story_data.py
uv run python scripts/build_interactive_essay.py

# 3. Verify all 153 bound quantitative claims in docs/folio.toml (requires folio)
folio verify docs/folio.toml
folio guard
```

## Citation

```bibtex
@misc{west2026patchbay,
  title  = {Patchbay: Turning Mood Dials Inside Two Haggling AIs},
  author = {Matt West},
  year   = {2026},
  month  = dec,
  url    = {https://shelltoho.me/pubs/patchbay/}
}
```
