# Project Rules: `patchbay`

Read `PLAN.md` and the latest entries in `STORY.md` §5 before starting work.

## Open Exploratory Mode (No Preregistration)

- `patchbay` is an **open, exploratory sandbox** for reciprocal self and counterparty residual-stream steering across bargaining, allocation, and social-transaction arenas.
- **Do not preregister hypotheses** and **do not gate exploration behind pre-run prediction locks.**
- Keep the full **30-Axis Master Emotional Atlas** (`28` substantive dials + `2` nuisance controls: `valence`, `arousal`) open for rapid empirical iteration, new arena mechanics, and follow-up sweeps.
- `STORY.md` §2 is strictly optional exploratory scratch notes, not a preregistration lock.

## Evidence & Claims

- Every quantitative claim in prose, HTML reviews, or tables comes from saved artifacts in `runs/` and is recorded in `STORY.md` §3 with an explicit status (`exploratory`, `analytic`, `negative`, or `confirmatory` if explicitly replicated later).
- Keep estimands, denominators, sample sizes, parse rates, and exclusions attached to every reported number.
- Maintain orthogonal confound controls (`float64` QR nuisance projection against `valence` + `arousal`, 2-pass MGS `rand_orth` placebos, `add_special_tokens=False`, balanced per-call hook isolation, and deterministic zero-LLM-judge readouts).

## Compute, Money & Storage (Managed with Nowae)

- **Hard budget cap:** `config/budget.json` (`$25.00` across GPU pods in `logs/budget.tsv` + API sweeps in `logs/api_spend.tsv`; includes `$0.91` from pre-standup Pilots 0/1/1b, leaving `$24.09`).
- **Resource isolation slot (`config/resource_slot.json`):** pod prefix `pb-*` (legacy pre-standup pilot prefix: `ch-pb-`), env prefix `PB_`, SSH tunnel port base `19100`, Azure Blob prefix `patchbay`, dedicated reaper timer `patchbay-reaper.timer`.
- **Budgeted Autonomous Compute:** Agents may launch paid compute (`--confirm-cost`) autonomously *within* `config/budget.json` (`$25.00`) once `$0` pytest + `$0` offline dry-run (`--dry-run-local`), `uv run ../west-research/scripts/west.py resource preflight --project patchbay --worst-usd <X> --check-reaper` (`ok=true`), and a `$0` live Secure Cloud dry-run pass, and the exact `--confirm-cost` matches the verified worst-case USD. Never exceed `config/budget.json` or auto-retry failed paid pods silently.
- **Repo Lean Rule:** Keep git-tracked artifacts `< 2 MB`. Never leave a local `assets/` directory in this repository; stage read-only atlas files from `../west-research/atlas/emotion_bank/` into temporary upload tarballs only. Heavy archives live on Azure Blob (`stafriat5e1ae527/afriat-runs/patchbay/`).

## Design & Drafting

- Figures and interactive review surfaces follow Warm Precision (`../warm-precision`, Dawn State profile).
- Zero em-dashes in documentation, prompts, Folio sources, or public surfaces.
- Publication compilation targets `../folio` via `docs/folio.toml` (`folio verify` and `folio guard` must exit `0`).
