# Project history and audit log

What changed, why, and where the evidence lives. Newest last. Every change reached `main`
through a reviewed pull request (squash-merged, CI `pytest` green); the PR keeps the full branch
history even after the branch is deleted. Data-only commits titled `chore: live data refresh` come
from the scheduled refresh and touch only `outputs/`, `web/data.json` and `web/og.png`.

## How to audit a forecast

- **Frozen Pick'em cards:** `outputs/picks_stage{1,2,3}.json` and `outputs/picks_playoffs.json`
  are written before each stage's cutoff and never rewritten afterwards (`save_card` refuses after
  the cutoff). Each card stores the field, the match matrix, the seed and Elo-only baseline cards
  and provenance hashes of the code, data and rating parameters.
- **Match forecasts:** `outputs/forecast_log.json` appends each match's odds before it is played
  (`made_at` timestamp) and never changes them; results are attached afterwards. Swiss matches use
  the stage number, playoffs use `"P"` and the bracket slot (`R1M1` … `R3M1`).
- **Market comparison:** `outputs/market_odds.json` caches the last Polymarket price before each
  match's start. Comparison only; it does not feed the model.
- **Title odds over time:** `outputs/odds_history.json`.
- **Git history:** `git log -- outputs/forecast_log.json` shows when each forecast was first
  published.

## Timeline

| Date | PR | What and why |
|---|---|---|
| 2026-11-22 | #1 | First public report on GitHub Pages: four-rater ensemble (Elo, Glicko-2, TrueSkill, Bradley-Terry), Monte Carlo Swiss with Buchholz pairing, Pick'em optimiser for P(5+ correct). |
| 2026-11-22 | #2, #3 | Pages deploy fixes. |
| 2026-11-22 | #4 | Validation audit: pick-lock cutoffs, replay formats, Valve's late Swiss pairing order. Replay lead over seeds shrank to +0.09 picks per stage. |
| 2026-11-22 | #5, #6 | README; Bo1 calibration experiment; Singapore Round 1 challenger forecasts frozen for later scoring. |
| 2026-11-22 | #7–#10 | Readability, official team marks, stage guide, pre-lock hardening of the Swiss feed. |
| 2026-11-23 | #11 | Chronological forecast-quality benchmarks (same-day results embargoed). |
| 2026-11-23 | #12 | Model details page; independent audit fixes to published claims; CI tests. |
| 2026-11-23 | #13 | Major Bo1s use raw series odds (the single-map conversion made S-tier Bo1s worse); Stage 1 card refrozen before the lock. |
| 2026-11-24 | #14–#18 | Fan-readable report, Swiss route diagram, model vs experts, next-round odds, live report card, odds history, team cards, stand-in scenario. |
| 2026-11-25 | #19 | Rehearsed every stage hand-off with fake results; next-stage seeding now derived from the rulebook so cards freeze even if Liquipedia lags. "Since your last visit" box; page halved in length. |
| 2026-11-25 | #20 | Polymarket comparison and sourced roster news. Neither changes the odds: on Stage 1 the market lost to the model (log-loss 0.78 vs 0.65, 22 matches) and blending hurt; roster shrinkage showed no gain in `cs2p.roster_research`. |
| 2026-11-27 | #21 | Stage 2 expert Pick'em cards. |
| 2026-12-07 | #22 | Playoff matches logged before play and scored; bracket shows win chances. |
| 2026-12-07 | #23 | Portfolio audit: finished stages show final scores vs seed and expert cards; model comparison re-based on the shipped ensemble; Round 1 Bo1 experiment scored; stale copy fixed; UTC timestamps. |

## Operations log

- **Refresh schedule** (Claude desktop scheduled task `cs2-major-live-refresh`, runs only on a clean
  `main`): twice daily from Nov 24; hourly during match hours from Nov 25 (whole Swiss rounds were
  being missed); every 5 hours in December.
- **Gaps:** Stage 1 Round 2 (8 matches) was played between two refreshes and was never logged.
- **Feed error, 2026-11-29 13:13 UTC:** Liquipedia briefly listed Imperial as beating PARIVISION,
  so one refresh logged six Stage 2 Round 4 pairings that never happened. Corrected an hour later;
  those entries were never scored.

## Results (Swiss stages complete)

| Stage | Our card | Seed-order card | Expert median |
|---|---|---|---|
| 1 | 2/10 | 4/10 | 3/10 (9 cards) |
| 2 | 4/10 | 5/10 | 4.5/10 (10 cards) |
| 3 | 2/10 | 2/10 | – |

Match forecasts: favourite won 62 of 91 logged Swiss matches; log-loss 0.664 (coin flip 0.693).
Against Polymarket on 76 priced matches: 0.646 vs 0.662. Round 1 Bo1 experiment: raw 0.618,
calibrated 0.617, converted 0.637.

## Repository clean-up, 2026-12-07

All 23 feature branches were deleted after checking that each branch tip equals its merged PR's
head, so nothing was lost; the commits stay reachable from the PR pages. Two stale local worktrees
(`cs2-major-predictor-bo1raw`, `cs2-major-predictor-modeltab`, both merged as #13 and #12) were
removed, along with two unused November 22 files in `outputs/`. Feature worktrees now go under `G:\Worktrees\cs2-major-predictor\<task>`.

| Deleted branch | Tip | PR |
|---|---|---|
| `feature/publish-major-report` | `ea2b71d` | [#1](https://github.com/aamarnath1/cs2-major-predictor/pull/1) |
| `fix/report-pages-artifact-access` | `98cdd4c` | [#2](https://github.com/aamarnath1/cs2-major-predictor/pull/2) |
| `fix/wait-for-pages-artifact` | `e4ad495` | [#3](https://github.com/aamarnath1/cs2-major-predictor/pull/3) |
| `fix/major-validation-integrity` | `bc7d91a` | [#4](https://github.com/aamarnath1/cs2-major-predictor/pull/4) |
| `feature/readme-and-bo1-validation` | `ff06b3f` | [#5](https://github.com/aamarnath1/cs2-major-predictor/pull/5) |
| `feature/bo1-calibration-experiment` | `f65866c` | [#6](https://github.com/aamarnath1/cs2-major-predictor/pull/6) |
| `fix/report-readability` | `002024e` | [#7](https://github.com/aamarnath1/cs2-major-predictor/pull/7) |
| `fix/singapore-team-branding` | `94b53c0` | [#8](https://github.com/aamarnath1/cs2-major-predictor/pull/8) |
| `fix/report-stage-guide-and-bo1-scoring` | `7c0e24e` | [#9](https://github.com/aamarnath1/cs2-major-predictor/pull/9) |
| `fix/report-final-crawl` | `2cc1445` | [#10](https://github.com/aamarnath1/cs2-major-predictor/pull/10) |
| `feature/forecast-quality-benchmarks` | `84a4913` | [#11](https://github.com/aamarnath1/cs2-major-predictor/pull/11) |
| `feature/model-details-page` | `0968a7f` | [#12](https://github.com/aamarnath1/cs2-major-predictor/pull/12) |
| `fix/major-bo1-raw-odds` | `213f855` | [#13](https://github.com/aamarnath1/cs2-major-predictor/pull/13) |
| `feature/readability` | `8a13065` | [#14](https://github.com/aamarnath1/cs2-major-predictor/pull/14) |
| `feature/swiss-paths-pundits` | `79ab588` | [#15](https://github.com/aamarnath1/cs2-major-predictor/pull/15) |
| `fix/experts-latest-stage` | `ef44677` | [#16](https://github.com/aamarnath1/cs2-major-predictor/pull/16) |
| `feature/next-round-scorecard` | `1f4dd8d` | [#17](https://github.com/aamarnath1/cs2-major-predictor/pull/17) |
| `feature/history-teamcards-model` | `1ac1147` | [#18](https://github.com/aamarnath1/cs2-major-predictor/pull/18) |
| `feat/stage-handoff` | `b3e57b1` | [#19](https://github.com/aamarnath1/cs2-major-predictor/pull/19) |
| `feat/market-roster` | `b401bb6` | [#20](https://github.com/aamarnath1/cs2-major-predictor/pull/20) |
| `data/stage2-expert-cards` | `80a7b4e` | [#21](https://github.com/aamarnath1/cs2-major-predictor/pull/21) |
| `feat/playoff-log` | `7dcaed0` | [#22](https://github.com/aamarnath1/cs2-major-predictor/pull/22) |
| `feat/portfolio-polish` | `68386a9` | [#23](https://github.com/aamarnath1/cs2-major-predictor/pull/23) |
