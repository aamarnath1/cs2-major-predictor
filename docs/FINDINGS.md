# Findings register

This file lists everything the project has measured, with the sample size and how much weight
each result can bear under the [research methods standard](RESEARCH_METHODS.md). The
[history](HISTORY.md) has the full narrative.

**Status key**

| Status | Meaning |
|---|---|
| Measured | Estimate with an interval that excludes zero, from out-of-sample data. |
| Not detected | The interval includes zero. The sample could not separate the result from no difference. |
| Descriptive | A count or score from one event, with no test attached. |
| Needs redo | Computed before the standard. Usually the interval resampled single matches instead of whole events, so it is probably too narrow. |
| Data issue | A defect in the inputs that limits other results. |

Phase 1 ([research/phase1_data.md](../research/phase1_data.md)) recomputed F1, F3, F4, F5 and F7 with cluster intervals. The other earlier intervals resampled single matches. Under the standard they must be recomputed with
a cluster bootstrap before they are quoted as evidence, so most rows also carry **Needs redo**.

## Match forecasts

| # | Finding | Numbers | Sample | Status |
|---|---|---|---|---|
| F1 | The four-rater ensemble beats the VRS baseline on top-tier matches (both teams ≥1400 VRS points) | log-loss 0.649 vs 0.673; difference +0.024; cluster CI +0.008 to +0.041 | 643 matches, 50 clusters, Mar–Dec 2026 | Measured (phase 1) |
| F2 | The four raters, Elo+BT, a logistic regression, gradient boosting and a stack all score within ±0.008 of the ensemble | every interval includes 0 | same 635 | Not detected · Needs redo |
| F3 | Among both-top-16 pairs, the edge over VRS | +0.015; cluster CI −0.004 to +0.034 | 296 matches, 30 clusters, Mar–Dec 2026 | Not detected (phase 1) |
| F4 | Among both-top-32 pairs, the edge over VRS | +0.013; cluster CI +0.001 to +0.024 | 704 matches, 67 clusters, Mar–Dec 2026 | Measured (phase 1) |
| F5 | Among pairs where both teams rank 17th or lower, the edge over VRS | +0.010; cluster CI +0.002 to +0.019 | 5,641 matches, 238 clusters, Mar–Dec 2026 | Measured (phase 1) |
| F6 | Elite edge minus lower-tier edge | +0.005 (−0.017 to +0.027), post hoc | 296 / 5,641 | Not detected |
| F7 | Calibration on lower-tier pairs | slope 0.91 (0.83 to 1.01); the earlier gap measure was +0.010 | 5,641 | Not detected (phase 1, slope test) |
| F8 | Calibration gap, elite pairs | +0.019 (−0.015 to +0.054) | 296 | Not detected |
| F9 | Twelve rating changes for top teams: half-lives, Elo K, decay, temperature, an elite-only VRS blend | none passed the pre-registered bar | #29 rounds 1 and 2 | Not detected |
| F10 | Map-pool and veto offsets | map log-loss 0.66479 vs 0.66477; Bo1 0.6416 vs 0.6406 | 2,193 maps, 116 Bo1 | Not detected (no interval computed) |
| F11 | Roster-change shrinkage, using VRS rosters published before match day | no gain in `cs2p.roster_research` | Mar–Nov 2026 | Not detected · Needs redo. Not affected by D3: the module dates its own rosters |
| F12 | Bo1 conversion: raw series odds against converted single-map odds on Singapore Round 1 | 0.618 vs 0.637 | 8 matches | Descriptive |
| F13 | Map-level Elo with round margins, blended with production (M3, frozen after validation) | holdout improvement +0.0006; 98.33% cluster CI −0.0026 to +0.0039. Validation: +0.0033 (+0.0000 to +0.0068). Map Elo alone, M1 and M2: −0.008 and −0.006 in validation | 3,992 holdout matches, 160 clusters, Jun–Dec 2026 | Not detected (phase 2) |
| F14 | Production calibration slope on all ranked pairs | Jan–May 2026: 0.84 (0.74 to 0.95). Jun–Dec 2026: 0.95 (0.84 to 1.06) | 3,537 / 3,992 | Measured in Jan–May (too extreme); not detected in Jun–Dec (phase 2) |
| F15 | Player Elo (team = mean of the five listed players, forecast-time lineups) blended with production (P2, frozen after validation) | holdout improvement +0.0002; 98.33% cluster CI −0.0009 to +0.0012. Validation: +0.0020 (+0.0008 to +0.0032). Player Elo alone: −0.0007 in validation | 3,992 holdout matches, 160 clusters, Jun–Dec 2026; 58% covered by the player model | Not detected (phase 3); gains above 0.0012 excluded |
| F16 | Fixed recalibration slope 0.911, fitted on 2025 (C2, frozen for a prospective test) | development improvement +0.0014 (+0.00005 to +0.0026), not corrected for the two candidates tried. Jun–Dec 2026, descriptive: +0.0001 (−0.0010 to +0.0011) | 3,537 / 3,992 | Development only; not confirmed, not shipped (#35) |
| F17 | Rolling 180-day recalibration slope (C1) | development improvement +0.0010 (−0.0008 to +0.0028). Jun–Dec 2026, descriptive: +0.0002 (−0.0014 to +0.0017) | 3,537 / 3,992 | Not detected (#35) |
| F18 | Recalibrating from an event's own matches | a slope fitted on 40 matches improves the next 60 in 33% to 41% of runs; on 100 matches, 37% to 51% | simulation, 10,000 draws per case | Rule set: never recalibrate mid-event (#35) |

## Singapore (Nov 24 – Dec 13, 2026)

| # | Finding | Numbers | Sample | Status |
|---|---|---|---|---|
| S1 | Match forecasts overall | log-loss 0.667, Brier 0.237; favourites won 67 (58.1 expected) | 98 | Descriptive |
| S2 | By stage | log-loss: Stage 1 0.640, Stage 2 0.655, Stage 3 0.693, playoffs 0.693 | 25 / 33 / 33 / 7 | Descriptive |
| S3 | Stage 3 and playoffs against VRS on the same matches | model 0.694, VRS 0.696; favourite won 63% vs 50% | 40 | Descriptive |
| S4 | Against Polymarket, final pre-match prices | model 0.645, market 0.661; a 75/25 blend scored 0.645 | 78 | Descriptive |
| S5 | Calibration buckets | 50–60% favourites won 74% of 65; 60–70% won 45% of 20; sharpening ×1.25 gave 0.669 | 98 | Descriptive |
| S6 | Pick'em challenges cleared | ours 1 of 6; seed-order card 4 of 6 | 6 challenges | Descriptive |
| S7 | Correct picks | 10 against 14.2 expected by our own simulations | 37 picks | Descriptive |

## Pick'em cards

| # | Finding | Numbers | Sample | Status |
|---|---|---|---|---|
| P1 | Ensemble cards against seed-order cards at past Majors | mean difference 0.0 picks per stage (−1.0 to +1.0); 5 wins, 2 ties, 4 losses | 11 stages | Not detected |
| P2 | Card forecasts against outcomes at past Majors | 43.0 correct picks expected, 48 observed; 3.7 coins expected, 5 observed | 11 stages | Descriptive |
| P3 | Our 3-0 picks at Singapore | 0 of 6 went 3-0; 5 of the 6 advanced | 6 | Descriptive |
| P4 | Strategy A: strongest teams in the advance slots (#30) | cleared 13 of 32 against 15 for the current card; difference −6 points (97.5% CI −26 to +16); mean correct −0.41 (95% CI −0.87 to −0.03) | 32 Swiss stages, 18 events | Descriptive: could only detect 32 points. Not shipped |
| P5 | Strategy B: seed card when our simulated edge is under 9 points (#31) | cleared 14 of 32 against 15; difference −3 points (97.5% CI −15 to +10) | same 32 | Descriptive: could only detect 18 points. Not shipped |
| P6 | Current card against the seed card | cleared 15 against 14 (−22 to +11 points, seed minus current); mean correct 4.38 against 4.28 | same 32 | Descriptive |
| P7 | Our 3-0 picks beyond Singapore | 20 of 64 went 3-0 (20.9 expected); 51 advanced (51.8 expected) | same 32 | Descriptive |

## Data issues

| # | Issue | Effect |
|---|---|---|
| D1 | 57 of 363 past-Major Swiss matches (Shanghai, Austin, Budapest Stage 1) are missing from the rating history | Ratings before later stages miss those results |
| D2 | Singapore Stage 1 Round 2 (8 matches) was never logged before play | Singapore scores cover 98 of 106 matches |
| D3 | `ingest_vrs.build_matches` keeps each match's roster from the **latest** VRS snapshot that lists it, up to about six months after the match | 42% of the 69,984 roster entries differ between the first and last snapshot that lists the match. For example, G2's 2024-08-03 win over NiP is stored with HeavyGod, who joined in January 2025, instead of NiKo. Affected: the Elo `roster_shrink` grid search in `cs2p.backtest`, which chose 0, and `cs2p.bo1_walkforward`. Not affected: production, which uses `roster_shrink = 0`, and F11 |
| D4 | VRS snapshots start on 2024-08-06 and come every 2–3 weeks | Matches before August 2024 only have rosters from later snapshots |
| D5 | Valve's per-match lineup data in the VRS repository is a sample covering Aug 2022 – Aug 2023 only | It cannot supply lineups for the 2024–26 window |
| D6 | Lineup coverage. Rosters public before the match cover 70% of team sides; median age 16 days; they match the event lineup exactly 56% of the time. Liquipedia event lineups cover 36% of series | Limits any player model (phase 1) |
| D7 | Maps in a Bo3 are not independent given pre-match strength: first-map coefficient +0.49 (+0.39 to +0.59) | Series odds built from map odds must model this (phase 1) |
| D8 | Only 34% of rating-history matches link to a Liquipedia event; the rest are clustered by week | Cluster intervals may still understate dependence (phase 1) |
