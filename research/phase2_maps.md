# Phase 2: map-level model

Part of the [map and player plan](map_player_plan.md), following the
[research methods standard](../docs/RESEARCH_METHODS.md). It uses the data and planning numbers
from [phase 1](phase1_data.md).

## Pre-registration

Written and committed before any phase 2 number was computed.

### Question

Does rating teams from individual maps and round scores, instead of series results, improve
series forecasts?

### Endpoint and splits

Changed from the plan on 2026-12-21, after phase 1 showed the top-32 holdout could only detect an
effect of 0.016 log-loss.

- **Primary endpoint:** series log-loss on **all ranked pairs** (both teams VRS-ranked at the
  latest snapshot before the match). The comparison is production ensemble minus candidate,
  so positive means the candidate is better.
- **Tuning window:** 2025-01-01 to 2025-12-31. Parameters are chosen here.
- **Validation window:** 2026-01-01 to 2026-05-31. Candidates are compared here, and at most one
  is chosen for the holdout.
- **Sealed holdout:** 2026-06-01 to 2026-12-14. 3,992 ranked-pair matches in 160 clusters;
  detectable effect about 0.0058 log-loss (phase 1).
- **Subgroup, reported but not a test:** pairs where both teams are top 32.
- **Prospective test:** the next Major.

Clusters are the same as in phase 1: the Liquipedia event when the match links to one, otherwise
the ISO week. Each forecast uses only maps played before match day.

### Data

- Map results come from `matches_liquipedia.csv`: map names, round scores and played order.
- Liquipedia team names are mapped to VRS names through `liquipedia_team_map.csv`.
- **Fallback to production:** a candidate forecasts a match only when both teams have at least 10
  rated maps before match day. Otherwise the candidate's forecast is production's. That keeps the
  comparison on every ranked pair, as a deployable model would be, and coverage is reported.

### Candidates

All map ratings are Elo on maps. Each map is one game, updated once per day in canonical order,
as `build_features` does. The rating scale is 400.

- **M1, map Elo:** K is chosen on the tuning window from {8, 12, 16, 24, 32}. Series odds come
  from map odds:
  - **Bo1:** the map probability.
  - **Bo3 and Bo5:** played map by map. Before each map after the first, the log-odds shift by
    δ × (maps won so far by A minus maps won by B). δ is fitted on the tuning window's Bo3 series
    by maximum likelihood. Phase 1 found the maps in a series are not independent, which is why δ
    is needed.
- **M2, map Elo with round margin:** as M1, but each update is scaled by
  `ln(1 + |round difference|) / ln(7)`. K is again chosen from the same grid on the tuning window.
  δ is refitted.
- **M3, blend:** M2's series odds averaged in log-odds with the production ensemble. The weight w
  is chosen from {0, 0.1, …, 1} on the tuning window.

Three candidates in development. This number is reported whatever happens.

### Multiple comparisons

Across phases 2 and 3, at most three candidates reach the holdout: at most one from phase 2, at
most two from phase 3. Each is tested at α = 0.05 / 3, which means a 98.33% interval (Bonferroni),
fixed now. That way phase 2 can be evaluated before phase 3 exists.

### Decision rules, in order (exactly one applies)

1. **No candidate improves on production in the validation window** (point estimate ≤ 0 for all
   three). Nothing goes to the holdout. Result: "no improvement detected in development".
2. **Otherwise**, the candidate with the largest validation improvement is frozen and scored once
   on the sealed holdout.
   - 2a. If the 98.33% paired cluster-bootstrap interval of its holdout improvement lies entirely
     above 0, it **passes**. It becomes eligible for production after phase 3, subject to the
     prospective test.
   - 2b. Otherwise the result is "not detected in the holdout", reported with the estimate,
     interval and detectable effect.

### Secondary measures (reported only)

- map log-loss in the validation window, clustered by series
- the top-32 subgroup
- calibration slope and intercept for the chosen candidate
- coverage: the share of matches where the candidate used map ratings rather than falling back

### Clarification (committed before any phase 2 number)

Rating-history matches carry no series format. A candidate uses the format of the linked
Liquipedia series when one exists. Otherwise it assumes Bo3, the same convention production
uses (its matrix is Bo3).

The rating-history matches from Jan–May 2026 that link to Liquipedia are compared once to check
how often this matters: the share that were Bo1. Development runs as `python -m cs2p.map_model
develop`, which writes `research/phase2_dev.json` and the frozen choice to
`research/phase2_frozen.json`. The holdout runs only through `python -m cs2p.map_model holdout`,
after the frozen choice is committed.

## Results

Produced by `python -m cs2p.map_model develop`, `holdout` and `secondary`. The numbers are in
`phase2_dev.json`, `phase2_frozen.json`, `phase2_holdout.json` and `phase2_secondary.json`.
Commit 937cbf1 froze the candidate before the holdout was scored. A spot check confirmed that no
forecast before a cutoff changes when every result after it is flipped.

### Tuning (2025)

| | Chosen | Tuning log-loss |
|---|---|---|
| M1 | K = 16, δ = 0.31 | 0.6412 |
| M2 | K = 16, δ = 0.31 | 0.6392 |
| M3 | weight on M2 w = 0.4 | 0.6282 |

δ is the log-odds shift per map lead. Its positive value agrees with phase 1: within a Bo3, the
team that is ahead on maps wins the next map more often than pre-match strength predicts.

### Validation (Jan–May 2026, all ranked pairs, 3,537 matches, 131 clusters)

Improvement = production log-loss minus candidate log-loss; positive means the candidate is better.

| | Improvement | 95% cluster CI | Top-32 subgroup (369) |
|---|---|---|---|
| M1 | −0.0084 | −0.0165 to +0.0004 | −0.0063 (−0.0328 to +0.0145) |
| M2 | −0.0062 | −0.0144 to +0.0025 | +0.0012 (−0.0248 to +0.0206) |
| M3 | **+0.0033** | +0.0000 to +0.0068 | +0.0052 (−0.0047 to +0.0126) |

Map ratings covered 76% of matches; the rest used production's forecast. Of the validation
matches linked to Liquipedia, 4% were Bo1, so the Bo3 assumption for unlinked matches affects few
matches. **Decision:** rule 2. M3 was frozen.

### Sealed holdout (Jun 1 – Dec 14, 2026, all ranked pairs, 3,992 matches, 160 clusters)

| | Production | M3 | Improvement | 98.33% cluster CI |
|---|---|---|---|---|
| All ranked pairs | 0.6368 | 0.6363 | +0.0006 | −0.0026 to +0.0039 |
| Top-32 subgroup (462) | | | +0.0024 | −0.0029 to +0.0083 |

**Decision: rule 2b, not detected in the holdout.** The design could detect an improvement of
about 0.0058 (phase 1), and the observed +0.0006 is well below that. M3 does not go into
production.

The holdout estimate (+0.0006) is smaller than the validation estimate (+0.0033). Choosing the
best of three candidates on the validation window makes that window's estimate for the winner
biased upward, which is why the decision rests on the holdout.

### Secondary measures (descriptive)

| | Calibration slope (95% CI), validation | Calibration slope, holdout |
|---|---|---|
| Production | 0.84 (0.74 to 0.95) | 0.95 (0.84 to 1.06) |
| M3 | 0.87 (0.77 to 0.98) | 0.94 (0.83 to 1.06) |

A slope below 1 means the forecasts were too extreme. Production's interval in Jan–May 2026
excludes 1; in Jun–Dec it does not. This belongs to calibration tracking (#35).

Map log-loss in validation, clustered by series (5,961 maps): M1 0.6591 (0.6524 to 0.6659),
M2 0.6573 (0.6504 to 0.6643). The difference was not tested.

### What this means for the plan

- Map-level ratings with round margins, alone or blended with production, did not produce a
  detectable gain on the sealed holdout.
- One of the three holdout slots (α = 0.05 / 3 each) has now been used, and two remain for phase 3.
- The holdout's team-level results are now known, so it is no longer unseen for any model built
  on map data. Phase 3 candidates must not be tuned on it.
