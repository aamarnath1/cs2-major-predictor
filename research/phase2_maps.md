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
