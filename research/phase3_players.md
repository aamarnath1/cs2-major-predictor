# Phase 3: player-level model

Part of the [map and player plan](map_player_plan.md), following the
[research methods standard](../docs/RESEARCH_METHODS.md). It uses the data from
[phase 1](phase1_data.md) and the endpoint and windows from [phase 2](phase2_maps.md).

## Pre-registration

Written and committed before any phase 3 number was computed.

### Question

Does rating **players**, and building each team's strength from the five who play, improve series
forecasts over the team-level production ensemble?

### Endpoint, splits and clusters

Unchanged from phase 2:

- **Primary endpoint:** series log-loss on all VRS-ranked pairs. Improvement = production minus
  candidate, so positive means the candidate is better.
- **Windows:** tune on 2025, validate on Jan–May 2026, sealed holdout Jun 1 – Dec 14, 2026.
- **Clusters:** the Liquipedia event when linked, otherwise the ISO week. Paired cluster bootstrap,
  10,000 resamples, seed 0.

Phase 2 has already scored a team-level candidate on this holdout. No phase 3 choice may use the
holdout.

### Lineups known at forecast time

Each team side of each match gets at most one lineup, by this priority:

1. The **Liquipedia event lineup** of the linked series (`{{TeamCard}}` / `{{TeamParticipants}}`).
   Caveat: event pages can be edited after the event, for example to record a stand-in.
2. The team's **VRS roster from the latest snapshot published before match day**, if that snapshot
   is at most 21 days old.
3. **None.**

Player key: the nickname, case-folded, with any Liquipedia disambiguation suffix removed. Phase 1
found 547 ambiguous nicknames, so different players who share a nickname are merged. This is a
known limitation and is reported.

Rating updates after each match use the same forecast-time lineups. A lineup that only became
known after the match never enters the ratings.

### Model

- **Player Elo:** a team's rating is the mean of its five players' ratings. The win chance is
  `1 / (1 + 10^((R_b − R_a) / 400))`. After the match, each listed player gains or loses `K × (1 − E)`.
- **New players** start at the mean rating of their already-rated teammates in that lineup, or at
  1500 if none are rated.
- **Walk-forward:** ratings run over all history from October 2023. Forecasts for a day use only
  results from earlier days.
- **Coverage rule:** the player model forecasts a match only when both sides have a lineup and at
  least 4 of each side's 5 players have 10 or more rated matches. Otherwise the candidate's forecast
  is production's.

### Candidates

- **P1:** player Elo, with K chosen on the tuning window from {8, 12, 16, 24, 32}.
- **P2:** P1 blended with production in log-odds. The weight w is chosen from {0, 0.1, …, 1} on the
  tuning window.
- **P3:** production, P1 and phase 2's M2 map model (K = 16, round margin, δ = 0.307, as frozen)
  blended in log-odds. The weights (w_P1, w_M2) are chosen on the tuning window over a 0.1 grid,
  with w_P1 + w_M2 ≤ 1; production gets the remainder.

Three candidates in development, reported whatever the outcome.

### Multiple comparisons

At most two candidates go to the holdout. These are the last two of the three slots across phases
2 and 3. Each is tested at α = 0.05 / 3, a 98.33% interval, fixed in phase 2.

### Decision rules, in order (exactly one applies)

1. **No candidate improves on production in validation** (point estimate ≤ 0 for all three).
   Nothing goes to the holdout. Result: "no improvement detected in development".
2. **Otherwise**, the candidates with positive validation improvement, up to two and largest
   first, are frozen and each scored once on the holdout.
   - 2a. A candidate **passes** if its 98.33% paired cluster interval lies entirely above 0.
   - 2b. Otherwise its result is "not detected in the holdout", reported with the estimate,
     interval and detectable effect.

### Pre-registered subgroup and secondary measures (reported only)

- **Roster-change subgroup:** matches where either side's lineup differs by at least one player
  from that team's most recent known lineup at least 60 days earlier.
- **Top-32 subgroup.**
- **Coverage:** the share of matches the player model forecasts.
- **Calibration** slope and intercept of the frozen candidates.
- **Player-key collisions** among the players actually rated.
