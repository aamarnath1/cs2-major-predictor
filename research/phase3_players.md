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

## Development results and holdout decision

These are recorded before the holdout was opened. The numbers are in `phase3_dev.json`.

### Lineup coverage

Lineup sources over all history rows (side A / side B):

| Sources | Share of rows |
|---|---|
| No lineup for either side | 33% |
| VRS roster for both | 15% |
| Event lineup for both | 13% |
| All other mixes | 39% |

The player model covered **55%** of validation matches; the rest used production's forecast.

### Tuning (2025)

K tuning log-loss:

| K | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|
| Log-loss | 0.6524 | 0.6488 | 0.6464 | 0.6437 | 0.6429 |

**K = 32 is the edge of the pre-registered grid**, and log-loss was still falling. The grid cannot
be widened after seeing results, so a larger K stays untested here. A later study must
pre-register a wider grid.

Weights chosen:

- P2: w = 0.2.
- P3: w_P1 = 0.0 and w_M2 = 0.4, so the player model gets **no weight**.

### Validation (Jan–May 2026, all ranked pairs, 3,537 matches)

| | Improvement | 95% cluster CI | Roster-change subgroup (1,931) | Top-32 subgroup (369) |
|---|---|---|---|---|
| P1 | −0.0007 | −0.0060 to +0.0045 | −0.0013 (−0.0102 to +0.0071) | −0.0023 (−0.0132 to +0.0095) |
| P2 | **+0.0020** | +0.0008 to +0.0032 | +0.0029 (+0.0010 to +0.0047) | +0.0009 (−0.0013 to +0.0033) |
| P3 | +0.0033 | +0.0000 to +0.0068 | +0.0029 (−0.0011 to +0.0070) | +0.0052 (−0.0047 to +0.0126) |

### Deviation from the decision rules

Applied mechanically, rule 2 would freeze P3 and P2. With w_P1 = 0, **P3 is exactly phase 2's
M3** (production and M2 at 0.6 / 0.4), and M3 has already had its one holdout evaluation
(+0.0006, not detected). Rule 3 of the methods standard allows one holdout evaluation per model,
and that rule takes precedence over this phase's decision rules. So **P3 does not go to the
holdout**, and its holdout result is the one already reported for M3.

**Frozen for the holdout: P2 only** (K = 32, w = 0.2, α = 0.05/3). The third holdout slot stays
unused. The P3 case was not anticipated when the rules were written; for future
pre-registrations, a candidate identical to an already-tested model is excluded by rule.

## Holdout results

Scored once with `python -m cs2p.player_model holdout`, after commit 3c5af2c froze P2. The numbers
are in `phase3_holdout.json`. A leakage spot check passed beforehand: when every result from June
2026 on was reversed, none of the 32,873 earlier forecasts changed.

Sealed holdout, Jun 1 – Dec 14, 2026. Improvement = production log-loss minus candidate log-loss.

| P2 (player Elo K = 32, w = 0.2) | Matches (clusters) | Production | P2 | Improvement | 98.33% cluster CI |
|---|---|---|---|---|---|
| All ranked pairs | 3,992 (160) | 0.6368 | 0.6367 | +0.0002 | −0.0009 to +0.0012 |
| Roster-change subgroup | 2,194 (149) | 0.6316 | 0.6312 | +0.0004 | −0.0014 to +0.0020 |
| Top-32 subgroup | 462 (43) | 0.6451 | 0.6447 | +0.0004 | −0.0018 to +0.0029 |

The player model covered 58% of holdout matches.

**Decision: rule 2b, not detected in the holdout.** The interval is narrow: at this confidence
level it excludes improvements larger than 0.0012 log-loss for this model.

As in phase 2, the validation estimate (+0.0020) was larger than the holdout estimate (+0.0002).

### Secondary measures (descriptive)

- **P2 calibration slope:** 0.88 (0.77 to 0.99) in validation; 0.97 (0.87 to 1.10) in the holdout.
- **Player keys:** 3,668 rated. 239 of them (7%) correspond to more than one Liquipedia player page,
  so some ratings merge different players who share a nickname.

## Outcome of the map and player plan

| Phase | Candidate sent to the holdout | Holdout improvement (98.33% CI) | Result |
|---|---|---|---|
| 2 | M3: map Elo with round margin, blended | +0.0006 (−0.0026 to +0.0039) | Not detected |
| 3 | P2: player Elo, blended | +0.0002 (−0.0009 to +0.0012) | Not detected |

Neither map-level nor player-level evidence, as built here, improved series forecasts by a
detectable amount on the sealed holdout. The production ensemble stays as it is. Two of three
holdout slots were used. The holdout's results are now known for all of these model families, so
any further work on them needs a new holdout, which means the next Major and later matches.

### Limits of these tests

- Lineups were known for only part of the matches: the player model covered 55–58%.
- Player keys merge some players who share a nickname (7% of rated players).
- K = 32 was the edge of the pre-registered grid.
- No individual player performance statistics were used; only which five players took part.

Each of these is a design choice for a future pre-registered study, not an explanation of the
result.
