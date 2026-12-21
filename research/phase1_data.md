# Phase 1: data foundation

Part of the [map and player plan](map_player_plan.md), following the
[research methods standard](../docs/RESEARCH_METHODS.md).

## Pre-registration

Written and committed before any phase 1 number was computed.

Phase 1 is **descriptive**. It builds data and measures data quality and sample sizes. It makes no
model decision and has no pass/fail bar. Its outputs set the planning numbers that the phase 2
and 3 pre-registrations must use.

### 1. Correctly dated rosters

Each match gets the roster from the **earliest** VRS snapshot dated on or after the match, for
each side, plus the gap in days. It goes in a new file, `data/processed/rosters_dated.csv`;
`matches.csv` is not changed. Reported:

- coverage
- the distribution of the gap
- the share of matches where the dated roster differs from the stored one

A unit test checks that a roster from a later snapshot never replaces an earlier one.

### 2. Event lineups

Every `{{TeamCard}}` block in the cached Liquipedia event pages is parsed into one row per
(event page, team): players p1–p5 (using the `pNlink` page name when present), substitutes, coach
and event dates. Each Liquipedia series is then linked to the lineups of both of its teams at its
event. Reported:

- the share of series with a lineup for both teams, by year and tier
- how many TeamCards list more than five players

### 3. Player identity

An alias table maps Liquipedia page names and VRS nicknames, case-insensitively, to one player
key. Reported:

- the number of player keys
- nicknames that map to more than one Liquipedia page (collisions)

### 4. Links between sources

Each VRS match is linked to a Liquipedia series with the same team pair, matched through
`liquipedia_team_map.csv`, within one day. Reported:

- the link rate by year
- for linked matches, how far the VRS dated roster and the Liquipedia lineup agree: the share
  with 5, 4, 3 and at most 2 players in common, counted only where the VRS snapshot gap is at
  most 21 days

### 5. Map data

Reported:

- the number of maps per series
- the share of series with round scores
- **dependence between maps:** in Bo3 series, a logistic regression of the second-map result on
  the first-map result plus the pre-match ensemble log-odds for the same team, with a cluster
  bootstrap interval for the first-map coefficient. A coefficient of 0 means the maps behave as
  independent once team strength is known.

### 6. Cluster definition and planning numbers

- **Cluster:** the Liquipedia event when a VRS match links to one (item 4), otherwise the ISO
  calendar week. Week-only clustering is run as a sensitivity check. 10,000 bootstrap resamples,
  seed 0.
- **Planning numbers** for the primary endpoint (series log-loss on pairs where both teams are
  VRS top 32):
  - the number of matches and clusters in the development window (2025-01-01 to 2026-08-31) and
    the sealed holdout (2026-09-01 to 2026-12-14)
  - the cluster standard error of the paired log-loss difference between Elo alone and the
    production ensemble in the development window, used as a stand-in for a new model's paired
    difference
  - the minimum detectable effect in the holdout:
    `(1.96 + 0.84) × SE_dev × sqrt(n_dev_clusters / n_holdout_clusters)`

This phase computes no holdout log-loss of any model. Only counts are taken from the holdout
window.

### 7. Earlier results recomputed under the standard

F1, F3, F4, F5 and F7 from the [findings register](../docs/FINDINGS.md) are recomputed on the
same matches and windows as before, with the paired cluster bootstrap from item 6, plus the
calibration slope and intercept (rule 8).

Each one's status is reset by this rule alone: **Measured** if the 95% cluster interval excludes
0, otherwise **Not detected**. Both the row-bootstrap and the cluster-bootstrap intervals are
reported.

## Correction to the findings register

The register merged in #38 said the D3 roster misdating invalidated F11. That is wrong.
`cs2p.roster_research` builds its own rosters from VRS snapshots published before match day, and
blanks the misdated roster columns. What D3 does affect:

- the grid search over Elo `roster_shrink` in `cs2p.backtest`, which chose 0 using misdated rosters
- `cs2p.bo1_walkforward`

Production uses `roster_shrink = 0`, so its forecasts never used the misdated rosters. The
register is corrected in this pull request.

## Results

Produced by `python -m cs2p.lineups` and `python -m cs2p.data_quality`. The numbers are in
[`data_quality.json`](data_quality.json), with input-file hashes, seed 0 and 10,000 resamples
(2,000 for the model-fit intervals in items 5 and 7). Items marked **added** were not in the
pre-registration and are descriptive only.

### 1. Rosters

| Measure | Value |
|---|---|
| Matches with a dated roster for both sides | 92% of 36,396 |
| Days from match to the first snapshot listing it (10th / 50th / 90th percentile) | 4 / 26 / 135 |
| Gap of at most 21 days | 42% |
| Stored roster (`matches.csv`) differs from the dated one | 41% of 31,694 joined matches |

**Added: rosters public before the match.** The first snapshot after a match was not public at
match time, so a forecast may not use it (rule 9). A forecast may use the team's roster from the
latest snapshot published before match day.

| Measure | Value |
|---|---|
| Team sides with such a roster | 70% of 55,946 |
| Age of that roster (10th / 50th / 90th percentile) | 4 / 16 / 31 days |
| At most 21 days old | 67% |
| Agreement with the Liquipedia event lineup (7,093 compared): 5 / 4 / 3 / at most 2 players in common | 56% / 28% / 12% / 3% |

### 2–3. Event lineups and player identity

- **Team cards:** 41,610 on 3,282 event pages. 2.0% list more than five players and 0.9% fewer
  than five.
- **Series with a lineup for both teams:** **36%** of 21,456. By year: 26% in 2023, 32% in 2024,
  34% in 2025 and 42% in 2026. By tier: S-tier 31%, A-tier 42%, B-tier 35%.
- **Player keys:** 21,425 on Liquipedia. 97% of the 2,980 VRS nicknames appear among them.
- **Ambiguous nicknames:** 547 map to several Liquipedia player pages, for example `ace` maps to
  five.

### 4. Links between sources

- **Rating-history matches linked to a Liquipedia series:** 34% (2025: 34%, 2026: 33%). The rest
  are clustered by ISO week.
- **Agreement:** where the VRS roster from the first snapshot after the match (at most 21 days
  later) can be compared with the Liquipedia lineup (6,190 team sides), the two share 5 players
  79% of the time, 4 players 18%, 3 players 3%, and at most 2 players 0.5%.

### 5. Maps

- **Maps per series:** 1 map 5,471, 2 maps 9,338, 3 maps 6,539. 99.96% of series have round scores.
- **Bo3 dependence** (8,015 series, 458 event clusters): the first-map coefficient is **+0.49**
  (95% CI +0.39 to +0.59), holding the pre-match ensemble log-odds fixed. Winning map 1 goes with
  higher odds of winning map 2 than pre-match strength alone predicts. Treating the maps in a
  series as independent is therefore not supported. A series model built from map odds must
  allow for this dependence.

### 6. Planning numbers

**Pre-registered endpoint:** series log-loss on pairs where both teams are VRS top 32. Holdout is
Sep 1 – Dec 14, 2026.

- **Development window:** 1,355 matches in 128 clusters.
- **Holdout:** 284 matches in 31 clusters.
- **Paired cluster standard error** (Elo against the ensemble): 0.0027 in development.
- **Minimum detectable effect in the holdout: 0.0156 log-loss.**

**Added: alternatives**, using the same stand-in standard error method:

| Endpoint | Holdout | Holdout matches | Detectable effect |
|---|---|---|---|
| Both top 32 | Sep–Dec 2026 | 284 | 0.0156 |
| Both top 32 | Jun–Dec 2026 | 462 | 0.0142 |
| Both top 32 | Mar–Dec 2026 | 704 | 0.0117 |
| All ranked pairs | Sep–Dec 2026 | 2,407 | 0.0068 |
| All ranked pairs | Jun–Dec 2026 | 3,992 | 0.0058 |
| All ranked pairs | Mar–Dec 2026 | 6,426 | 0.0047 |

Every model difference measured so far is under 0.008 (F2). Under rule 6, the pre-registered
top-32 holdout cannot detect an effect of that size. The phase 2 pre-registration must use a
different endpoint or a different holdout. The choice is open; see "Decision needed" below.

### 7. Earlier results with cluster intervals

| | Matches (clusters) | Model | Baseline | Difference | Row CI | Cluster CI | Week-cluster CI | Status |
|---|---|---|---|---|---|---|---|---|
| F1 | 643 (50) | 0.649 | 0.673 | +0.024 | +0.008 to +0.039 | +0.008 to +0.041 | +0.007 to +0.041 | Measured |
| F3 | 296 (30) | 0.665 | 0.681 | +0.015 | −0.006 to +0.036 | −0.004 to +0.034 | −0.007 to +0.035 | Not detected |
| F4 | 704 (67) | 0.649 | 0.662 | +0.013 | +0.001 to +0.025 | +0.001 to +0.024 | +0.002 to +0.023 | Measured |
| F5 | 5,641 (238) | 0.636 | 0.647 | +0.010 | +0.004 to +0.017 | +0.002 to +0.019 | +0.003 to +0.018 | Measured |

**F7**, calibration on lower-tier pairs (5,641 matches): slope **0.91** (95% CI 0.83 to 1.01).
The interval includes 1, so it is **Not detected**. A slope below 1 would mean the forecasts are
too extreme. The earlier row-bootstrap gap measure called this "measured"; the slope test does
not. The intercept is +0.02 (−0.04 to +0.08); it is close to 0 by construction, because neither
side is a home side.

The cluster intervals are only slightly wider than the row intervals. Only about a third of
matches link to an event, and the rest are clustered by week, so within-event dependence may
still be understated.

## Decision needed before phase 2

1. **Endpoint and holdout.** All ranked pairs with a Jun–Dec 2026 holdout (detects 0.0058)
   keeps a sealed holdout with the most power short of giving up most of 2026 for development.
   Top-32 pairs would then be a reported subgroup. The alternative is to keep top 32 and make the
   holdout descriptive only, with the decision resting on the next Major.
2. **Lineup source for the player model.** A forecast may only use rosters public before the
   match. These cover 70% of team sides, and only 56% of them match the event lineup exactly.
   Liquipedia event lineups, which are announced before an event, cover 36% of series. Lineup
   coverage is the main limit on a player model.
