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
