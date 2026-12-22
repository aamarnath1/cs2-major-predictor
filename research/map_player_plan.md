# Plan: map-level scoring and player-level ratings

Status: **complete (2026-12-21).** Neither candidate that reached the holdout passed: phase 2's M3 scored +0.0006 (−0.0026 to +0.0039) and phase 3's P2 +0.0002 (−0.0009 to +0.0012); see [phase 3](phase3_players.md#outcome-of-the-map-and-player-plan). Originally: plan only. Every phase below gets its own pre-registration before any numbers are
computed. All of it follows the [research methods standard](../docs/RESEARCH_METHODS.md) and
builds on the [findings register](../docs/FINDINGS.md).

## Why these two

The current raters learn from one result per series, and they treat a team name as one entity
even when its players change. The work so far points at both limits:

- **Too little evidence for top-team matchups.** Out of sample, the top-16 edge over VRS
  (F3: +0.015, −0.006 to +0.036, 296 matches) cannot be separated from zero. About 2,700 such
  matches would be needed, and there are about 370 a year. Learning from maps, and from round
  scores within maps, gets more evidence out of every series.
- **No usable roster information.** Roster adjustment never helped (F11), but the roster data
  was misdated (D3). Five teams played with stand-ins at Singapore, and the current raters cannot
  use that.

Neither idea is guaranteed to help. F10 already found that map-pool offsets did not.

## Data available (audited 2026-12-21)

| Source | Content | Coverage | Limits |
|---|---|---|---|
| Liquipedia results (`matches_liquipedia.csv`) | 21,456 series with map names and round scores, such as `Ancient:13-6` | 44,207 maps, Oct 2023 – Dec 2026; S-tier 2,650 series | Coverage of each tier is set by Liquipedia |
| Liquipedia event pages (cached in `data/raw/liquipedia/pages`) | `{{TeamCard}}` lineup for each event: p1–p5, coach, substitutes, dated roster notes | about 73% of 5,469 cached pages | Per event, not per match. Mid-event stand-ins only appear in the notes |
| VRS detail pages | 5-player active roster for each team in each snapshot | 48 snapshots, Aug 2024 – Nov 2026, every 2–3 weeks | Shows the roster at the snapshot date, not the match date (D3, D4) |
| Valve per-match lineup sample | true lineup for each match, with player IDs | Aug 2022 – Aug 2023 only | Outside our window (D5) |

Not used: HLTV player statistics (ratings, ADR and similar). HLTV's terms do not allow scraping,
and there is no licensed feed. The player model therefore uses **who played**, not how well each
player performed individually.

## Splits for this work

- **Development:** walk-forward forecasts for matches from 2025-01-01 to 2026-08-31. All building,
  tuning and candidate selection happens here.
- **Sealed holdout:** matches from 2026-09-01 to 2026-12-14, Singapore included. Each frozen model
  is scored here once. Team-level baseline results in this window were already seen in #29; the
  new map and player models have not been.
- **Prospective test:** the next Major, with forecasts logged before each match.

**Primary endpoint for every phase** (revised 2026-12-21, before any phase 2 number was computed):
series log-loss on all VRS-ranked pairs, against the production ensemble, with a paired cluster
bootstrap. Development runs 2025-01-01 to 2026-05-31; the sealed holdout is 2026-06-01 to
2026-12-14. The original choice, top-32 pairs with a Sep–Dec holdout, could only detect effects of
0.016 log-loss ([phase 1](phase1_data.md)), so top-32 pairs are now a reported subgroup.

## Phase 1: data foundation (descriptive, no model claims)

1. **Correctly dated rosters.** Give each match the roster from the earliest VRS snapshot after it,
   with the gap in days, in a new column. The old column stays, so earlier results stay
   reproducible. Add a leakage test.
2. **Event lineups.** Parse `{{TeamCard}}` blocks into a lineup table: event, dates, team,
   players, substitutes. Link each series to its event lineup.
3. **Player identity.** Build an alias table from Liquipedia page links and VRS nicknames, and
   report name collisions.
4. **Data quality report** (`research/data_quality.json`):
   - lineup coverage by year and tier
   - agreement between the Liquipedia and VRS lineups for the same match
   - share of series with map and round data
   - correlation between map outcomes within a series, which tests whether maps can be treated
     as independent
   - the cluster-bootstrap standard error and minimum detectable effect for the primary endpoint
5. **Redo the main earlier results under the standard:** F1, F3–F5 and F7 with cluster intervals
   and calibration slope and intercept, and F11 with correctly dated rosters.

## Phase 2: map-level model

Candidates. Each is scored in development against production, and at most three reach the holdout.

- **M1:** rate teams from map wins rather than series wins, then build series odds from map odds
  (Bo1 is one map; Bo3 is two of three, with the within-series correlation from phase 1).
- **M2:** M1 with a margin term: the round difference moves the rating, with diminishing returns.
- **M3:** M2 plus the four current raters in log-odds, with weights fitted in development.

Secondary endpoint: map log-loss, with the bootstrap clustered by series.

## Phase 3: player-level model

Candidates are chosen the same way.

- **P1:** player ratings. A team's strength is the average of its five players' ratings. A win or
  loss updates each player. New players start from a prior.
  - Lineups come from the event TeamCard where one exists.
  - Otherwise they come from the correctly dated VRS roster, but only if the snapshot is at most 21
    days after the match.
  - Otherwise the team rating is used.
- **P2:** P1 combined with the team-level ensemble in log-odds.
- **P3:** P2 with M2's map-level evidence.

Pre-registered subgroup: matches where either team changed at least one player in the previous
60 days, which is where player ratings should matter most. Reported alongside the primary
endpoint; it is never the deciding test.

## Phase 4: holdout and decision

- Frozen candidates (three at most across phases 2 and 3) are scored once on the sealed holdout.
- Holm–Bonferroni correction across them.
- A candidate goes into production only if it passes its pre-registered bar there.
- Whatever ships is then registered for the prospective test at the next Major.

## Deliverables

Each phase is one pull request. It contains the pre-registration commit, the module in `cs2p/`
with tests, a JSON file in `research/`, the results appended to its markdown file, and updated
rows in `FINDINGS.md`.
