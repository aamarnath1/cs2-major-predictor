# Plan for the next Major

What we will change before the next CS2 Major, based on the
[Singapore results](HISTORY.md#final-results). Each item has a GitHub issue that tracks it.

Singapore in one line: the match odds beat seeding and the betting market, but only in Stages 1
and 2. Among the top 16 they were no better than a coin flip. The Pick'em cards cleared 1 of 6
challenges, while a card picked purely by seed cleared 4.

## Order of work

The model research comes first because it decides what the cards look like. Operations work can
run in parallel. Every model change must beat the current model on the historical replay
(`python -m cs2p.replay`) and the match benchmarks (`python -m cs2p.event_benchmark`) before it
ships. The test and its pass bar are written down before the test is run.

| # | Change | Area | Must be done | Issue |
|---|---|---|---|---|
| 1 | [Explain why the edge vanishes among top teams](#1-explain-why-the-edge-vanishes-among-top-teams) | Model | Done: no fix found; not provable either way | [#29](https://github.com/aamarnath1/cs2-major-predictor/issues/29) |
| 2 | [Rethink the 3-0 picks](#2-rethink-the-3-0-picks) | Cards | Done: no change, too few stages to tell | [#30](https://github.com/aamarnath1/cs2-major-predictor/issues/30) |
| 3 | [Choose cards against the seed-order card](#3-choose-cards-against-the-seed-order-card) | Cards | Done: comparison built, no fallback | [#31](https://github.com/aamarnath1/cs2-major-predictor/issues/31) |
| 4 | [Optimise each playoff challenge separately](#4-optimise-each-playoff-challenge-separately) | Cards | Done: each challenge counts on its own | [#32](https://github.com/aamarnath1/cs2-major-predictor/issues/32) |
| 5 | [Refresh from the match schedule](#5-refresh-from-the-match-schedule) | Operations | Done: built and replayed. The live task still has to be set up | [#33](https://github.com/aamarnath1/cs2-major-predictor/issues/33) |
| 6 | [Collect expert cards for every stage](#6-collect-expert-cards-for-every-stage) | Operations | Playoff comparison built. Collect cards the day before each lock | [#34](https://github.com/aamarnath1/cs2-major-predictor/issues/34) |
| 7 | [Track calibration during the event](#7-track-calibration-during-the-event) | Report | Done: live table built, rule set. A frozen correction awaits its test | [#35](https://github.com/aamarnath1/cs2-major-predictor/issues/35) |
| 8 | [Keep the market as a check, not an input](#8-keep-the-market-as-a-check-not-an-input) | Policy | Done: policy stated on the model page | [#36](https://github.com/aamarnath1/cs2-major-predictor/issues/36) |

## 1. Explain why the edge vanishes among top teams

**Evidence:** log-loss was 0.640 and 0.655 in Stages 1 and 2, but 0.693 in Stage 3 and the
playoffs, the same as a coin flip. Format is not the explanation: Stage 1–2 Bo3s still scored
0.664.

**Work:** split the historical match backtest by the rating tier of both teams (both top 16, one
top 16, neither) and by format. Then test the candidates on the top-16 slice only:

- a shorter rating half-life (`half_life_days` in `cs2p/bt.py`, `k` and `decay_days` in `cs2p/elo.py`)
- map-pool features for top teams (`cs2p/maps.py` already has a veto model that showed no gain overall)
- event-level form: results earlier in the same event

**Done when:** we know whether past Majors show the same top-tier drop. If one candidate lowers
top-16 log-loss without hurting the rest, it ships. If none does, the report says plainly that the
model cannot separate elite teams.

**Result (done):** see [research/top_tier_edge.md](../research/top_tier_edge.md). Two
pre-registered rounds. Round 1 split past Majors by stage and was superseded, because a stage mixes
mismatches with elite matchups and had no baseline. Round 2 split every 2025–26 match by both teams'
Valve rank and scored the model against the ranking out of sample. Among top-16 pairs the model's
edge is +0.015 log-loss (−0.006 to +0.036): about the same as elsewhere, but not provably above 0
with about 370 such matches a year. On Singapore's Stage 3 and playoffs the ranking scored 0.696 to the model's 0.694.
None of twelve rating changes passed. No rating change for the next Major. The ways to learn more
are map-level scoring (more elite evidence per match) and player-level data, both larger projects.

## 2. Rethink the 3-0 picks

**Evidence:** our 3-0 picks went 0 of 6, yet five of those six teams still advanced. Those picks
would have scored in the advance slots.

**Work:** in the historical replay, compare the current search with a rule that puts the
strongest teams in the advance slots and takes higher-variance teams for 3-0. Measure the pass
rate (5+ correct), not the average number correct.

**Done when:** the replay across past Majors shows whether the rule raises the pass rate. If it
does, add it to the search in `cs2p/pickem.py`.

**Result (done):** the replay now covers 32 Swiss stages. The rule cleared 13 and the current search
15, but the sample could only detect a 32-point difference, so nothing changes. In those stages 20
of our 64 3-0 picks went 3-0, against 20.9 expected. See
[research/card_strategy.md](../research/card_strategy.md).

## 3. Choose cards against the seed-order card

**Evidence:** the seed-order card cleared 4 challenges to our 1. The historical replay had already
shown the ensemble tying seed picks (4.36 correct per stage each).

**Work:** in the same simulations, report how often our card beats the seed-order card and by
how much. If the edge is below a threshold set in advance, move the card toward seed picks.
Both numbers appear on the report next to the card.

**Done when:** `cs2p/pickem.py` returns the head-to-head win rate against the seed card, the card
falls back toward seeds when that rate is too low, and the report shows both numbers.

**Result (done, without the fallback):** `head_to_head` in `cs2p/pickem.py` gives both numbers. They
are saved with each locked card and shown beside it. Falling back to seeds when our edge was under
9 points cleared 14 of 32 stages against 15, so the fallback was not added. See
[research/card_strategy.md](../research/card_strategy.md).

## 4. Optimise each playoff challenge separately

**Evidence:** Valve scores the playoffs as three separate challenges (2+ quarter-finals right,
1+ semi-final, the champion). The search in `cs2p/playoffs.py` (`optimise_bracket`) maximised the
chance of clearing all three at once.

**Work:** change the objective to the expected number of challenges cleared, and replace
`p_playoff_challenges` in `web/data.json` with the chance of clearing each one.

**Done when:** the playoff card is chosen per challenge, and the report and the link preview
(`cs2p/og_image.py`) show the three chances.

**Result (done):** the search now maximises the expected number of challenges cleared, because that is
how Valve scores the card. The gain is small. Over 500 random eight-team brackets built from our
Singapore odds, the card changed in 22% of them, and the average gain was 0.003 challenges (0.013
where the card changed). Rebuilt from the odds at the Singapore lock, the new card would have cleared
0 challenges and the old search 2; the card we locked cleared 1. The simulated odds barely separate
these cards (1.72 challenges expected against 1.71), so one event says little about the objective.
Numbers: [research/playoff_objective.json](../research/playoff_objective.json), from
`python -m cs2p.playoff_objective`.

## 5. Refresh from the match schedule

**Evidence:** the fixed refresh clock missed all of Stage 1 Round 2 (8 matches never logged).
One refresh logged six pairings that never happened, because our parser counted a live score as a
result. That is fixed. In the Singapore page history, two wrong winners then remain, for 12 minutes
and for 39 seconds.

**Work:** read the scheduled match times and poll shortly after each expected match end.
Accept a new result only once two reads agree. A gap of a few minutes would miss the 12-minute error,
so choose the gap from the page history. Main code: `cs2p/live.py`
(`fetch_state`) and the scheduled task that runs `python -m cs2p.run`.

**Done when:** a dry run over the Singapore schedule logs every match before the next round
starts, and a test shows that a single conflicting read is held back.

**Result (done):** `python -m cs2p.watch` polls every 5 minutes while a match is on or a result is
waiting, and otherwise sleeps until the next listed start (an hour at most). It runs the forecast once
when something is new, then exits. A new result is held until reads 15 minutes apart agree.

`python -m cs2p.watch_replay` runs this code against every revision of the Singapore pages:

| Minutes between agreeing reads | Wrong results accepted | Logged before start, 5 / 10 / 20 min refresh |
|---|---|---|
| 0 | 2 | 106 / 106 / 106 of 106 |
| 5 | 1 | 106 / 106 / 106 |
| 10 | 0 | 106 / 106 / 104 |
| **15 (used)** | **0** | **106 / 106 / 104** |
| 30 | 0 | 106 / 104 / 104 |

The 15-minute gap was chosen on these same pages, so the replay describes Singapore and is not an
independent test. The tightest match was logged 15 minutes before its start with a 5-minute refresh and
5 minutes before with a 10-minute one, so keep the time from result to published forecast under 10
minutes. Skip `cs2p.ingest_liquipedia` between rounds: Major results reach the ratings without it.

**Before Stage 1:** point `cs2p/live.py` at the new event's pages, and have the scheduled task run
`cs2p.watch`, publish, and start it again until the day's matches are over.

## 6. Collect expert cards for every stage

**Evidence:** Stage 3 had no expert cards to compare against, and the playoff card had no seed or
expert comparison until the event ended.

**Work:** gather published cards into `research/pundits.json` the day before each cutoff. Give the
playoff card the same seed-order and expert comparison as the Swiss stages from the start.

**Done when:** every stage, the playoffs included, shows the expert comparison before it locks.

**Result (page built, collection still to do):** the Playoffs tab now shows our card beside the
seed-order card and any expert cards, from the moment the bracket is set. All are scored on the same
simulations. The Swiss stages already had this.

**The day before each lock:** add complete cards to `stages` in `research/pundits.json`, under `"1"`,
`"2"`, `"3"` or `"P"`, with `source`, `via`, `url`, `published` and `picks`. Playoff `picks` is a list of
seven teams: the winners of quarter-finals 1–4 and semi-finals 1–2, then the champion. The quarter-finals are
seeds 1 v 8, 4 v 5, 2 v 7 and 3 v 6, in that order. Copy only full cards read on the linked page, and
never fill in a missing pick. Then run `python -m pytest -q tests/test_pundits.py`, which checks the
format, the team names and that each card was published by the day of the lock, and `python -m cs2p.run`.

## 7. Track calibration during the event

**Evidence:** favourites at 50–60% won 74% of 65 matches, while those at 60–70% won only 45%
of 20. We only saw this after the event.

**Result:** the report card now shows favourite win rates by odds range, with 95% intervals, and
the calibration slope. It appears once 10 logged matches have results. See
[research/calibration.md](../research/calibration.md).

**Rule for the next Major: no recalibration from the event's own matches.** The table reports
calibration and changes nothing. In simulations, a slope fitted on 40 event matches improved the
next 60 forecasts in only 33% to 41% of runs. At 100 matches it was 37% to 51%.

**Still open:** a fixed slope of 0.911, fitted on 2025, is frozen in
`research/calibration_frozen.json`. It ships only if it improves log-loss on ranked matches from
2026-12-15 to the end of the next Major, with a 95% interval above zero. So it cannot be used at
the next Major itself. The day after the Grand Final, refresh the match data and run
`python -m cs2p.calibration score DATE` with the date of the final. It runs only once.

**Done when:** the report card shows calibration as results arrive, and the recalibration rule is
in this file before Stage 1. Both are met.

## 8. Keep the market as a check, not an input

**Evidence:** over 78 matches with a final pre-match price, the market scored 0.661 to our 0.645.
A 75/25 blend scored 0.645, no better than the model alone.

**Work:** keep showing Polymarket prices beside our odds (`cs2p/market.py`). Blending is
reconsidered only through a test registered before the event and scored over the whole event.

**Done when:** no change to the model; the policy is stated on the model page.

**Result (done):** the policy is on the model page, under the model's assumptions. The model is unchanged.
