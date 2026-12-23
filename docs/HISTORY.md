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
| 2026-12-07 | #24 | This history and audit log. |
| 2026-12-21 | #25 | Final write-up below; the report card reads as final and scores the playoff card; refresh schedule turned off. |
| 2026-12-21 | #26 | Final-state link preview (champion and final scorecard), closing copy on the report and model page, result line in the README. |
| 2026-12-21 | #27 | Full-site audit: playoff Pick'em scored as Valve's three challenges; corrected the Bo1/Bo3 split (Stage 3 was all Bo3); odds-history axis capped at 100%; team names open their card from the keyboard. |
| 2026-12-21 | #28 | Display nits: finished stages list teams by final record; the experts panel shows each team's result instead of 0%/100% odds; team names in match results, the report-card table, the bracket picks and the chatter table open their card. |
| 2026-12-21 | #37 | Report-first layout: once the event is over the homepage leads with the report card (now with a by-stage table) and a takeaways section; README rewritten as a front door; rebuild commands moved to `docs/REPRODUCE.md`; next-Major plan in `docs/NEXT_MAJOR.md`, tracked as issues #29–#36. |
| 2026-12-21 | #38 | Issue #29, two pre-registered rounds. Round 1 (by Major stage) was superseded: it split by stage, had no baseline and was underpowered. Round 2 (13,221 ranked matches, out-of-sample window): among top-16 pairs the model beats the Valve ranking by +0.015 log-loss (−0.006 to +0.036), about as much as elsewhere, but not distinguishable from zero; on Singapore's Stage 3 and playoffs the ranking scored 0.696 to the model's 0.694. None of twelve rating changes passed. `cs2p/top_tier.py`, `cs2p/tier_split.py`, `research/top_tier_edge.md`. |
| 2026-12-21 | #39 | Phase 1 of the map and player plan (descriptive). It adds correctly dated VRS rosters, Liquipedia event lineups and a data-quality report. Main results: maps in a series are not independent; lineup coverage is the main limit on a player model; the pre-registered top-32 holdout could only detect effects of 0.016 log-loss or more. Earlier intervals were recomputed with a cluster bootstrap: F1, F4 and F5 measured; F3 and F7 not detected. |
| 2026-12-21 | #40 | Phase 2, map-level model, pre-registered. Map Elo with round margins, blended with production, improved validation log-loss by +0.0033 but only +0.0006 (−0.0026 to +0.0039) on the sealed Jun–Dec 2026 holdout. Not detected; not shipped. One of three holdout slots used. |
| 2026-12-21 | #41 | Phase 3, player-level model, pre-registered. Player Elo from forecast-time lineups, blended with production, improved validation log-loss by +0.0020 but only +0.0002 (−0.0009 to +0.0012) on the sealed holdout. Not detected; not shipped. A three-way blend put zero weight on players, which made it identical to phase 2's M3, so it was not re-tested. Neither map nor player evidence produced a detectable gain; production is unchanged. |
| 2026-12-22 | #42 | Calibration (#35), pre-registered. The report card shows calibration live. Rule set: no recalibration from an event's own matches, because in simulations a 40-match fit improved the next 60 forecasts in at most 41% of runs. A fixed slope of 0.911 gained +0.0014 (+0.00005 to +0.0026) in development and is frozen for a prospective test. Production is unchanged. |
| 2026-12-22 | #43 | Card strategy (#30, #31), pre-registered. The replay grew from 11 Major stages to 32 Swiss stages. Putting the strongest teams in the advance slots cleared 13, a seed fallback 14, the current search 15 and the seed card 14. The sample is too small to separate them, so the search is unchanged. The site will show how each card compares with the seed card. |
| 2026-12-23 | #44 | Playoff card (#32). The search maximises the expected number of challenges cleared, and the report and link preview show the chance of clearing each one. |
| 2026-12-23 | #45 | Bug fix: live scores are no longer read as results (see the operations log). |
| 2026-12-23 | #46 | The model page states the betting-market policy (#36). |
| 2026-12-23 | #47 | Refresh from the match schedule (#33): `cs2p.watch`, and new results held until reads 15 minutes apart agree. |
| 2026-12-23 | #48 | The Playoffs tab compares our card with the seed-order card and published expert cards from the moment the bracket is set (#34). |
| 2026-12-23 | #49 | Scoring command for the frozen calibration test, written before any match in its window was seen. Production is unchanged. |
| 2026-12-23 | #50 | The report opens with the result, uses plainer words and gains a “Ready for the next Major” section that replays the new tools on Singapore's data. The market comparison on the site now uses the 78 matches with a final price, like the write-up. |

## Operations log

- **Refresh schedule** (Claude desktop scheduled task `cs2-major-live-refresh`, runs only on a clean
  `main`): twice daily from Nov 24; hourly during match hours from Nov 25 (whole Swiss rounds were
  being missed); every 5 hours in December. The last refresh ran at 2026-12-15 03:15 UTC, after the
  Grand Final, and the task was turned off on 2026-12-21. `web/data.json` at that commit is the
  final snapshot.
- **Gaps:** Stage 1 Round 2 (8 matches) was played between two refreshes and was never logged.
- **Live scores read as results (our bug, found and fixed 2026-12-23).** On 2026-11-29 at 13:13 UTC one
  refresh logged six Stage 2 Round 4 pairings that never happened. We first blamed Liquipedia. The page
  history shows it was correct: Imperial led PARIVISION 7–5 at half-time of map 3, the match was not
  marked finished, and `parse_matches` counted the running score as a map win. Replaying all 800 page
  revisions, this misread 16 matches at some point, for up to 66 minutes. Four published refreshes
  showed a wrong winner (Eternal Fire–Liquid, Imperial–MIBR, Imperial–PARIVISION, FURIA–Natus Vincere).
  The six pairings are the only forecasts logged from those four, and they were never scored.
  Unfinished maps no longer count. Two of the 16 still read wrong for a while (12 minutes and 39
  seconds) because the page itself was wrong; #33 covers those.

## Final results

FURIA won the Major, beating Natus Vincere in the Grand Final on Dec 13. Before the event the
model had them fourth at 12.5% (Vitality 23.9%, Spirit 20.7%, MOUZ 17.5%). When the playoff card
locked, FURIA were third at 15.5%, behind Vitality (31.2%) and Spirit (20.1%). Vitality then lost their
quarter-final to The One, a match we gave them 75% to win.

### Pick'em cards

| Card | Ours | Seed-order card | Expert median | Our pass chance when it locked | Expected correct |
|---|---|---|---|---|---|
| Stage 1 | 2/10 | 4/10 | 3/10 (9 cards) | 27% | 3.65 |
| Stage 2 | 4/10 | **5/10** | 4.5/10 (10 cards) | 20% | 3.30 |
| Stage 3 | 2/10 | 2/10 | – | 33% | 3.89 |
| Playoffs | 2/7 (1 of 3 challenges) | **6/7 (3 of 3)** | – | 28% (all three) | 3.39 |

Valve scores six challenges here: one per Swiss stage (5 of 10 right) and three in the playoffs
(2+ quarter-finals, 1+ semi-final, the champion). Our cards cleared one, the playoff
quarter-finals. The seed-order card cleared four: Stage 2 and all three playoff challenges, where
it simply backs the higher seed in every match. We expected about 14.2 correct picks in total and
got 10. Going by our own odds, missing all three Swiss challenges was about a 39% outcome
(0.73 × 0.80 × 0.67). That figure assumes our odds were right, so it is a consistency check, not
evidence about whether the cards were mispriced.

The 3-0 slot did the most damage: 0 of 6. Five of those six teams still advanced (Liquid 3-1,
100 Thieves 3-2, Natus Vincere 3-2, Vitality 3-1, Spirit 3-2); only The MongolZ went out. The
teams that did go 3-0 were Ninjas in Pyjamas and FlyQuest, FUT and G2, then FURIA and FUT.

### Match forecasts

98 of the 106 matches were logged before play. The other 8 were Stage 1 Round 2, played between
two refreshes.

| Measure | Result |
|---|---|
| Favourite won | 67 of 98 (68%); our odds expected 58.1 |
| Log-loss / Brier | 0.667 / 0.237 (a coin flip scores 0.693 / 0.250) |
| Swiss, model favourite vs seed favourite | 62 vs 57 of 91; where the two disagreed (23 matches), the model was right 14 times |
| Polymarket, 78 matches with a final pre-start price | ours 0.645, market 0.661; where the two disagreed on the favourite (11), we were right 8 times |
| By stage, favourite won | Stage 1 68%, Stage 2 76%, Stage 3 61%, playoffs 71% |
| By stage, log-loss | Stage 1 0.640, Stage 2 0.655, Stage 3 0.693, playoffs 0.693 |
| By format, log-loss | Stages 1–2: Bo1 0.636 (32), Bo3 0.664 (26). Stage 3, all Bo3: 0.693 (33). Playoffs: 0.693 (7) |

The report page counts 83 priced matches (0.650 vs 0.668) because it also uses prices that were
not marked final; the 78-match figure above is the stricter one.

Calibration was noisy rather than one-sided. Favourites at 50–60% won 74% of 65 matches, but at
60–70% they won only 45% of 20. Sharpening every forecast after the fact made log-loss worse
(×1.25 in log-odds: 0.669), so the high favourite count does not mean the model was simply too
cautious. Blending in the market price did not help either: 75% model / 25% market scored 0.645,
the same as the model alone.

### What we learned

- **The match model worked, but only below the top tier.** Overall it beat seeds and beat the
  betting market on the matches both priced, with a small edge in line with the pre-event
  backtest (0.649 on 635 historical matches). That edge came from Stages 1 and 2. In Stage 3 and
  the playoffs, where the field was the top 16, log-loss was 0.693: no better than a coin flip.
  A follow-up ([#29](../research/top_tier_edge.md)) scored the same 40 matches with the Valve
  ranking: 0.696. Among pairs of top-16 teams in 2026 the model's edge over the ranking was +0.015
  (−0.006 to +0.036, 296 matches), not distinguishable from zero at that sample size, and none of
  twelve rating changes passed their pre-registered bar.
- **Good match odds did not make good Pick'em cards.** A card scores only exact finishes, so a
  small edge per match buys very little. The historical replay had already shown the ensemble
  tying seed picks (4.36 per stage each over 11 stages); Singapore was consistent with that.
- **The format is not the main problem; the field is.** In Stages 1 and 2, Bo3 forecasts (0.664)
  were a little worse than Bo1 (0.636) but still well ahead of a coin flip. Stage 3 was all Bo3
  among the strongest teams and scored 0.693. With 26 and 33 matches this may be noise; the
  ranking scored 0.696 on the same matches (#29, above).
- **Roster news cut both ways.** Five teams played with stand-ins. FUT went 3-0 twice with one;
  Vitality (apEX in for jL) went 3-1 in Stage 3 and then lost their quarter-final. That supports
  leaving roster flags out of the odds until a backtest shows a gain.
- **Operations mattered more than expected.** A fixed refresh schedule missed a whole Swiss round,
  and our parser once took a live score for a result, which logged six pairings that never happened. The frozen cards,
  append-only forecast log and pre-cutoff checks held up throughout.

### What to change for the next Major

These are scoped, put in order and tracked as issues #29–#36 in [NEXT_MAJOR.md](NEXT_MAJOR.md).

1. **Choose the card against the seed-order card, not alone.** Our search maximises the chance of
   5+ correct. Next time, also report how often our card beats the seed-order card in the same
   simulations, and fall back toward seed picks when the edge is small.
2. **Rethink the 3-0 picks.** Backtest whether putting the strongest teams in the advance slots
   and taking riskier 3-0 picks raises the pass rate across past Majors.
3. **Find out why the edge disappears among the top teams.** Backtest past Majors split by stage
   and by format, to confirm whether the raters tell elite teams apart worse than the rest.
   Candidates: shorter rating half-life, map-pool features for top teams, and event-level form.
4. **Track calibration while the event runs.** Show the reliability buckets on the report card,
   and set a rule in advance for when a recalibration may ship mid-event.
5. **Optimise the playoff card per challenge.** The search maximises the chance of clearing all
   three playoff challenges at once, but Valve scores them separately. Maximise the expected number
   of challenges cleared instead.
6. **Refresh from the match schedule.** Poll shortly after each scheduled match end instead of on
   a fixed clock, and only accept a new result once two reads agree.
7. **Collect expert cards for every stage.** Stage 3 had none. Gather them the day before each
   cutoff, and give the playoff card its own seed-order and expert comparison from the start.
8. **Keep the market as a check, not an input,** unless a pre-registered test shows that blending
   helps over a whole event.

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
