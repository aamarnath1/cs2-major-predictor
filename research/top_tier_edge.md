# Why the edge vanishes among top teams (issue #29)

## Pre-registration

Written and committed before any of the numbers below were computed.

### Question

At Singapore the match model scored log-loss 0.640 and 0.655 in Stages 1 and 2, but 0.693 (a
coin flip) in Stage 3 and the playoffs. Is that a pattern at past Majors, and if so, why?

### Data

The past Major Swiss stages in `data/processed/past_major_stages.json`. A stage needs six months
of prior match history, the same rule as the Pick'em replay (`cs2p.replay`), which leaves 11 stages.

- **Top tier:** the last Swiss stage of each Major, where the invited top teams play (Shanghai
  Elimination Stage, Austin, Budapest and Cologne Stage 3). 4 stages, 132 matches.
- **Early stages:** every other stage. 7 stages, 231 matches.
- **Holdout:** Singapore Stage 3 (33 matches) and playoffs (7). These are not used to choose
  anything. They only confirm a result found on the past Majors.

Forecasts copy production: all four raters with the tuned parameters, averaged in log-odds,
ratings built from matches strictly before the stage start, raw series odds for every format.

Caveat: the Elo and Bradley-Terry parameters were tuned on Jul 2025–Feb 2026 matches. That window
contains the Budapest Major, so Budapest is not fully out of sample.

### Part 1: diagnosis

For each slice, report log-loss, the model's own expected log-loss (the average entropy of its
forecasts), and the gap between them, with a 95% bootstrap interval resampled by match. Also
report each of the four raters on its own, and the split by format (Bo1 or Bo3) inside each slice.

How to read it, decided now:

- **Top-tier log-loss is no better than early-stage log-loss, and close to 0.693:** the pattern is
  real at past Majors, not just Singapore.
- **The gap between observed and expected log-loss includes 0:** the model is calibrated, and the
  top-tier matches are simply closer to even. Little is left for any rating model to find, and
  the remedy belongs in card strategy (issues #30, #31), not in the ratings.
- **Observed is clearly above expected (interval above 0):** the model is overconfident among top
  teams. Candidate C6 below then becomes the main test.

### Part 2: candidates

Each candidate changes one thing from production (C0). Scored on the same top-tier matches.

| | Candidate |
|---|---|
| C0 | Production, ratings frozen at the stage start |
| C1 | Event form: rebuild ratings before each match date, so results earlier in the same stage count |
| C2 | Bradley-Terry half-life 90 days (production 180) |
| C3 | Bradley-Terry half-life 60 days |
| C4 | Elo K 36 (production 24), so ratings react faster |
| C5 | Elo inactivity decay 365 days (production off) |
| C6 | Tier temperature: scale top-tier log-odds by a factor fitted only on earlier top-tier stages (walk-forward; the first top-tier stage keeps the factor at 1) |

Map-pool features are not retested here. `cs2p.maps.backtest` already found no gain, and the map
data does not cover enough top-tier matches to test them on this slice alone.

**Pass bar.** A candidate passes only if all of these hold:

1. Top-tier log-loss improves on C0 by at least 0.005.
2. The 95% paired bootstrap interval for that difference, resampled by match, lies entirely below 0.
3. Early-stage log-loss is not worse than C0 by more than 0.003.
4. On the Singapore holdout it is not worse than C0.

Five or more candidates are tested on 132 matches, so one may pass by chance. A pass is therefore
a reason to keep the change for the next Major's pre-event backtest, not to ship it at once.
If nothing passes, the report says plainly that the model cannot separate the top teams any
better than it does now.
