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

## Results

Run with `python -m cs2p.top_tier`; the numbers are in
[`top_tier_edge.json`](top_tier_edge.json). Log-loss: lower is better, and a coin flip scores 0.693.

### The pattern does not hold at past Majors

| Slice | Matches | Log-loss (95% CI) | Model's expected log-loss | Gap (95% CI) | Favourite won |
|---|---|---|---|---|---|
| Top tier, past Majors | 132 | **0.599** (0.542–0.659) | 0.627 | −0.028 (−0.083 to +0.033) | 69% |
| Early stages, past Majors | 231 | 0.657 (0.629–0.685) | 0.666 | −0.009 (−0.036 to +0.018) | 59% |
| Singapore Stage 3 + playoffs | 40 | 0.697 (0.594–0.806) | 0.635 | +0.061 (−0.041 to +0.173) | 63% |

At the four earlier Majors the model did **better** in the top-tier stage than in the early
stages, not worse. Every past top-tier stage beat a coin flip: Shanghai 0.593, Austin 0.629,
Budapest 0.560, Cologne 0.612. Leaving out Budapest, which falls inside the tuning window, does not
change that. Past top-tier stages were also less even than expected: the invited teams usually
beat the qualifiers, so the favourite won 69% of the time.

Under the decision rules above:

- **Is the pattern real at past Majors? No.** Top-tier log-loss was lower than early-stage
  log-loss, and well below 0.693.
- **Is the model miscalibrated among top teams? No.** The gap between observed and expected
  log-loss includes 0 in every slice, Singapore included.

So the model's forecasts were neither overconfident nor uninformative among the top teams.
Singapore's top-tier stages simply went against them.

Each of the four raters alone tells the same story: on past top-tier stages they scored
0.596–0.617, and on early stages 0.653–0.674. By format, past top-tier Bo1s scored 0.609 and Bo3s
0.590.

### How unusual was Singapore? (post hoc)

This check was not pre-registered. If the model's odds were exactly right, how often would 40
matches score at least as badly as 0.697? **12% of the time.** That is unlucky, but not rare. Over
the eleven past stages, one stage was far less likely: Austin Stage 2 (0.771, a 0.4% chance), which
was an early stage. A single bad stage is not evidence of a tier problem.

### Candidates

None passed. Differences are candidate minus production (C0); negative is better.

| | Candidate | Top tier (95% CI) | Early stages | Singapore holdout | Passes |
|---|---|---|---|---|---|
| C1 | Event form: rebuild ratings before each match date | −0.0014 (−0.0049 to +0.0019) | −0.0017 | −0.0036 | No |
| C2 | BT half-life 90 days | +0.0020 (−0.0021 to +0.0060) | +0.0027 | −0.0043 | No |
| C3 | BT half-life 60 days | +0.0041 (−0.0030 to +0.0110) | +0.0052 | −0.0088 | No |
| C4 | Elo K 36 | −0.0003 (−0.0037 to +0.0033) | +0.0011 | −0.0035 | No |
| C5 | Elo inactivity decay 365 days | +0.0033 (−0.0026 to +0.0084) | +0.0025 | −0.0072 | No |
| C6 | Tier temperature | +0.0067 (−0.0120 to +0.0301) | 0 | +0.0209 | No |

C1 is slightly better everywhere, but nowhere near the 0.005 bar. The live refresh already rebuilds
ratings after each round, so production at Singapore already behaved much like C1. The
shorter-memory candidates (C2, C3, C5) help a little on Singapore and hurt on the past Majors,
which looks like fitting one event's noise. C6 sharpens top-tier odds, because past top-tier stages
went well, and that made Singapore worse.

### Round 1 conclusion (superseded by round 2)

The edge did not vanish among top teams in general; it vanished at Singapore, and by an amount
the model's own odds give a 12% chance. No rating change is justified. The rating model stays as
it is for the next Major, and the work moves to how cards are chosen (#30, #31), where Singapore's
real losses were.

## Round 2: pre-registration

Written and committed before any round 2 numbers were computed.

### Why a second round

The first round has five weaknesses, so its conclusion ("bad luck, not a blind spot") is not yet
safe:

1. **It split by stage, not by matchup.** A last Swiss stage mixes the invited top teams with
   qualifiers, so many of its matches are mismatches that are easy to call. A low log-loss there
   says nothing about separating two elite teams.
2. **It had no baseline.** An edge means beating a simple ranking on the same matches. Beating a
   coin flip is not enough.
3. **Samples were small:** 132 and 40 matches, with no check of what effect could be detected.
4. **The 12% check is circular.** It assumes the model's odds are right.
5. **Data gaps.** 57 of the 363 past-Major matches are missing from the rating history (Shanghai,
   Austin and Budapest Stage 1). No result conflicts: no match is recorded with the other winner.

### Data

Every match in the rating history from 2025-01-01 to 2026-12-14, with walk-forward forecasts: the
four raters as in `cs2p.zoo` (online raters use prior days only; Bradley-Terry refits at the
start of each month), averaged in log-odds. This is the production ensemble.

**Tiers**, from each team's Valve (VRS) rank at the latest snapshot before the match:

- **Elite:** both teams in the top 16, the size of a Major's last Swiss stage
- **Mixed:** exactly one team in the top 16
- **Rest:** both teams ranked 17th or lower (only matches where both teams have a VRS rank)

Top 8 and top 32 are reported as a sensitivity check.

**Windows.**

- **Primary:** matches from 2026-03-01, after the rating-parameter tuning window (Jul 2025–Feb
  2026). This window is fully out of sample.
- **Secondary:** the whole 2025–2026 period, which has more matches but overlaps the tuning.

**Baseline:** VRS points turned into a win chance with one logistic scale, fitted on all
2025-01-01 to 2026-02-28 matches with both teams ranked. Caveat: snapshot dates can be earlier
than Valve's publication dates, which slightly favours the baseline.

### Measures, per tier

- log-loss of the model and of the baseline
- **edge** = baseline log-loss minus model log-loss, with a 95% paired bootstrap interval
- the model's expected log-loss and the calibration gap, with a 95% interval
- the share of matches the favourite won

### Decision rules

- **Blind spot confirmed:** in the primary window the elite edge interval includes 0 or lies
  below it, while the rest-tier edge interval lies above 0. The model then does not separate
  elite teams better than the ranking does, and round 1's conclusion is withdrawn.
- **No blind spot:** the elite edge interval lies above 0.
- **Inconclusive:** both intervals include 0, or the elite interval is wider than ±0.02. Report
  the detectable effect and what sample would settle it.
- **Elite overconfidence:** the elite calibration-gap interval lies above 0.

### Candidates on the elite tier

These are scored on the primary window with the same walk-forward forecasts, using the round 1
pass bar. Elite replaces "top tier" and rest replaces "early stages". There is no Singapore
holdout term: Singapore's matches sit inside the window.

| | Candidate |
|---|---|
| R1 | Bradley-Terry half-life 90 days |
| R2 | Bradley-Terry half-life 60 days |
| R3 | Elo K 36 |
| R4 | Elo inactivity decay 365 days |
| R5 | Elite temperature: one log-odds scale for elite matches, fitted on elite matches before 2026-03-01 |
| R6 | Elite VRS blend: average the model and the VRS baseline in log-odds on elite matches only, weight fitted before 2026-03-01 |

R6 is new. If the ranking knows something about elite teams that match results miss, blending it
in only where the model is weak is the direct fix.

## Round 2: results

Run with `python -m cs2p.tier_split`; the numbers are in [`tier_split.json`](tier_split.json).
13,221 matches had both teams ranked by Valve. Edge = VRS baseline log-loss minus model log-loss;
positive means the model is better.

### Primary window (from 2026-03-01, out of sample), top-16 tiers

| Tier | Matches | Model | VRS baseline | Edge (95% CI) | Calibration gap (95% CI) | Favourite won: model / VRS |
|---|---|---|---|---|---|---|
| Elite (both top 16) | 296 | 0.665 | 0.681 | +0.015 (−0.006 to +0.036) | +0.019 (−0.015 to +0.054) | 60% / 56% |
| Mixed | 489 | 0.597 | 0.613 | +0.016 (−0.000 to +0.033) | −0.019 (−0.048 to +0.012) | 70% / 68% |
| Rest (both 17th or lower) | 5,641 | 0.636 | 0.647 | +0.010 (+0.004 to +0.017) | +0.010 (+0.002 to +0.019) | 63% / 62% |

Sensitivity: among top-8 pairs (88 matches) the edge is +0.009 (−0.038 to +0.055). Among top-32
pairs (704 matches) it is +0.013 (+0.001 to +0.025), clearly above 0. Over the whole 2025–26 period
the top-16 elite edge is +0.014 (−0.001 to +0.029) on 727 matches.

### Reading it against the rules

The pre-registered rules conflict here, and that has to be said plainly. By the letter of the
first rule the blind spot is *confirmed*: the elite edge interval includes 0 while the rest-tier
interval lies above 0. But the third rule's width condition also holds: the elite interval is
±0.021, wider than ±0.02, which makes the result *inconclusive*. The rules did not say which wins.

The numbers favour "inconclusive". The elite edge (+0.015) is, if anything, larger than the rest
edge (+0.010). Post hoc (not pre-registered), the difference is +0.005 (−0.017 to +0.027), so
there is no sign that the model is weaker against the ranking among top teams. The interval
includes 0 only because there are few elite matches. Pinning the elite edge to ±0.007 would take
about 2,700 elite matches; there are about 370 a year.

- **Elite overconfidence:** not found. The calibration-gap interval includes 0.
- **Unplanned finding:** the model is slightly overconfident in the *rest* tier (gap +0.010,
  interval above 0). That matters little for Majors, but it belongs in calibration tracking (#35).

### What happened at Singapore

The same split, for the matches played during the Major (top-16 tiers):

| Tier | Matches | Model | VRS baseline | Favourite won: model / VRS |
|---|---|---|---|---|
| Elite | 46 | 0.713 | 0.715 | 59% / 48% |
| Mixed | 26 | 0.622 | 0.576 | 85% / 88% |
| Rest | 165 | 0.586 | 0.610 | 68% / 68% |

The Valve ranking did no better on Singapore's elite matches: its favourite won fewer than half of
them. On exactly Singapore's Stage 3 and playoff matches (40), the model scored 0.694 and the
ranking 0.696; the model's favourite won 63% of them and the ranking's 50%. This answers the round 1 weakness that the 12% check was circular. An independent ranking
failed on the same matches, so the drop was not specific to our model.

### Candidates

None passed. Differences are candidate minus production on the primary window; negative is better.

| | Candidate | Elite (95% CI) | Rest | Passes |
|---|---|---|---|---|
| R1 | BT half-life 90 days | +0.0003 (−0.0025 to +0.0030) | +0.0001 | No |
| R2 | BT half-life 60 days | +0.0001 (−0.0046 to +0.0049) | +0.0003 | No |
| R3 | Elo K 36 | −0.0005 (−0.0022 to +0.0011) | −0.0010 | No |
| R4 | Elo decay 365 days | −0.0017 (−0.0057 to +0.0022) | −0.0005 | No |
| R5 | Elite temperature (slope 1.23, fitted before March) | +0.0063 (−0.0015 to +0.0144) | 0 | No |
| R6 | Elite VRS blend (weight 0.24, fitted before March) | +0.0006 (−0.0046 to +0.0055) | 0 | No |

R5 is worth noting. Before March, elite favourites won often enough that the fit wanted sharper
odds; after March, sharper odds hurt. The elite tier is too small and too changeable to tune on.

## Conclusion (rounds 1 and 2)

1. **No evidence of an elite blind spot, and no proof against one.** Out of sample, the model
   beats the Valve ranking among top-16 pairs by about as much as it does elsewhere (+0.015 against
   +0.010). With about 370 such matches a year, the data cannot show that edge is above 0. That
   would take about seven years of matches at the current rate.
2. **Singapore's top-tier drop was not specific to our model.** The Valve ranking did just as
   badly on the same elite matches.
3. **None of twelve rating changes helped.** Six were tested in each round: shorter memory, faster
   Elo, inactivity decay, temperature, and a VRS blend. Every one landed within noise of
   production or worse.
4. **What would change this:** more elite evidence per match, not more tuning. Scoring each map
   rather than each series roughly doubles the elite sample. Player-level information (rosters,
   form) is a source that neither the current raters nor the Valve ranking use. Both
   are larger projects. Until one of them shows a gain, the ratings stay as they are, and the
   Pick'em work (#30, #31) is where Singapore's losses can be recovered.
