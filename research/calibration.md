# Calibration (#35)

Follows the [research methods standard](../docs/RESEARCH_METHODS.md). It uses the endpoint, windows
and clusters from [phase 2](phase2_maps.md).

## Pre-registration

Written and committed before any number in this file was computed.

### Questions

1. **Live tracking.** Show calibration on the report card while an event runs: a reliability table
   with intervals, and the calibration slope with an interval (methods rule 8).
2. **Can an event's own matches justify recalibrating mid-event?** Estimate, before the next
   Major, how much an event-sized sample can tell us.
3. **Does recalibrating production on its own recent history improve forecasts?** Production's
   slope was 0.84 (0.74 to 0.95) in Jan–May 2026 (F14), so its odds were too extreme there.

### What is already known, and what it rules out

- F14 also reported the slope on the **Jun–Dec 2026 holdout: 0.95 (0.84 to 1.06)**. Any
  recalibration candidate would now be chosen knowing how calibrated production was in that
  window. **The Jun–Dec holdout therefore cannot give a confirmatory test of recalibration.** The
  third holdout slot stays unused.
- At Singapore the direction was the opposite: 50–60% favourites won 74% of 65 matches (S5), so
  the odds looked too cautious there.
- #29 round 2 already tried a temperature and an elite-only slope (F9). Neither passed.

### Endpoint, splits and clusters

- **Primary endpoint:** series log-loss on all VRS-ranked pairs. Improvement = production minus
  candidate; positive means the candidate is better.
- **Development window:** Jan–May 2026. Recalibration fits use only forecasts from earlier dates.
- **Jun 1 – Dec 14, 2026:** descriptive only, for the reason above.
- **Confirmatory test:** prospective, on ranked pairs played from 2026-12-15 to the end of the next
  Major, for a candidate frozen by this file.
- **Clusters:** the Liquipedia event when linked, otherwise the ISO week. Paired cluster bootstrap,
  10,000 resamples, seed 0.

### Recalibration form

A symmetric slope on the forecast's log-odds: `p' = sigmoid(s × logit(p))`, fitted by maximum
likelihood (`cs2p.event_benchmark.fit_slope`). There is no intercept: the match orientation is
arbitrary, so an intercept has no meaning.

### Candidates (development window only)

- **C1, rolling:** on the first day of each month, fit `s` on every production forecast for a ranked pair from the
  previous 180 days, and apply it to that month.
- **C2, fixed:** fit `s` once on all 2025 ranked-pair forecasts and apply it to all of 2026.

That makes 2 candidates. No others will be tried.

### Event-size power (question 2)

This is a simulation, built from the production forecast values in the development window:

- **True slopes:** 0.84, 1.00 and 1.25, covering both directions seen so far.
- **Procedure:** draw `n` matches with outcomes from the true slope, for `n` ∈ {40, 60, 100}. Fit
  `s` on them, then score the fitted `s` against the raw odds on 60 further matches drawn the same
  way. Run 10,000 draws, seed 0.
- **Reported:** the median width of the 95% interval for `s`, and the chance that the fitted `s`
  improves log-loss on the next 60 matches.

### Decision rules, in priority order

1. **Mid-event recalibration rule.** If, at `n` = 40, the chance of improving the next 60 matches
   is below 60% under any of the three true slopes, the rule written into
   [NEXT_MAJOR.md](../docs/NEXT_MAJOR.md) is: **no recalibration from the event's own matches**. The
   live table reports calibration and changes nothing. Otherwise the rule names the smallest `n`
   at which the chance is at least 60% under all three slopes.
2. **Candidate freeze.** A candidate is frozen for the prospective test only if its development
   improvement is positive and its 95% cluster interval excludes zero. If both qualify, the one
   with the larger improvement is frozen. If neither qualifies, production stays unrecalibrated
   and nothing is frozen.
3. **Shipping.** A frozen candidate ships only after the prospective test: improvement positive
   with a 95% cluster interval that excludes zero. It does not ship before the next Major on
   development evidence alone.

### Secondary measures (descriptive)

- The slope fitted by C1 each month.
- Jun–Dec 2026 improvement of each candidate, labelled descriptive.
- Calibration slope and intercept of each candidate in the development window (rule 8).

## Results

Computed 2026-12-21. Files: `calibration_power.json`, `calibration_dev.json`,
`calibration_frozen.json`. Production is unchanged.

### Event-size power (question 2)

| True slope | Matches fitted | Median width of the slope's 95% interval | Improves the next 60 | Mean log-loss change on the next 60 |
|---|---|---|---|---|
| 0.84 | 40 | 1.73 | 36% | −0.0128 |
| 0.84 | 60 | 1.41 | 39% | −0.0077 |
| 0.84 | 100 | 1.08 | 43% | −0.0035 |
| 1.00 | 40 | 1.84 | 33% | −0.0142 |
| 1.00 | 60 | 1.49 | 34% | −0.0095 |
| 1.00 | 100 | 1.15 | 37% | −0.0054 |
| 1.25 | 40 | 2.03 | 41% | −0.0104 |
| 1.25 | 60 | 1.64 | 46% | −0.0055 |
| 1.25 | 100 | 1.26 | 51% | −0.0021 |

Negative means the recalibrated odds scored worse. **Rule 1 applies: no recalibration from an
event's own matches.** No case reached the 60% bar, and the average effect was harmful in all nine.

### Candidates (question 3)

Log-loss improvement over production, with 95% cluster intervals:

| Candidate | Slope | Development, Jan–May 2026 (3,537 matches, 131 clusters) | Jun–Dec 2026, descriptive (3,992 matches, 160 clusters) |
|---|---|---|---|
| C1, rolling | 0.84 to 0.95 by month | +0.0010 (−0.0008 to +0.0028) | +0.0002 (−0.0014 to +0.0017) |
| C2, fixed | 0.911 | +0.0014 (+0.00005 to +0.0026) | +0.0001 (−0.0010 to +0.0011) |

Calibration slope in the development window: production 0.84 (0.74 to 0.95), C1 0.95 (0.83 to 1.08),
C2 0.92 (0.81 to 1.04).

**Rule 2 applies: C2 is frozen** for the prospective test. It does not ship (rule 3).

### Scoring the prospective test

Added 2026-12-23. The match data then stopped at 2026-12-14, so no result from the test window had been
seen. This only spells out the rules above.

- **Command:** `python -m cs2p.calibration score DATE`, where `DATE` is the day of the Grand Final of the next
  Valve-sponsored CS2 Major after Singapore. Both ends of the window are included.
- **One look.** It refuses to run while the window is open, and refuses a second run once
  `research/calibration_prospective.json` exists.
- **Same model.** C2 is compared with production as it was when C2 was frozen. The command refuses to run
  if the rating parameter files differ. It cannot detect a change to the rating code, so it also rescores
  the development window, which should match `calibration_dev.json` closely.
- **Decision:** rule 3. C2 ships only if the improvement is above zero and its 95% cluster interval
  excludes zero. The calibration slopes of production and C2 are secondary.
- **Check:** on the two windows already published, the same function returns exactly the C2 numbers above.

### Limits

- C2's development interval only just excludes zero, and it is not corrected for having tried two
  candidates. The development window was also known to have a slope below 1 (F14) before C2 was
  proposed.
- **The prospective test may not settle it.** With as many clusters as Jun–Dec 2026, the smallest
  gain it would detect with 80% power is about 0.0017, larger than C2's development gain. This was
  calculated after the development results.
- The simulation draws from all ranked pairs and treats matches as independent.

### Correction

The first run passed flipped outcomes to the secondary calibration measure, which reversed the sign
of its slopes. It was fixed and rerun. The candidates' improvements and the decision were not
affected. After the fix, production's slope reproduces F14.
