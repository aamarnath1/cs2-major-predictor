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
