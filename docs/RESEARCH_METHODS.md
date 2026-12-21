# Research methods standard

Every model change and every claim in this project's reports follows these rules. They were
written after the issue #29 analysis (see [FINDINGS.md](FINDINGS.md)), where three mistakes
happened: an analysis was split on the wrong unit, its pre-registered rules contradicted each
other, and a conclusion was worded as an explanation the data could not support.

## 1. Language: report estimates, not explanations

A result is stated as an estimate, its interval, the sample and the window. Nothing more.

- **Allowed:** "Among top-16 pairs the model's log-loss was 0.665 against 0.681 for the VRS
  baseline (difference +0.015, 95% CI −0.006 to +0.036, 296 matches, Mar–Dec 2026). The
  difference is not distinguishable from zero at this sample size."
- **Not allowed:** "bad luck", "unlucky", "a blind spot", "the drop was not ours", "the odds are
  honest". These attribute a cause that no test here measured.
- An interval that includes zero means **not detected at this sample size**. It never means "no
  effect" or "the same". Give the smallest effect the sample could have detected (rule 6).
- A tail probability computed from the model's own odds ("a 12% outcome") assumes the model is
  right. It may be reported only as a consistency check, labelled as such, and never as evidence
  that the model is right.

## 2. Pre-registration

Before any number from a new analysis is computed, a pre-registration is committed. It states:

- the question
- the data and the windows
- the single **primary endpoint** (one metric, on one slice, in one window)
- every comparison and candidate
- the pass bar
- the decision rules, **in priority order**

The rules must be checked in advance to cover every possible outcome exactly once. Round 2 of #29
had two rules that could both fire on the same result; listing rules in priority order prevents
this.

Anything computed afterwards is labelled **post hoc** and cannot change a decision.

## 3. Data splits

- **Development window:** all model building, tuning and candidate selection happens here, using
  walk-forward forecasts. Each forecast uses only data from before the match day.
- **Sealed holdout:** a later window that no new model is scored on until its pre-registration
  is committed and the model is frozen. Each model gets **one** holdout evaluation. A model that
  is changed after seeing holdout results needs a new holdout.
- **Prospective test:** the next Major. Forecasts are logged before each match, as at Singapore,
  and scored afterwards against the pre-registered endpoint.

## 4. Dependence: resample clusters, not rows

Matches are not independent. Teams play each other repeatedly at the same event, and the maps
within a series share the same teams, day and form.

- Intervals use a **cluster bootstrap**:
  - series-level results are resampled by **event**
  - map-level results are resampled by **series**, nested within event
- Comparisons between models are **paired**: both models are scored on the same resampled clusters.
- A row-level bootstrap may be reported next to the cluster bootstrap, never instead of it.

## 5. Baselines

Every model is compared on the same matches with:

- the current production ensemble
- the VRS baseline: Valve points turned into a win chance, with the scale fitted in the
  development window only
- for Pick'em, the seed-order card

The betting market is a further baseline wherever it priced the match.

## 6. Power before results

Each pre-registration reports the **minimum detectable effect** for its primary endpoint: the
difference the planned sample would detect 80% of the time at the 5% level, using the cluster
bootstrap's standard error from the development window. If that effect is larger than anything
plausible, the analysis is either redesigned (more data, a better unit such as maps) or
registered as descriptive only, with no pass or fail.

## 7. Multiple comparisons

- Candidates are compared in the development window first.
- At most three go to the holdout.
- Holdout p-values are adjusted with the **Holm–Bonferroni** method across those candidates.
- The number of candidates tried in development is always reported, including the ones that failed.

## 8. Calibration

Calibration is reported as:

- a reliability table with interval bars
- the calibration slope and intercept: a logistic regression of the outcome on the forecast's
  log-odds, with an interval

The gap between observed and expected log-loss may be shown as a summary, but it is not the test.

## 9. Leakage

Every input carries the time it became known.

- A feature built from a source that is revised later must use the version available before the
  match. Examples: rosters, rankings, lineups.
- Each new feature has a unit test showing that changing a record dated after the match does not
  change the forecast.

## 10. Reproducibility

- Every analysis is a module in `cs2p/`. It writes its results to `research/*.json` and records
  the hashes of its input files and its random seeds.
- A result quoted in any report or document must come from one of these files.
- Negative and null results are kept and reported.
