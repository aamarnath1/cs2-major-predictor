# Swiss card strategy (#30, #31)

Follows the [research methods standard](../docs/RESEARCH_METHODS.md).

## Pre-registration

Written and committed before any card in this study was built or scored.

### Questions

1. **#30:** does putting the strongest teams in the advance slots, and other teams in the 3-0 slots,
   clear more Swiss stages than the current card search?
2. **#31:** does falling back to the seed-order card, when our simulated edge over it is small,
   clear more stages than the current search?

A stage is **cleared** with 5 or more correct picks out of 10.

### Data

The replay had 11 past-Major stages. The same 16-team, three-wins-or-three-losses Swiss format was
also used by other events, so this study adds them. The card rules are applied to those events
hypothetically: Valve ran no Pick'em for them.

A stage is included when all of these hold. They were checked on structure only:

- the cached Liquipedia page has a complete Swiss stage: 16 teams, 33 matches, 8/8/8/6/3 by round
- it starts at least 6 months after the match history begins (2023-10-03)
- every team has at least 10 earlier matches in the history
- a seed order exists: the page's own, if Round 1 pairs seed *i* with seed *i+8*; otherwise the teams'
  Valve ranks published before the start, with at most 2 unranked teams placed last

That gives about 30 stages, 11 of them past Majors. **Singapore is excluded**, because its results
suggested both questions. It is reported separately, as descriptive.

Already known: on the 11 Major stages the current search averaged the same number of correct picks
as the seed card (P1). Neither new strategy has been scored on any stage.

### Method

- Ratings and odds use only matches before the stage's start date, as in `cs2p.replay`.
- Each stage starts from its real Round 1 pairings. Later rounds follow the Major's pairing rules,
  although other events may pair differently.
- Cards are chosen on 10,000 simulations (seed 11). Model-side numbers come from a separate
  10,000 (seed 12), so a card is not judged on the simulations that chose it.

### Strategies

- **Current:** `cs2p.pickem.optimise`.
- **A, strong teams advance (#30):** the six teams most likely to advance (any record) take the
  advance slots. Of the rest, the two most likely to go 3-0 take 3-0, then the two most likely to
  go 0-3 take 0-3.
- **B, seed fallback (#31):** the current card, unless its simulated chance of clearing beats the
  seed card's by less than a threshold. Then the seed card. The threshold is the median of that edge
  across the included stages, rounded to a whole percentage point. It uses no results.
- **Seed card:** the baseline (methods rule 5), not a candidate.

That makes 2 candidates.

### Endpoint

- **Primary:** share of stages cleared, candidate minus current, paired by stage.
- **Clusters:** the event. A Major and its qualifiers count as one. Cluster bootstrap, 10,000
  resamples, seed 0, with 97.5% intervals (Bonferroni for 2 candidates).

### Power, computed first

`python -m cs2p.card_study power` uses simulations only and is committed before any real result is
scored. For each candidate it gives the smallest difference in clearing rate that the sample would
detect with 80% power. It treats stages as independent, so the true figure is larger.

### Decision rules, in priority order

1. **Underpowered.** If a candidate's minimum detectable effect is above 10 percentage points, its
   comparison is descriptive only (methods rule 6). It cannot ship from this study.
2. **Ship.** Otherwise it ships if its difference is positive and the 97.5% interval excludes
   zero. If both qualify, the larger difference ships.
3. **Otherwise** the current search stays.

Whatever the result, `cs2p.pickem` will report how the card compares with the seed card in the
simulations, and the site will show it beside the card (#31).

### Secondary measures (descriptive)

- Mean correct picks for each strategy.
- The current card's 3-0 picks: simulated chance against how often they went 3-0, and how often
  they advanced at all.
- Stages cleared against the model's expectation.
- The primary comparison on Majors only and on other events only.
- Singapore: the same strategies on its three frozen forecasts.
