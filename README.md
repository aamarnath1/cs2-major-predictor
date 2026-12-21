# CS2 Major Predictor

How would you fill out a Pick'em card if you could play the Major thousands of times? This project
rates every team from public match results, plays the whole tournament out 5,000 times, and turns
that into title odds and a Pick'em card. It ran live through the PGL Singapore Major 2026
(Nov 24 – Dec 13).

**[Read the final report](https://aamarnath1.github.io/cs2-major-predictor/)** ·
[How the model works](https://aamarnath1.github.io/cs2-major-predictor/model.html) ·
[Full write-up](docs/HISTORY.md#final-results) ·
[Plan for the next Major](docs/NEXT_MAJOR.md)

## How Singapore went

FURIA won the Major, beating Natus Vincere in the final. The model had them fourth before the
event, at 12.5%.

- **The match odds held up.** The favourite won 67 of the 98 matches logged before play.
  Log-loss was 0.667; a coin flip scores 0.693. On the 78 matches with a final Polymarket price,
  we scored 0.645 to the market's 0.661.
- **Stage 3 and the playoffs went against the odds.** Stages 1 and 2 scored 0.640 and 0.655, but
  Stage 3 and the playoffs scored 0.693, the same as a coin flip. The Valve ranking did just as
  badly on those top-team matches, so the drop was not specific to our model. Across 2025–26 the
  model beats the ranking among top-16 teams by about as much as elsewhere, but there are too few
  such matches to prove it ([analysis](research/top_tier_edge.md)).
- **The Pick'em cards missed.** Valve scores six challenges: one per Swiss stage and three in the
  playoffs. Our cards cleared one. A card picked purely by seed cleared four. Every Swiss pick
  needs an exact finish, so a small edge per match buys very little.

The [write-up](docs/HISTORY.md#final-results) has the full numbers. The
[next-Major plan](docs/NEXT_MAJOR.md) turns them into eight changes, each tracked as an issue.

## How it works

```mermaid
flowchart TD
    V["Valve VRS<br/>Match history and ranking snapshots"]
    L["Liquipedia<br/>Extra match history, past Majors and live results"]
    R["Valve and PGL rules<br/>Seeds, pairings and match formats"]
    H["Historical results<br/>Normalize team names and combine coverage"]
    M["Team ratings<br/>Elo · Glicko-2 · TrueSkill · Bradley-Terry"]
    P["Matchup probabilities<br/>Average the four models in log-odds"]
    S["Tournament simulation<br/>Play out Swiss and the playoff bracket"]
    C["Pick'em search<br/>Find cards likely to clear the challenges"]
    E["Evaluation<br/>Walk-forward match tests and historical Pick'em replay"]
    W["Static report<br/>Python exports JSON for GitHub Pages"]

    V --> H
    L --> H
    H --> M --> P --> S --> C --> W
    R --> S
    L -->|"Replay completed results"| S
    P --> E
    L --> E
    E --> W
```

[Valve's VRS repository](https://github.com/ValveSoftware/counter-strike_regional_standings)
supplies the core match history and the ranking baseline.
[Liquipedia](https://liquipedia.net/counterstrike/PGL/2026/Singapore) fills gaps in that history
and supplied live results. The simulator follows
[Valve's Major rules](https://github.com/ValveSoftware/counter-strike_rules_and_regs/blob/main/major-supplemental-rulebook.md)
and [PGL's Singapore format](https://www.pglesports.com/cs2/pgl-major-singapore-2026/).

Every Pick'em card was saved before its stage locked and never changed afterwards. Every match
forecast was logged before the match. [Polymarket](https://polymarket.com) prices and roster news
are shown beside the odds but do not change them: in testing, neither improved the forecasts.

## Run it yourself

Serve the final report from a clone, then open <http://127.0.0.1:8600>.

```bash
git clone https://github.com/aamarnath1/cs2-major-predictor.git
cd cs2-major-predictor
python -m http.server 8600 --bind 127.0.0.1 --directory web
```

To rebuild the forecast from source data or run the research checks, see
[docs/REPRODUCE.md](docs/REPRODUCE.md).

## What's in the repo

| Path | Contents |
| --- | --- |
| [`cs2p/`](cs2p) | Python package: data ingestion, ratings, simulation, Pick'em search, evaluation |
| [`web/`](web) | The static report: `index.html`, `model.html` and the `data.json` they read |
| [`outputs/`](outputs) | Frozen Pick'em cards, the match forecast log, market prices and title odds over time |
| [`research/`](research) | Expert cards, roster news and the pinned VRS snapshot |
| [`docs/`](docs) | [History and audit log](docs/HISTORY.md), [next-Major plan](docs/NEXT_MAJOR.md), [rebuild commands](docs/REPRODUCE.md) |
| [`tests/`](tests) | `pytest` suite, run in CI on every pull request |
