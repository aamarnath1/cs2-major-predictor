# Rebuild and research commands

Everything here runs from the repo root with Python 3.11 or newer. The
[README](../README.md#run-it-yourself) covers the short version.

## Rebuild the forecast

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate`
on macOS or Linux. Then run these commands in order. The first Liquipedia backfill is rate-limited
and can take a while; it caches pages locally. A rebuild uses the latest available source data.

```bash
python -m pip install numpy pandas scipy scikit-learn trueskill requests pillow pytest
git clone --depth 1 https://github.com/ValveSoftware/counter-strike_regional_standings data/raw/vrs
python -m cs2p.ingest_vrs
python -m cs2p.ingest_liquipedia
python -m cs2p.backtest
python -m cs2p.backtest_bt
python -m cs2p.run
python -m pytest -q
```

The forecast updates `web/data.json` and writes tables and any pre-cutoff cards to `outputs/`.
During an event, use `python -m cs2p.watch`. It polls around the listed match times, runs the forecast
once when there is something new, and exits so the result can be checked and published. A new result is
held until reads 15 minutes apart agree, and `python -m cs2p.run` applies the same rule. To regenerate
the research sections of the report, run `python -m cs2p.zoo` and `python -m cs2p.replay` before
the forecast.

The main entry points are [the forecast pipeline](../cs2p/run.py), [the Swiss simulator](../cs2p/swiss.py)
and [the playoff bracket](../cs2p/playoffs.py).

## Research checks

These print JSON and do not publish a forecast.

| Check | Command |
| --- | --- |
| Chronological Major rating and Pick'em benchmark | `python -m cs2p.event_benchmark` |
| Broader Bo1 walk-forward comparison | `python -m cs2p.bo1_walkforward` |
| Roster and low-history sensitivity | `python -m cs2p.roster_research --availability research/vrs_snapshot_publication.json` |
| Bo1 conversion experiment | `python -m cs2p.bo1_experiment` |
| Swiss card strategies (writes `research/card_*.json`) | `python -m cs2p.card_study power`, then `score` |
| Calibration study (writes `research/calibration_*.json`) | `python -m cs2p.calibration power`, then `develop` |
| Prospective calibration test, once, after the next Major | `python -m cs2p.calibration score DATE` |

The roster check uses the Valve revision pinned in the
[publication manifest](../research/vrs_snapshot_publication.json). It tests changes in published
rosters, because the historical data does not reliably record who stood in at a specific match.

The Bo1 experiment compares the current Bo1 conversion with raw and calibrated odds. Use
`--card PATH` to reproduce challenger forecasts from an archived Swiss card, and
`--score-round1 web/data.json` to score them. The [frozen Singapore Round 1
forecasts](../outputs/bo1_singapore_stage1.json) scored log-loss 0.618 raw, 0.617 calibrated and
0.637 converted over the eight matches.

## Auditing a published forecast

See [How to audit a forecast](HISTORY.md#how-to-audit-a-forecast): frozen Pick'em cards,
the append-only match forecast log, market prices and title odds over time all live in
`outputs/`.
