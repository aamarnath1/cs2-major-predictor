import numpy as np
import pandas as pd

from cs2p.map_model import fit_delta, run_map_elo, series_prob


def test_series_prob_matches_independent_maps_when_delta_is_zero():
    q = 0.6
    assert abs(series_prob(q, 3, 0.0) - (q * q + 2 * q * q * (1 - q))) < 1e-12
    assert series_prob(q, 1, 0.5) == q
    assert abs(series_prob(0.5, 5, 0.3) - 0.5) < 1e-12  # symmetric


def test_strong_momentum_makes_the_first_map_decide_the_series():
    # With map-to-map momentum the first map matters more, so a Bo3 behaves more like a single map.
    assert series_prob(0.6, 3, 0.5) < series_prob(0.6, 3, 0.0)
    assert abs(series_prob(0.6, 3, 20.0) - 0.6) < 1e-3


def maps_frame(rows):
    return pd.DataFrame(rows, columns=["series", "date", "best_of", "k", "w", "l", "series_winner_won", "diff"])


def test_map_elo_uses_only_earlier_days():
    maps = maps_frame([(0, pd.Timestamp("2025-01-01"), 1, 0, "a", "b", True, 5),
                       (1, pd.Timestamp("2025-01-02"), 1, 0, "a", "b", True, 5)])
    q = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]), "a": ["a"] * 3, "b": ["b"] * 3})
    p, n, _ = run_map_elo(maps, 16, False, q)
    assert p[0] == 0.5 and n[0].tolist() == [0, 0]  # same-day map not seen
    assert 0.5 < p[1] < p[2]                        # one map seen, then two
    assert n[2].tolist() == [2, 2]


def test_fit_delta_is_not_biased_by_series_winner_orientation():
    # Independent maps (no momentum): delta should be near 0 when fitted with fair orientation.
    rng = np.random.default_rng(0)
    rows, q_series = [], {}
    for sid in range(6000):
        res = []
        while res.count(True) < 2 and res.count(False) < 2:
            res.append(bool(rng.random() < 0.5))  # True = team "x" wins the map
        x_won = res.count(True) == 2
        w, l = ("x", "y") if x_won else ("y", "x")
        for k, r in enumerate(res):
            rows.append((sid, pd.Timestamp("2025-01-01"), 3, k, w, l, r == x_won, 3))
        q_series[sid] = 0.5
    assert abs(fit_delta(maps_frame(rows), q_series)) < 0.1
