import numpy as np
import pandas as pd

from cs2p.player_model import nick, run_player_elo

FIVE_A = ("a1", "a2", "a3", "a4", "a5")
FIVE_B = ("b1", "b2", "b3", "b4", "b5")


def frame(days, a="ta", b="tb"):
    return pd.DataFrame({"date": pd.to_datetime(days), "a": [a] * len(days), "b": [b] * len(days)})


def test_nick_drops_liquipedia_suffix_and_case():
    assert nick("Snax (Polish player)") == "snax"
    assert nick("ZywOo") == "zywoo"


def test_forecasts_use_only_earlier_days():
    H = frame(["2025-01-01", "2025-01-01", "2025-01-02"])
    run = run_player_elo(H, [FIVE_A] * 3, [FIVE_B] * 3, 16)
    assert run["p"][0] == run["p"][1] == 0.5  # same-day results not yet applied
    assert run["p"][2] > 0.5


def test_future_results_never_change_earlier_forecasts():
    days = [f"2025-01-{d:02d}" for d in range(1, 21)]
    H = frame(days)
    base = run_player_elo(H, [FIVE_A] * 20, [FIVE_B] * 20, 16)["p"]
    flipped = H.copy()
    flipped.loc[10:, ["a", "b"]] = flipped.loc[10:, ["b", "a"]].values  # results from day 11 reversed
    la = [FIVE_A] * 10 + [FIVE_B] * 10
    lb = [FIVE_B] * 10 + [FIVE_A] * 10
    after = run_player_elo(flipped, la, lb, 16)["p"]
    assert np.allclose(base[:10], after[:10])
    assert np.isclose(base[10], 1 - after[10])  # day 11 is forecast from days 1-10 only; its row is reoriented


def test_new_player_starts_at_teammates_mean_and_coverage_needs_experience():
    days = [f"2025-02-{d:02d}" for d in range(1, 13)]
    H = frame(days)
    la = [FIVE_A] * 11 + [("a1", "a2", "a3", "a4", "new")]
    run = run_player_elo(H, la, [FIVE_B] * 12, 16)
    assert not run["covered"][9] and run["covered"][10]  # 10 prior games needed
    assert run["covered"][11]  # four experienced players are enough
    # the newcomer is filled with the teammates' mean, so the team rating matches the prior day's
    assert abs(run["p"][11] - run["p"][10]) < 0.02


def test_missing_lineup_gives_no_forecast():
    H = frame(["2025-03-01"])
    run = run_player_elo(H, [None], [FIVE_B], 16)
    assert np.isnan(run["p"][0]) and not run["covered"][0]


def test_lineup_change_flag_looks_back_60_days():
    H = frame(["2025-01-01", "2025-03-15"])
    run = run_player_elo(H, [FIVE_A, ("a1", "a2", "a3", "a4", "x")], [FIVE_B, FIVE_B], 16)
    assert not run["changed"][0] and run["changed"][1]
