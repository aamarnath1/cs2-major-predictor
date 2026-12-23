import numpy as np
import pandas as pd
import pytest

from cs2p import calibration
from cs2p.calibration import apply_monthly, batch_slope, rolling_slopes
from cs2p.event_benchmark import fit_slope
from cs2p.zoo import logit, sig


def _data(n=400, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.Series(pd.date_range("2025-07-01", periods=n, freq="D"))
    return dates, rng.normal(0, 1, n)


def test_rolling_slope_ignores_rows_on_or_after_month_start():
    dates, z = _data()
    month = pd.Timestamp("2026-01-01")
    mask = np.ones(len(z), bool)
    base = rolling_slopes(dates, z, mask, [month])[month]
    z2 = z.copy()
    z2[(dates >= month).to_numpy()] *= -5  # change every later record
    assert rolling_slopes(dates, z2, mask, [month])[month] == base


def test_rolling_slope_uses_only_the_lookback_window():
    dates, z = _data()
    month = pd.Timestamp("2026-01-01")
    mask = np.ones(len(z), bool)
    base = rolling_slopes(dates, z, mask, [month])[month]
    z2 = z.copy()
    z2[(dates < month - pd.Timedelta(days=180)).to_numpy()] *= -5  # older than 180 days
    assert rolling_slopes(dates, z2, mask, [month])[month] == base


def test_apply_monthly_changes_only_fitted_months():
    dates, _ = _data()
    pw = np.full(len(dates), 0.7)
    out = apply_monthly(dates, pw, {pd.Timestamp("2026-01-01"): 0.5})
    jan = (dates.dt.to_period("M") == pd.Period("2026-01")).to_numpy()
    assert np.allclose(out[~jan], 0.7)
    assert np.allclose(logit(out[jan]), 0.5 * logit(0.7))


def test_batch_slope_matches_fit_slope():
    rng = np.random.default_rng(3)
    z = rng.normal(0.4, 1, (5, 80))
    s, se = batch_slope(z)
    assert np.allclose(s, [fit_slope(r) for r in z], atol=1e-4)
    assert (se > 0).all()


START, END = pd.Timestamp("2026-12-15"), pd.Timestamp("2027-01-10")


def _setup(true_slope: float, n: int = 4_000) -> dict:
    """Production odds whose real calibration slope is true_slope; one match in ten is unranked."""
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1.5, n)
    pw = sig(np.where(rng.random(n) < sig(true_slope * x), x, -x))
    F = pd.DataFrame({"date": pd.Timestamp("2026-12-10") + pd.to_timedelta(np.arange(n) % 40, unit="D")})
    return {"F": F, "pw": pw, "ranked": np.arange(n) % 10 != 0, "cluster": (np.arange(n) % 80).astype(str)}


@pytest.fixture
def no_slopes(monkeypatch):
    """Skip the secondary slope bootstraps, which are slow and not under test."""
    monkeypatch.setattr(calibration, "calibration", lambda *args: {})


def test_prospective_ships_only_on_a_clear_gain(no_slopes):
    better = calibration.prospective(_setup(0.6), 0.6, START, END)
    assert better["ships"] and better["primary"]["ci"][0] > 0
    assert not calibration.prospective(_setup(1.4), 0.6, START, END)["ships"]


def test_prospective_scores_only_ranked_matches_inside_the_window(no_slopes):
    S = _setup(0.6)
    inside = ((S["F"].date >= START) & (S["F"].date <= END)).to_numpy() & S["ranked"]
    base = calibration.prospective(S, 0.6, START, END)
    assert base["primary"]["matches"] == inside.sum()
    S["pw"] = np.where(inside, S["pw"], 0.01)
    assert calibration.prospective(S, 0.6, START, END)["primary"] == base["primary"]


def test_score_refuses_early_looks_and_second_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(calibration, "setup", lambda: pytest.fail("looked at the data"))
    monkeypatch.setattr(calibration, "RESULT", tmp_path / "result.json")
    today = pd.Timestamp.now().normalize()
    for end in (today + pd.Timedelta(days=1), today, START - pd.Timedelta(days=1)):
        with pytest.raises(SystemExit, match="still open"):
            calibration.score(str(end.date()))
    calibration.RESULT.write_text("{}")
    with pytest.raises(SystemExit, match="already been scored"):
        calibration.score("2026-12-20")
