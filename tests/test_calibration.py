import numpy as np
import pandas as pd

from cs2p.calibration import apply_monthly, batch_slope, rolling_slopes
from cs2p.event_benchmark import fit_slope
from cs2p.zoo import logit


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
