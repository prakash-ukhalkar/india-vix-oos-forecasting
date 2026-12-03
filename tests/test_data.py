"""Causality tests for the monthly dataset builder (a leak here would invalidate every downstream result)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from vixfc.data import har_daily_expected_rv, add_forward_targets


def _synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2008-01-01", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, .01, n)))
    o = c * np.exp(rng.normal(0, .003, n)); h = np.maximum(o, c) * 1.004; l = np.minimum(o, c) * .996
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, index=idx)


def test_har_forecast_ignores_future_data():
    px = _synthetic()
    me = pd.date_range("2013-01-31", "2013-12-31", freq="ME")
    base = har_daily_expected_rv(px, me, min_obs=200)
    px2 = px.copy(); cut = pd.Timestamp("2013-06-30")
    px2.loc[px2.index > cut, ["Open", "High", "Low", "Close"]] *= 3.0      # corrupt everything after June 2013
    alt = har_daily_expected_rv(px2, me, min_obs=200)
    early = me[me <= cut]
    pd.testing.assert_series_equal(base.loc[early], alt.loc[early])          # forecasts up to the cut are unchanged


def test_forward_target_uses_only_future_prices():
    idx = pd.date_range("2010-01-31", periods=30, freq="ME")
    m = pd.DataFrame({"close": np.exp(np.arange(30) * 0.01), "rf_m": 0.0}, index=idx)
    out = add_forward_targets(m, horizons=(3,))
    assert abs(out["y_3m"].iloc[0] - 0.03) < 1e-9 and out["y_3m"].iloc[-3:].isna().all()
