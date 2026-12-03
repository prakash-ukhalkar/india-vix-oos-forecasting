"""Engine validation on SYNTHETIC data (no real returns): size, power, causality, IVX sanity."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from vixfc import engine as E


def _synth(n=204, beta=0.0, h=1, seed=0):
    rng = np.random.default_rng(seed); idx = pd.date_range("2009-12-31", periods=n, freq="ME")
    x = np.zeros(n)
    for t in range(1, n): x[t] = 0.9 * x[t - 1] + rng.normal(0, 1)
    eps = rng.normal(0, 0.045, n + h)                                              # monthly shocks
    y1 = np.r_[beta * x[:-1], 0.0] + eps[:n]                                     # y1[t]: return t -> t+1 driven by x[t]
    d = pd.DataFrame({c: rng.normal(size=n) for c in E.PRED_ALL}, index=idx); d["log_vix"] = x; d["vp_bh"] = x + rng.normal(0, 1, n)
    yh = pd.Series(y1).rolling(h).sum().shift(-(h - 1)).values
    d[f"y_{h}m"] = yh; d.loc[d.index[-h:], f"y_{h}m"] = np.nan
    return d


def test_size_and_power():
    rej0 = rej1 = 0; R = 40
    for s in range(R):
        a = E.oos_forecasts(_synth(beta=0.0, seed=s), 1, ["ols_logvix"], 73); rej0 += E.evaluate(a, "ols_logvix", 1)["cw_p"] < 0.05
        b = E.oos_forecasts(_synth(beta=0.04, seed=s + 100), 1, ["ols_logvix"], 73); rej1 += E.evaluate(b, "ols_logvix", 1)["cw_p"] < 0.05
    assert rej0 / R <= 0.15 and rej1 / R >= 0.5, (rej0 / R, rej1 / R)


def test_oos_forecast_is_causal():
    d = _synth(beta=0.03, seed=3); h = 3; d = _synth(beta=0.03, h=h, seed=3)
    a = E.oos_forecasts(d, h, ["ols_logvix"], 100)
    d2 = d.copy(); cut = d.index[150]; d2.loc[d2.index > cut, f"y_{h}m"] += 5.0       # corrupt targets after month 150
    b = E.oos_forecasts(d2, h, ["ols_logvix"], 100)
    # forecast at origin i uses targets realised by i -> unchanged for origins whose training targets are <= cut
    ok = a.index[a.index <= d.index[150 + 0]]
    pd.testing.assert_series_equal(a.loc[ok, "ols_logvix"], b.loc[ok, "ols_logvix"])
    assert (a["mean"].loc[ok] == b["mean"].loc[ok]).all()


def test_ivx_recovers_slope_and_sign():
    rng = np.random.default_rng(5); n = 600; x = np.zeros(n)
    for t in range(1, n): x[t] = 0.97 * x[t - 1] + rng.normal()
    y = 0.05 * x + rng.normal(0, 1, n)
    b, t = E.ivx(y, x, 1); assert abs(b - 0.05) < 0.03 and t > 2
    b0, t0 = E.ols_hac(y, x, 1); assert b0 > 0


def test_holm_and_rw_monotone():
    h = E.holm({"a": 0.01, "b": 0.04, "c": 0.5}); assert h["a"] <= h["b"] <= h["c"] and abs(h["a"] - 0.03) < 1e-9
    rng = np.random.default_rng(1); F = pd.DataFrame(rng.normal(0.0, 1, (120, 3)), columns=list("abc")); F["a"] += 0.5
    rw = E.romano_wolf(F, 1, B=500); assert rw["a"] < 0.2 and all(0 <= v <= 1 for v in rw.values())
