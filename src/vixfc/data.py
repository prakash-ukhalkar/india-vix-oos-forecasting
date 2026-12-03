"""Monthly dataset builder for Project A. Constructs predictors and targets ONLY (no estimation).
All predictors at month-end t use information available at close of the last trading day of month t."""
from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"


def _px(name: str) -> pd.DataFrame:
    d = pd.read_csv(RAW / f"{name}.csv", parse_dates=["Date"]).sort_values("Date").set_index("Date")
    d.index = pd.to_datetime(d.index).tz_localize(None) if d.index.tz is not None else d.index
    return d


def _fred(name: str) -> pd.Series:
    d = pd.read_csv(RAW / f"{name}.csv", parse_dates=["date"]).set_index("date")["value"]
    return d


def realized_variance(px: pd.DataFrame) -> pd.DataFrame:
    """Monthly realized variance (decimal, not annualised) from daily data: close-to-close and Garman-Klass range."""
    lr = np.log(px["Close"]).diff()
    gk = 0.5 * np.log(px["High"] / px["Low"]) ** 2 - (2 * np.log(2) - 1) * np.log(px["Close"] / px["Open"]) ** 2
    m = pd.DataFrame({"rv_cc": lr ** 2, "rv_gk": gk.clip(lower=0)}).groupby(pd.Grouper(freq="ME")).sum(min_count=15)
    return m


def month_end_levels(s: pd.Series) -> pd.Series:
    return s.groupby(pd.Grouper(freq="ME")).last()


def har_expected_rv(rv: pd.Series, min_obs: int = 36) -> pd.Series:
    """Real-time (expanding-window) monthly HAR forecast of NEXT month's RV, available at end of month t:
    RV_{t+1} = a + b1*RV_t + b2*mean(RV_{t-2..t}) + b3*mean(RV_{t-11..t}). Parameters re-estimated each month with data up to t only."""
    X = pd.DataFrame({"m1": rv, "m3": rv.rolling(3).mean(), "m12": rv.rolling(12).mean()})
    y = rv.shift(-1)
    out = pd.Series(np.nan, index=rv.index)
    for i in range(len(rv)):
        tr = slice(0, i)                       # rows whose target (t+1) is known at t: indices < i
        Xi, yi = X.iloc[tr].dropna(), y.iloc[tr]
        Xi = Xi.join(yi.rename("y")).dropna()
        if len(Xi) < min_obs or X.iloc[i].isna().any():
            continue
        A = np.column_stack([np.ones(len(Xi)), Xi[["m1", "m3", "m12"]].values])
        b = np.linalg.lstsq(A, Xi["y"].values, rcond=None)[0]
        out.iloc[i] = max(float(b[0] + X.iloc[i][["m1", "m3", "m12"]].values @ b[1:]), 1e-6)
    return out


def har_daily_expected_rv(px: pd.DataFrame, month_ends: pd.DatetimeIndex, min_obs: int = 500, horizon: int = 22) -> pd.Series:
    """Real-time DAILY-frequency HAR (Corsi 2009) forecast of the next `horizon`-day realized variance, evaluated at each month-end.
    Regressors: RV_t, mean RV over last 5 days, mean RV over last 22 days (Garman-Klass daily). The regression is re-estimated at each
    month-end t using ONLY rows whose 22-day target window has fully closed by t. Output is in monthly-variance units (sum over horizon)."""
    gk = (0.5 * np.log(px["High"] / px["Low"]) ** 2 - (2 * np.log(2) - 1) * np.log(px["Close"] / px["Open"]) ** 2).clip(lower=0)
    X = pd.DataFrame({"d": gk, "w": gk.rolling(5).mean(), "m": gk.rolling(22).mean()})
    y = gk.rolling(horizon).sum().shift(-horizon)             # sum of RV over (t, t+22]
    out = {}
    for me in month_ends:
        pos = px.index.searchsorted(me, side="right") - 1      # last trading day <= month end
        if pos < 0: continue
        t = px.index[pos]
        known = np.arange(0, max(pos - horizon, 0) + 1)         # target windows closed by t
        D = X.iloc[known].join(y.iloc[known].rename("y")).dropna()
        if len(D) < min_obs or X.iloc[pos].isna().any(): continue
        A = np.column_stack([np.ones(len(D)), D[["d", "w", "m"]].values]); b = np.linalg.lstsq(A, D["y"].values, rcond=None)[0]
        out[me] = max(float(b[0] + X.iloc[pos].values @ b[1:]), 1e-6)
    return pd.Series(out)


def build_monthly(market: str = "nifty50") -> pd.DataFrame:
    px = _px(market)
    vix = _px("india_vix")["Close"]
    m = pd.DataFrame(index=month_end_levels(px["Close"]).index)
    m["close"] = month_end_levels(px["Close"])
    m["ret_1m"] = np.log(m["close"]).diff()
    m["vix"] = month_end_levels(vix.reindex(px.index).ffill())
    m["iv_m"] = (m["vix"] / 100) ** 2 / 12                  # monthly implied variance (decimal)
    n50 = _px("nifty50")                                    # India VIX is computed on Nifty 50 options
    rv = realized_variance(n50)
    m["rv_cc"], m["rv_gk"] = rv["rv_cc"], rv["rv_gk"]
    m["ev_har"] = har_daily_expected_rv(n50, m.index).reindex(m.index)   # daily HAR (22d horizon), real-time
    m["vp_btz"] = m["iv_m"] - m["rv_gk"]                    # BTZ-style: implied minus current realized
    m["vp_bh"] = m["iv_m"] - m["ev_har"]                    # Bekaert-Hoerova: implied minus expected realized
    m["log_vix"] = np.log(m["vix"]); m["d_log_vix_1m"] = m["log_vix"].diff()
    m["us_log_vix"] = np.log(month_end_levels(_px("us_vix")["Close"]).reindex(m.index))
    m["usdinr_3m"] = np.log(month_end_levels(_px("usdinr")["Close"]).reindex(m.index)).diff(3)
    m["brent_3m"] = np.log(month_end_levels(_px("brent")["Close"]).reindex(m.index)).diff(3)
    m["mom_12m"] = np.log(m["close"]).diff(12)
    rf = _fred("fred_callmoney_india").resample("ME").last().reindex(m.index) / 100 / 12   # monthly simple rate
    m["rf_m"] = rf
    m["excess_1m"] = m["ret_1m"] - m["rf_m"]
    return m


def add_forward_targets(m: pd.DataFrame, horizons=(1, 3, 6, 12)) -> pd.DataFrame:
    m = m.copy()
    lc = np.log(m["close"])
    for h in horizons:
        fwd = lc.shift(-h) - lc
        rf_h = m["rf_m"].rolling(h).sum().shift(-h)        # cumulative rf over (t, t+h]
        m[f"y_{h}m"] = fwd - rf_h
    return m
