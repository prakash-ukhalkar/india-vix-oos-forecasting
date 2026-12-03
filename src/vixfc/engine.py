"""Estimation engine for Project A (implements docs/PREREGISTRATION.md). No data access here: functions take DataFrames/arrays."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

PRED_ALL = ["log_vix", "vp_bh", "us_log_vix", "usdinr_3m", "brent_3m", "mom_12m"]
SEED = 2026


# ---------- inference helpers ----------
def nw_se_mean(f: np.ndarray, lags: int) -> float:
    e = f - f.mean(); T = len(f); v = (e @ e) / T
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / T
    return float(np.sqrt(v / T))


def circ_block_idx(n: int, block: int, rng) -> np.ndarray:
    nb = int(np.ceil(n / block)); s = rng.integers(0, n, nb)
    return ((s[:, None] + np.arange(block)) % n).ravel()[:n]


# ---------- out-of-sample forecasting ----------
def _fit_predict(model: str, Xtr: np.ndarray, ytr: np.ndarray, xnew: np.ndarray, cols: list[int], h: int) -> float:
    if model == "mean":
        return float(ytr.mean())
    if model.startswith("ols"):
        A = np.column_stack([np.ones(len(Xtr)), Xtr[:, cols]]); b = np.linalg.lstsq(A, ytr, rcond=None)[0]
        return float(b[0] + xnew[cols] @ b[1:])
    if model == "enet":
        n = len(Xtr)                                   # DEVIATION D1 (docs/DEVIATIONS.md): fewer folds only when 5 gapped folds are impossible (early origins, large h)
        k = next(k for k in (5, 4, 3, 2) if n - h - (n // (k + 1)) * k > 0)
        sc = StandardScaler().fit(Xtr); m = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], n_alphas=20, cv=TimeSeriesSplit(k, gap=h), max_iter=5000, random_state=SEED)
        m.fit(sc.transform(Xtr), ytr); return float(m.predict(sc.transform(xnew[None, :]))[0])
    if model == "gbm":
        m = GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.7, random_state=SEED).fit(Xtr, ytr)
        return float(m.predict(xnew[None, :])[0])
    raise ValueError(model)


MODEL_COLS = {"ols_logvix": [0], "ols_vp": [1], "ols_both": [0, 1]}


def oos_forecasts(d: pd.DataFrame, h: int, models: list[str], i0: int) -> pd.DataFrame:
    """d: consecutive monthly rows (complete predictors + target y_{h}m). Forecast at origin i uses only rows j <= i-h (targets realised by i).
    Returns y, benchmark (expanding mean) and one column per model; `combo` = mean(ols_logvix, ols_vp)."""
    X = d[PRED_ALL].values; y = d[f"y_{h}m"].values; out = []
    for i in range(i0, len(d)):
        tr = np.arange(0, i - h + 1)
        if len(tr) < 24 or np.isnan(y[i]):
            continue
        row = {"date": d.index[i], "y": y[i], "mean": _fit_predict("mean", X[tr], y[tr], X[i], [], h)}
        for m in models:
            if m == "combo":
                continue
            row[m] = _fit_predict(m, X[tr], y[tr], X[i], MODEL_COLS.get(m, list(range(X.shape[1]))), h)
        if "combo" in models:
            row["combo"] = np.mean([row["ols_logvix"], row["ols_vp"]]) if "ols_logvix" in row and "ols_vp" in row else np.nan
        out.append(row)
    return pd.DataFrame(out).set_index("date")


def oos_r2(y, yhat, y0) -> float:
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y0) ** 2))


def clark_west(y, yhat, y0, h: int) -> dict:
    f = (y - y0) ** 2 - ((y - yhat) ** 2 - (y0 - yhat) ** 2)
    se = nw_se_mean(f, max(h, 1)); t = f.mean() / se
    return {"cw_t": float(t), "cw_p_one_sided": float(1 - norm.cdf(t)), "f": f}


def r2_ci(y, yhat, y0, block=12, B=2000, seed=SEED):
    rng = np.random.default_rng(seed); n = len(y); v = []
    for _ in range(B):
        i = circ_block_idx(n, block, rng); v.append(oos_r2(y[i], yhat[i], y0[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def evaluate(fc: pd.DataFrame, model: str, h: int) -> dict:
    y, p, p0 = fc["y"].values, fc[model].values, fc["mean"].values
    cw = clark_west(y, p, p0, h)
    return {"n_oos": len(fc), "oos_r2": oos_r2(y, p, p0), "oos_r2_ci95": r2_ci(y, p, p0), "cw_t": cw["cw_t"], "cw_p": cw["cw_p_one_sided"]}


# ---------- economic value (monthly rebalancing, h = 1) ----------
def economic_value(y1: np.ndarray, fcast: np.ndarray, fbench: np.ndarray, hist_var: np.ndarray, gamma=3.0, wmax=1.5, cost=0.001, B=10000, seed=SEED):
    def run(f):
        w = np.clip(f / (gamma * hist_var), 0, wmax); turn = np.abs(np.diff(np.r_[0.0, w]))
        return w * y1 - cost * turn
    rp, rb = run(fcast), run(fbench)
    cer = lambda r: float(r.mean() - gamma / 2 * r.var(ddof=1))
    sh = lambda r: float(r.mean() / r.std(ddof=1) * np.sqrt(12)) if r.std(ddof=1) > 0 else np.nan
    rng = np.random.default_rng(seed); n = len(rp); d = []
    for _ in range(B):
        i = circ_block_idx(n, 6, rng); a, b = rp[i], rb[i]
        if a.std(ddof=1) > 0 and b.std(ddof=1) > 0:
            d.append(sh(a) - sh(b))
    return {"cer_gain_ann_pct": 1200 * (cer(rp) - cer(rb)), "sharpe_model": sh(rp), "sharpe_bench": sh(rb), "sharpe_diff": sh(rp) - sh(rb),
            "sharpe_diff_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "avg_weight": float(np.clip(fcast / (gamma * hist_var), 0, wmax).mean())}


# ---------- in-sample (unseen-window) inference ----------
def ols_hac(y, x, h):
    xd, yd = x - x.mean(), y - y.mean(); b = (xd @ yd) / (xd @ xd); u = yd - b * xd
    q = xd * u; S = q @ q
    for l in range(1, max(h, 1) + 1):
        S += 2 * (1 - l / (max(h, 1) + 1)) * (q[l:] @ q[:-l])
    se = np.sqrt(S) / (xd @ xd); return float(b), float(b / se)


def ivx(y, x, h, cz=-1.0, delta=0.95):
    """Kostakis-Magdalinos-Stamatogiannis (2015) IVX slope and HAC t-statistic (one predictor)."""
    T = len(x); R = 1 + cz / T ** delta; dx = np.diff(x, prepend=x[0]); z = np.zeros(T)
    for t in range(1, T):
        z[t] = R * z[t - 1] + dx[t]
    zd, xd, yd = z - z.mean(), x - x.mean(), y - y.mean()
    D = zd @ xd; b = (zd @ yd) / D; u = yd - b * xd; q = zd * u; S = q @ q
    for l in range(1, max(h, 1) + 1):
        S += 2 * (1 - l / (max(h, 1) + 1)) * (q[l:] @ q[:-l])
    return float(b), float(b / (np.sqrt(S) / abs(D)))


def stambaugh_adjusted_slope(y, x):
    """Bias-adjusted slope for h=1 (AR(1) predictor): b_adj = b + (s_uv/s_vv)*(1+3 rho)/T."""
    xd, yd = x - x.mean(), y - y.mean(); b = (xd @ yd) / (xd @ xd); u = yd - b * xd
    rho = (xd[1:] @ xd[:-1]) / (xd[:-1] @ xd[:-1]); v = xd[1:] - rho * xd[:-1]
    s_uv = np.cov(u[1:], v)[0, 1]; s_vv = v.var(ddof=1); T = len(x)
    return float(b + (s_uv / s_vv) * (1 + 3 * rho) / T)


def block_boot_slope(y, x, block=6, B=5000, seed=SEED):
    rng = np.random.default_rng(seed); n = len(y); bs = []
    for _ in range(B):
        i = circ_block_idx(n, block, rng); xd = x[i] - x[i].mean()
        if xd @ xd > 0: bs.append((xd @ (y[i] - y[i].mean())) / (xd @ xd))
    bs = np.array(bs); return {"ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p_one_sided_le0": float((bs <= 0).mean())}


# ---------- multiple testing ----------
def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


def romano_wolf(F: pd.DataFrame, h: int, B=5000, block=12, seed=SEED) -> dict:
    """Step-down Romano-Wolf adjusted p-values for K loss-differential series f_k (columns, common dates). H0: E f_k <= 0 (model k no better than benchmark)."""
    F = F.dropna(); n, K = F.shape; rng = np.random.default_rng(seed)
    mu = F.mean().values; se = np.array([nw_se_mean(F.iloc[:, k].values, max(h, 1)) for k in range(K)]); t = mu / se
    Tb = np.empty((B, K))
    for b in range(B):
        i = circ_block_idx(n, block, rng); Tb[b] = (F.values[i].mean(0) - mu) / se
    order = np.argsort(-t); adj = np.empty(K); prev = 0.0
    for r, k in enumerate(order):
        rest = order[r:]; p = (1 + np.sum(Tb[:, rest].max(1) >= t[k])) / (B + 1); prev = max(prev, p); adj[k] = min(prev, 1.0)
    return dict(zip(F.columns, adj))
