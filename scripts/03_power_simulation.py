"""Power / minimum-detectable-effect simulation for the OOS design (no use of predictor-return relationships:
only the real predictor series' own dynamics and the real return volatility; returns are simulated under a chosen true R^2).
Design: expanding-window univariate OLS, initial window = months up to 2015-12, OOS = 2016-01..end. Clark-West one-sided 5%.
Output: results/power_simulation.csv"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
import numpy as np, pandas as pd

rng = np.random.default_rng(2026)
m = pd.read_csv(ROOT / "data" / "processed" / "monthly_nifty50.csv", index_col=0, parse_dates=True)
ok = m.dropna(subset=["log_vix", "vp_bh", "ret_1m"]).loc["2009-12-31":]
sd_m = float(ok["ret_1m"].std())                      # monthly return volatility (unconditional)
X = {"log_vix": ok["log_vix"].values, "vp_bh": ok["vp_bh"].values}
n = len(ok); n0 = int((ok.index <= "2015-12-31").sum())
print(f"months={n}, initial window={n0}, OOS months={n - n0}, monthly sd={sd_m:.4f}")


def nw_t(f, L):
    f = f - f.mean() if False else f
    mu = f.mean(); e = f - mu; T = len(f)
    v = (e @ e) / T
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / T
    return mu / np.sqrt(v / T)


def one_sim(xname, r2, h, nrep):
    x = (X[xname] - X[xname].mean()) / X[xname].std()
    # true beta so that Var(beta*x)/Var(y) = r2 for h-month cumulative return (monthly shocks sum over h)
    sd_h = sd_m * np.sqrt(h); beta = np.sqrt(r2 / (1 - r2)) * sd_h
    rej, oosr2 = 0, []
    for _ in range(nrep):
        eps = rng.normal(0, sd_m, n + h)
        e_h = np.convolve(eps, np.ones(h), mode="valid")[:n]           # overlapping h-month shock, MA(h-1)
        y = beta * x + e_h                                              # y_{t+h} observed after t+h; x known at t
        f_list, se_m, se_u = [], 0.0, 0.0
        for t in range(n0, n - h + 1):                                   # forecast origin t, target realised at t+h
            tr = np.arange(0, t - h + 1)                                 # only targets already realised by t
            xt, yt = x[tr], y[tr]
            b = np.cov(xt, yt, ddof=0)[0, 1] / xt.var(); a = yt.mean() - b * xt.mean()
            yh_u, yh_m = a + b * x[t], yt.mean(); yt1 = y[t]
            f_list.append((yt1 - yh_m) ** 2 - ((yt1 - yh_u) ** 2 - (yh_m - yh_u) ** 2))
            se_m += (yt1 - yh_m) ** 2; se_u += (yt1 - yh_u) ** 2
        f = np.array(f_list); oosr2.append(1 - se_u / se_m)
        rej += (nw_t(f, max(h, 1)) > 1.645)
    return rej / nrep, float(np.mean(oosr2))


rows = []
for xn in X:
    for h in (1, 3, 6):
        for r2 in (0.0, 0.01, 0.02, 0.04, 0.08):
            p, o = one_sim(xn, r2, h, 400)
            rows.append(dict(predictor=xn, h=h, true_in_sample_R2=r2, rejection_rate_CW=p, mean_OOS_R2=o))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "results" / "power_simulation.csv", index=False)
