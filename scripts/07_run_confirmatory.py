"""Confirmatory analysis exactly per docs/PREREGISTRATION.md v1.0 (locked; see docs/LOCK.txt). Run ONCE. Output: results/confirmatory/"""
import sys, pathlib, json, hashlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from scipy.stats import norm
from vixfc import engine as E
from vixfc.data import PROC, RAW

OUT = ROOT / "results" / "confirmatory"; OUT.mkdir(parents=True, exist_ok=True)
HS = (1, 3, 6, 12)
OTHERS = ["bank_nifty", "nifty_next50", "nifty_it", "nifty_pharma", "nifty_fmcg", "nifty_energy", "nifty_psu_bank", "nifty_auto", "nifty_metal", "nifty_realty"]
ALL_M = ["ols_logvix", "ols_vp", "ols_both", "combo", "enet", "gbm"]
t0 = time.time()


def load(name):
    return pd.read_csv(PROC / f"monthly_{name}.csv", index_col=0, parse_dates=True)


def clean(m, h):
    d = m.dropna(subset=E.PRED_ALL + [f"y_{h}m", "rf_m"]).copy()
    assert (np.diff(d.index.values.astype("datetime64[M]").astype(int)) == 1).all(), "gaps in monthly index"
    return d


def first_origin(d, start="2016-01-31", min_rows=60):
    return max(int(d.index.searchsorted(pd.Timestamp(start))), min_rows)


def hist_var(m, idx):
    ex = m["excess_1m"]; v = ex.rolling(60).var(ddof=1); return v.reindex(idx).values


# hashes of inputs
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PROC.glob("monthly_*.csv"))}
hashes.update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RAW.glob("*.csv")) if not p.name.endswith("_yf.csv")})
json.dump(hashes, open(OUT.parent / "data_hashes.json", "w"), indent=1)

# ===== Nifty 50 and Bank Nifty: all models, all horizons =====
rows, F_store, FC = [], {}, {}
for idx in ("nifty50", "bank_nifty"):
    m = load(idx)
    for h in HS:
        d = clean(m, h); fc = E.oos_forecasts(d, h, ALL_M, first_origin(d)); FC[(idx, h)] = fc
        for mod in ALL_M:
            ev = E.evaluate(fc, mod, h)
            rows.append(dict(index=idx, h=h, model=mod, n_oos=ev["n_oos"], oos_r2=ev["oos_r2"], ci_lo=ev["oos_r2_ci95"][0], ci_hi=ev["oos_r2_ci95"][1], cw_t=ev["cw_t"], cw_p=ev["cw_p"]))
        print(f"{idx} h={h} done ({(time.time()-t0)/60:.1f} min)", flush=True)
tab = pd.DataFrame(rows)
# family labels + Holm
def fam(r):
    if r["index"] == "nifty50" and r["h"] == 1 and r["model"] == "ols_logvix": return "H1"
    if r["index"] == "nifty50" and r["model"] == "ols_logvix": return "S1"
    if r["index"] == "nifty50" and r["model"] in ("ols_vp", "ols_both", "combo"): return "S2"
    if r["model"] in ("enet", "gbm"): return "S3"
    if r["index"] == "bank_nifty" and r["h"] == 1 and r["model"] == "ols_logvix": return "S4"
    return "unregistered_cell"
tab["family"] = tab.apply(fam, axis=1)
tab["holm_p"] = np.nan
for f in ("S1", "S2", "S3"):
    sub = tab[tab.family == f]; ad = E.holm({i: p for i, p in zip(sub.index, sub.cw_p)})
    for i, v in ad.items(): tab.loc[i, "holm_p"] = v
# Romano-Wolf across the six models at each horizon (Nifty 50, common dates)
tab["rw_p_nifty50_models"] = np.nan
for h in HS:
    fc = FC[("nifty50", h)]; F = pd.DataFrame({mod: E.clark_west(fc["y"].values, fc[mod].values, fc["mean"].values, h)["f"] for mod in ALL_M}, index=fc.index)
    rw = E.romano_wolf(F, h)
    for mod, v in rw.items(): tab.loc[(tab["index"] == "nifty50") & (tab.h == h) & (tab.model == mod), "rw_p_nifty50_models"] = v
tab.to_csv(OUT / "oos_all_models.csv", index=False)

# ===== C1: unseen-window in-sample =====
c1 = []
for idx in ("nifty50", "bank_nifty"):
    m = load(idx)
    for h in HS:
        d = clean(m, h); cut = int(d.index.searchsorted(pd.Timestamp("2015-12-31"), side="right")) - 1   # last row <= 2015-12
        n_use = cut + 1 - h                                                                              # targets realised by 2015-12
        for pred in ("log_vix", "vp_bh"):
            x, y = d[pred].values[:n_use], d[f"y_{h}m"].values[:n_use]
            b, t = E.ols_hac(y, x, h); bi, ti = E.ivx(y, x, h); bb = E.block_boot_slope(y, x)
            c1.append(dict(index=idx, h=h, predictor=pred, n=n_use, ols_slope=b, ols_t=t, ols_p_one_sided=1 - norm.cdf(t), ivx_slope=bi, ivx_t=ti, ivx_p_one_sided=1 - norm.cdf(ti),
                           stambaugh_adj_slope=E.stambaugh_adjusted_slope(y, x) if h == 1 else np.nan, boot_ci_lo=bb["ci95"][0], boot_ci_hi=bb["ci95"][1], boot_p_le0=bb["p_one_sided_le0"]))
c1 = pd.DataFrame(c1); c1.to_csv(OUT / "c1_unseen_insample.csv", index=False)

# ===== S4: other indices at h=1 (log VIX) + pooled =====
s4, Fs, SE = [], {}, {}
for idx in ["nifty50"] + OTHERS:
    m = load(idx); d = clean(m, 1); fc = E.oos_forecasts(d, 1, ["ols_logvix"], first_origin(d))
    ev = E.evaluate(fc, "ols_logvix", 1); s4.append(dict(index=idx, n_oos=ev["n_oos"], oos_r2=ev["oos_r2"], ci_lo=ev["oos_r2_ci95"][0], ci_hi=ev["oos_r2_ci95"][1], cw_t=ev["cw_t"], cw_p=ev["cw_p"]))
    Fs[idx] = pd.Series(E.clark_west(fc["y"].values, fc["ols_logvix"].values, fc["mean"].values, 1)["f"], index=fc.index)
    SE[idx] = ((fc["y"] - fc["ols_logvix"]) ** 2, (fc["y"] - fc["mean"]) ** 2)
s4 = pd.DataFrame(s4); ad = E.holm({i: p for i, p in zip(s4.index, s4.cw_p) if s4.loc[i, "index"] != "nifty50"})
s4["holm_p_excl_nifty50"] = [ad.get(i, np.nan) for i in s4.index]; s4.to_csv(OUT / "s4_indices_h1.csv", index=False)
Fm = pd.DataFrame(Fs).mean(axis=1).dropna()                       # cross-index average loss differential per month (handles cross-correlation)
t_pool = Fm.mean() / E.nw_se_mean(Fm.values, 1)
num = sum(v[0].sum() for v in SE.values()); den = sum(v[1].sum() for v in SE.values())
json.dump({"pooled_oos_r2": float(1 - num / den), "pooled_cw_t": float(t_pool), "pooled_cw_p": float(1 - norm.cdf(t_pool)), "n_indices": len(SE)}, open(OUT / "s4_pooled.json", "w"), indent=1)

# ===== S5: economic value (Nifty 50, h=1) =====
m = load("nifty50"); d = clean(m, 1); fc = FC[("nifty50", 1)]; hv = hist_var(m, fc.index); ok = ~np.isnan(hv)
s5 = []
for mod in ["ols_logvix", "ols_vp", "ols_both", "combo", "enet", "gbm"]:
    ev = E.economic_value(fc["y"].values[ok], fc[mod].values[ok], fc["mean"].values[ok], hv[ok])
    # one-sided bootstrap p for Sharpe difference (same construction as engine)
    rng = np.random.default_rng(E.SEED); n = ok.sum(); g, wmax, cost = 3.0, 1.5, 0.001
    def run(f):
        w = np.clip(f / (g * hv[ok]), 0, wmax); return w * fc["y"].values[ok] - cost * np.abs(np.diff(np.r_[0.0, w]))
    rp, rb = run(fc[mod].values[ok]), run(fc["mean"].values[ok]); dd = []
    for _ in range(10000):
        i = E.circ_block_idx(n, 6, rng); a, b = rp[i], rb[i]
        if a.std(ddof=1) > 0 and b.std(ddof=1) > 0: dd.append((a.mean() / a.std(ddof=1) - b.mean() / b.std(ddof=1)) * np.sqrt(12))
    s5.append(dict(model=mod, n=int(n), cer_gain_ann_pct=ev["cer_gain_ann_pct"], sharpe_model=ev["sharpe_model"], sharpe_bench=ev["sharpe_bench"], sharpe_diff=ev["sharpe_diff"],
                   sharpe_diff_ci_lo=ev["sharpe_diff_ci95"][0], sharpe_diff_ci_hi=ev["sharpe_diff_ci95"][1], p_boot_one_sided=float((np.array(dd) <= 0).mean()), avg_weight=ev["avg_weight"]))
s5 = pd.DataFrame(s5); ad = E.holm({i: p for i, p in zip(s5.index, s5.p_boot_one_sided)}); s5["holm_p"] = [ad[i] for i in s5.index]; s5.to_csv(OUT / "s5_economic_value.csv", index=False)

# ===== Robustness (H1 specification) =====
rob = []
m = load("nifty50"); d = clean(m, 1)
def add(label, fc, mod="ols_logvix"):
    ev = E.evaluate(fc, mod, 1); rob.append(dict(spec=label, n_oos=ev["n_oos"], oos_r2=ev["oos_r2"], ci_lo=ev["oos_r2_ci95"][0], ci_hi=ev["oos_r2_ci95"][1], cw_t=ev["cw_t"], cw_p=ev["cw_p"]))
fc = FC[("nifty50", 1)]; add("baseline H1", fc)
add("exclude 2020 origins", fc[fc.index.year != 2020])
fcm = fc.copy(); fcm["ols_logvix"] = fcm["ols_logvix"].clip(lower=0); add("Campbell-Thompson (forecast >= 0)", fcm)
for st in ("2015-01-31", "2017-01-31"):
    add(f"first OOS origin {st[:7]}", E.oos_forecasts(d, 1, ["ols_logvix"], first_origin(d, st)))
alt = pd.read_csv(RAW / "fred_interbank3m_india_alt.csv", parse_dates=["date"]).set_index("date")["value"].resample("ME").last() / 100 / 12
m2 = m.copy(); m2["rf_m"] = alt.reindex(m2.index); m2["y_1m"] = np.log(m2["close"]).shift(-1) - np.log(m2["close"]) - m2["rf_m"].shift(-1)
d2 = m2.dropna(subset=E.PRED_ALL + ["y_1m", "rf_m"]); add("risk-free = 3m interbank (2011-11+)", E.oos_forecasts(d2, 1, ["ols_logvix"], first_origin(d2)))
pd.DataFrame(rob).to_csv(OUT / "robustness_h1.csv", index=False)

# ===== Primary result + confirmation rule =====
h1 = tab[(tab.family == "H1")].iloc[0]; c1h = c1[(c1["index"] == "nifty50") & (c1.h == 1) & (c1.predictor == "log_vix")].iloc[0]
oos_ok = bool(h1.cw_p < 0.05 and h1.oos_r2 > 0); c1_ok = bool(c1h.ivx_slope > 0 and c1h.ivx_p_one_sided < 0.05)
res = dict(H1=dict(n_oos=int(h1.n_oos), oos_r2=h1.oos_r2, ci95=[h1.ci_lo, h1.ci_hi], cw_t=h1.cw_t, cw_p=h1.cw_p, oos_pass=oos_ok),
           C1=dict(ivx_slope=c1h.ivx_slope, ivx_t=c1h.ivx_t, ivx_p=c1h.ivx_p_one_sided, ols_slope=c1h.ols_slope, ols_t=c1h.ols_t, n=int(c1h.n), c1_pass=c1_ok),
           H1_confirmed=bool(oos_ok and c1_ok), runtime_min=(time.time() - t0) / 60)
json.dump(res, open(OUT / "primary_result.json", "w"), indent=2, default=float); print(json.dumps(res, indent=2, default=float))
