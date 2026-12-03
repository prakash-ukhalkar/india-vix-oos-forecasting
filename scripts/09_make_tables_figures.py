"""Generate LaTeX tables (from data/results files) and figures (EPS + PDF, Arial, patterns not colour only).
Tables : tab1 descriptive statistics | tab2 unexamined window (IVX) | tab3 OOS by model x horizon | tab4 indices | tab5 economic value | tab6 robustness
Figures: Fig1 predictors + sample partition | Fig2 power curves | Fig3 cumulative squared-error difference | Fig4 decision value | Fig5 OOS R2 by index
Output: output/{tables/, Fig*.eps, Fig*.pdf}. Descriptive only: no new hypothesis tests."""
import sys, pathlib, re, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from vixfc import engine as E

OUTDIR = ROOT / "output"; (OUTDIR / "tables").mkdir(parents=True, exist_ok=True)
C = ROOT / "results" / "confirmatory"
MN = {"ols_logvix": "Log VIX", "ols_vp": "Variance premium", "ols_both": "Log VIX + premium", "combo": "Combination", "enet": "Elastic net", "gbm": "Boosting"}
IDX = {"nifty50": "Nifty 50", "bank_nifty": "Bank Nifty", "nifty_next50": "Nifty Next 50", "nifty_it": "Nifty IT", "nifty_pharma": "Nifty Pharma", "nifty_fmcg": "Nifty FMCG",
       "nifty_energy": "Nifty Energy", "nifty_psu_bank": "Nifty PSU Bank", "nifty_auto": "Nifty Auto", "nifty_metal": "Nifty Metal", "nifty_realty": "Nifty Realty"}

def p3(x): return "$<$0.001" if x < 0.001 else f"{x:.3f}"
def write(name, body):
    body = re.sub(r"(?<=[\s\[(&])-(?=\d)", "$-$", body)          # typographic minus
    (OUTDIR / "tables" / name).write_text(body, encoding="utf8")

m = pd.read_csv(ROOT / "data" / "processed" / "monthly_nifty50.csv", index_col=0, parse_dates=True)

# ---- Table 1: descriptive statistics (complete-predictor months) ----
d = m.dropna(subset=E.PRED_ALL + ["excess_1m", "ev_har", "rv_gk", "vix"])
VARS = [("excess_1m", "Nifty 50 excess return (monthly)", 100), ("vix", "India VIX (index points)", 1), ("log_vix", "Log India VIX", 1),
        ("vp_bh", "Variance premium ($\\times 10^{3}$)", 1e3), ("ev_har", "Expected variance, HAR ($\\times 10^{3}$)", 1e3), ("rv_gk", "Realised variance, Garman--Klass ($\\times 10^{3}$)", 1e3),
        ("us_log_vix", "Log US VIX", 1), ("usdinr_3m", "USD/INR 3-month log change (\\%)", 100), ("brent_3m", "Brent 3-month log change (\\%)", 100), ("mom_12m", "Nifty 50 12-month momentum (\\%)", 100)]
rows = []
for c, lab, k in VARS:
    x = d[c] * k; ar = x.autocorr(1)
    rows.append(f"{lab} & {len(x)} & {x.mean():.2f} & {x.std():.2f} & {x.min():.2f} & {x.max():.2f} & {ar:.2f} \\\\")
rows[0] = rows[0].replace("Nifty 50 excess return (monthly)", "Nifty 50 excess return (monthly, \\%)")
write("tab1.tex", "\\begin{tabular}{lrrrrrr}\n\\toprule\nVariable & $N$ & Mean & SD & Min & Max & AR(1) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
json.dump({"start": str(d.index.min().date()), "end": str(d.index.max().date()), "n": len(d)}, open(OUTDIR / "tables" / "tab1_sample.json", "w"))

# ---- Table 2: unexamined window in-sample (IVX) ----
c1 = pd.read_csv(C / "c1_unseen_insample.csv"); rows = []
for idx in ("nifty50", "bank_nifty"):
    for pred, lab in (("log_vix", "Log VIX"), ("vp_bh", "Variance premium")):
        for h in (1, 3, 6, 12):
            r = c1[(c1["index"] == idx) & (c1.predictor == pred) & (c1.h == h)].iloc[0]
            rows.append(f"{IDX[idx]} & {lab} & {h} & {int(r.n)} & {r.ols_t:.2f} & {r.ivx_slope:.3f} & {r.ivx_t:.2f} & {p3(r.ivx_p_one_sided)} \\\\")
        if not (idx == "bank_nifty" and pred == "vp_bh"): rows.append("\\addlinespace")
write("tab2.tex", "\\begin{tabular}{llccccrc}\n\\toprule\nIndex & Predictor & $h$ & $n$ & OLS $t$ & IVX slope & IVX $t$ & $p$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- Table 3: Nifty 50 OOS R2 (%) and CW p by model and horizon ----
t = pd.read_csv(C / "oos_all_models.csv"); n = t[t["index"] == "nifty50"]; rows = []
for mod in MN:
    cells = [f"{100 * n[(n.model == mod) & (n.h == h)].iloc[0].oos_r2:.2f} ({p3(n[(n.model == mod) & (n.h == h)].iloc[0].cw_p)})" for h in (1, 3, 6, 12)]
    rows.append(f"{MN[mod]} & " + " & ".join(cells) + r" \\")
write("tab3.tex", "\\begin{tabular}{lcccc}\n\\toprule\nModel & $h=1$ & $h=3$ & $h=6$ & $h=12$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- Table 4: indices at h=1 ----
s4 = pd.read_csv(C / "s4_indices_h1.csv"); rows = []
for _, r in s4.iterrows():
    hp = "--" if pd.isna(r.holm_p_excl_nifty50) else p3(r.holm_p_excl_nifty50)
    rows.append(f"{IDX[r['index']]} & {int(r.n_oos)} & {100 * r.oos_r2:.2f} & [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}] & {p3(r.cw_p)} & {hp} \\\\")
pool = json.load(open(C / "s4_pooled.json"))
rows += ["\\midrule", f"Pooled (11 indices) & -- & {100 * pool['pooled_oos_r2']:.2f} & -- & {p3(pool['pooled_cw_p'])} & -- \\\\"]
write("tab4.tex", "\\begin{tabular}{lccccc}\n\\toprule\nIndex & $n_{\\mathrm{OOS}}$ & $R^2_{\\mathrm{OS}}$ (\\%) & 95\\% CI (\\%) & CW $p$ & Holm $p$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- Table 5: economic value ----
s5 = pd.read_csv(C / "s5_economic_value.csv"); rows = []
for _, r in s5.iterrows():
    rows.append(f"{MN[r.model]} & {r.cer_gain_ann_pct:.2f} & {r.sharpe_model:.2f} & {r.sharpe_diff:.2f} & [{r.sharpe_diff_ci_lo:.2f}, {r.sharpe_diff_ci_hi:.2f}] & {p3(r.p_boot_one_sided)} & {p3(r.holm_p)} \\\\")
write("tab5.tex", "\\begin{tabular}{lcccccc}\n\\toprule\nForecast & CER gain (\\% p.a.) & Sharpe & $\\Delta$Sharpe & 95\\% CI & $p$ & Holm $p$ \\\\\n\\midrule\n" + "\n".join(rows) +
      f"\n\\midrule\nHistorical mean (benchmark) & -- & {s5.sharpe_bench.iloc[0]:.2f} & -- & -- & -- & -- \\\\\n\\bottomrule\n\\end{{tabular}}\n")

# ---- Table 6: robustness ----
rb = pd.read_csv(C / "robustness_h1.csv"); rows = []
for _, r in rb.iterrows():
    rows.append(f"{r.spec} & {int(r.n_oos)} & {100 * r.oos_r2:.2f} & [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}] & {r.cw_t:.2f} & {p3(r.cw_p)} \\\\")
write("tab6.tex", "\\begin{tabular}{lccccc}\n\\toprule\nSpecification & $n_{\\mathrm{OOS}}$ & $R^2_{\\mathrm{OS}}$ (\\%) & 95\\% CI (\\%) & CW $t$ & CW $p$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
for old in ("tab5.tex",): pass

# ================= Figures =================
avail = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": "Arial" if "Arial" in avail else "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "ps.fonttype": 42, "pdf.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
W = 119 / 25.4
def save(fig, name):
    fig.tight_layout(); [fig.savefig(OUTDIR / f"{name}.{e}", dpi=600) for e in ("eps", "pdf")]; plt.close(fig)
U0, U1, O0 = pd.Timestamp("2009-12-31"), pd.Timestamp("2015-12-31"), pd.Timestamp("2016-01-31")

# Fig1: predictors and sample partition
fig, ax = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True)
s = m.loc["2009-01-01":]
ax[0].plot(s.index, s.vix, color="black", lw=0.9); ax[0].set_ylabel("India VIX (month-end)")
ax[1].plot(s.index, 1e3 * s.vp_bh, color="black", lw=0.9); ax[1].axhline(0, color="0.5", lw=0.6); ax[1].set_ylabel("Variance premium (x10$^{-3}$)")
for a, lab in zip(ax, ("(a)", "(b)")):
    a.axvspan(U0, U1, facecolor="none", edgecolor="0.55", hatch="\\\\\\\\", lw=0); a.text(0.01, 0.88, lab, transform=a.transAxes, fontweight="bold")
ax[0].text(pd.Timestamp("2012-12-31"), ax[0].get_ylim()[1] * 0.93, "Confirmation\nwindow", ha="center", va="top", fontsize=7.5)
ax[0].text(pd.Timestamp("2021-06-30"), ax[0].get_ylim()[1] * 0.93, "Out-of-sample window", ha="center", va="top", fontsize=7.5)
ax[1].set_xlabel("Month-end"); save(fig, "Fig1")

# Fig2: power curves
pw = pd.read_csv(ROOT / "results" / "power_simulation.csv")
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
for a, pred, lab in zip(ax, ("log_vix", "vp_bh"), ("(a) Log VIX", "(b) Variance premium")):
    for h, ls, mk in ((1, "-", "o"), (3, "--", "s"), (6, ":", "^")):
        g = pw[(pw.predictor == pred) & (pw.h == h)]; a.plot(100 * g.true_in_sample_R2, g.rejection_rate_CW, ls, marker=mk, ms=3.5, color="black", label=f"h = {h}")
    a.axhline(0.05, color="0.5", lw=0.6); a.axhline(0.8, color="0.5", lw=0.6, ls="-."); a.set_xlabel("True predictive R$^2$ (%)"); a.set_title(lab, fontsize=8.5, loc="left")
ax[0].set_ylabel("Rejection rate (Clark-West, 5%)"); ax[0].legend(frameon=False, loc="upper left"); save(fig, "Fig2")

# Fig3: cumulative squared-error difference
fig, axes = plt.subplots(2, 1, figsize=(W, 4.6))
for a, h, lab in zip(axes, (1, 3), ("(a)", "(b)")):
    dd = m.dropna(subset=E.PRED_ALL + [f"y_{h}m", "rf_m"]); fc = E.oos_forecasts(dd, h, ["ols_logvix", "ols_vp", "combo"], int(dd.index.searchsorted(O0)))
    for mod, ls, name in (("ols_logvix", "-", "Log VIX"), ("ols_vp", "--", "Variance premium"), ("combo", ":", "Combination")):
        a.plot(fc.index, 100 * np.cumsum((fc["y"] - fc["mean"]) ** 2 - (fc["y"] - fc[mod]) ** 2), ls, color="black", label=name)
    a.axhline(0, color="0.5", lw=0.6); a.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-12-31"), facecolor="none", edgecolor="0.4", hatch="///", lw=0)
    a.set_ylabel("Cumulative squared-error\ndifference (x100)"); a.text(0.01, 0.9, lab, transform=a.transAxes, fontweight="bold")
    if h == 3: a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88))
axes[1].set_xlabel("Forecast origin"); save(fig, "Fig3")

# Fig4: decision value (same rule as the pre-registered economic-value test: gamma 3, w in [0,1.5], 60-month variance, 10 bps)
dd = m.dropna(subset=E.PRED_ALL + ["y_1m", "rf_m"]); fc = E.oos_forecasts(dd, 1, ["ols_logvix"], int(dd.index.searchsorted(O0)))
hv = m["excess_1m"].rolling(60).var(ddof=1).reindex(fc.index); ok = hv.notna(); fc, hv = fc[ok], hv[ok]
def run(f):
    w = np.clip(f / (3.0 * hv.values), 0, 1.5); return w, w * fc["y"].values - 0.001 * np.abs(np.diff(np.r_[0.0, w]))
wv, rv_ = run(fc["ols_logvix"].values); wm, rm_ = run(fc["mean"].values)
fig, ax = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
ax[0].plot(fc.index, 100 * np.cumsum(rv_), "-", color="black", label="Log VIX rule")
ax[0].plot(fc.index, 100 * np.cumsum(rm_), "--", color="black", label="Historical-mean rule")
ax[0].plot(fc.index, 100 * np.cumsum(fc["y"].values), ":", color="0.35", label="Fully invested (w = 1)")
ax[0].axhline(0, color="0.5", lw=0.6); ax[0].set_ylabel("Cumulative excess\nlog return (%)"); ax[0].legend(frameon=False, loc="upper left"); ax[0].text(0.97, 0.06, "(a)", transform=ax[0].transAxes, fontweight="bold", ha="right")
ax[1].step(fc.index, wv, "-", color="black", where="post", lw=0.9, label="Log VIX rule"); ax[1].step(fc.index, wm, "--", color="black", where="post", lw=0.9, label="Historical-mean rule")
ax[1].set_ylabel("Equity weight"); ax[1].set_ylim(-0.05, 1.55); ax[1].set_xlabel("Forecast origin"); ax[1].text(0.97, 0.85, "(b)", transform=ax[1].transAxes, fontweight="bold", ha="right")
save(fig, "Fig5")

# Fig4 (cited first in the text): OOS R2 by index
fig, ax = plt.subplots(figsize=(W, 3.4)); s = s4.sort_values("oos_r2"); y = np.arange(len(s)); v = 100 * s.oos_r2.values
for yi, vi in zip(y, v):
    ax.barh(yi, vi, color="0.45" if vi >= 0 else "white", edgecolor="black", hatch=None if vi >= 0 else "////", linewidth=0.6)
ax.set_yticks(y); ax.set_yticklabels([IDX[i] for i in s["index"]]); ax.axvline(0, color="black", lw=0.6); ax.set_xlabel("Out-of-sample R\u00b2 (%)"); save(fig, "Fig4")
print("assets written to", OUTDIR)
