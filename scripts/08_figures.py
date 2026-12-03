"""Diagnostic figures (uses the same engine; reproduces forecasts, no new tests)."""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vixfc import engine as E
from vixfc.data import PROC

m = pd.read_csv(PROC / "monthly_nifty50.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, h in zip(ax[:2], (1, 3)):
    d = m.dropna(subset=E.PRED_ALL + [f"y_{h}m", "rf_m"]); fc = E.oos_forecasts(d, h, ["ols_logvix", "ols_vp", "combo"], int(d.index.searchsorted(pd.Timestamp("2016-01-31"))))
    for mod, lab in (("ols_logvix", "log VIX"), ("ols_vp", "variance premium"), ("combo", "combination")):
        csfe = np.cumsum((fc["y"] - fc["mean"]) ** 2 - (fc["y"] - fc[mod]) ** 2); a.plot(fc.index, csfe, label=lab)
    a.axhline(0, color="k", lw=.8); a.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-12-31"), color="grey", alpha=.2)
    a.set_title(f"Nifty 50: cumulative squared-error difference vs historical mean (h={h}m)"); a.legend(fontsize=8); a.tick_params(labelsize=8)
s4 = pd.read_csv(ROOT / "results" / "confirmatory" / "s4_indices_h1.csv").sort_values("oos_r2")
ax[2].barh(s4["index"], s4["oos_r2"] * 100, color=np.where(s4["oos_r2"] >= 0, "tab:green", "tab:red")); ax[2].axvline(0, color="k", lw=.8)
ax[2].set_title("OOS R$^2$ (%) of log VIX, h=1, by index"); ax[2].tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(ROOT / "plots" / "oos_csfe_and_indices.png", dpi=150); print("saved")
