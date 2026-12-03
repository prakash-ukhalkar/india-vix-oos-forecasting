"""Build monthly predictor/target dataset and print DESCRIPTIVE coverage only (no predictor-return relationships:
the 2008-2015 window must stay unexamined for confirmatory use; see docs/PREREGISTRATION.md section 3)."""
import sys, pathlib, requests, io
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from vixfc.data import build_monthly, add_forward_targets, RAW, PROC

# risk-free proxy (public FRED series: India call-money rate, monthly, percent p.a.)
f = RAW / "fred_callmoney_india.csv"
if not f.exists():
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRSTCI01INM156N", timeout=30); r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text)); d.columns = ["date", "value"]; d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d.dropna().to_csv(f, index=False)

for mk in ("nifty50", "bank_nifty"):
    m = add_forward_targets(build_monthly(mk)); m.to_csv(PROC / f"monthly_{mk}.csv")
    ok = m.dropna(subset=["vix", "ev_har", "vp_bh", "excess_1m", "rf_m"])
    print(f"{mk}: months={len(m)} ({m.index.min().date()}..{m.index.max().date()}) | complete predictor rows={len(ok)} ({ok.index.min().date()}..{ok.index.max().date()})")
    for h in (1, 3, 6, 12):
        print(f"   target y_{h}m available for {int(m[f'y_{h}m'].notna().sum())} months (last {m[f'y_{h}m'].dropna().index.max().date()})")
    w = ok.loc[:"2015-12-31"]; print(f"   'unseen' window 2008..2015: {len(w)} months | 2016..2026: {len(ok.loc['2016-01-01':])} months")
    print("   missing share by column:", m[["vix", "ev_har", "vp_bh", "us_log_vix", "usdinr_3m", "brent_3m", "rf_m"]].isna().mean().round(3).to_dict())
