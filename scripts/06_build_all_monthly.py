"""Build monthly predictor/target files for all pre-registered indices + the alternative risk-free series. Descriptive coverage only."""
import sys, pathlib, io, requests
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from vixfc.data import build_monthly, add_forward_targets, RAW, PROC

f = RAW / "fred_interbank3m_india_alt.csv"
if not f.exists():
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=INDIR3TIB01STM", timeout=30); r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text)); d.columns = ["date", "value"]; d["value"] = pd.to_numeric(d["value"], errors="coerce"); d.dropna().to_csv(f, index=False)

INDICES = ["nifty50", "bank_nifty", "nifty_next50", "nifty_it", "nifty_pharma", "nifty_fmcg", "nifty_energy", "nifty_psu_bank", "nifty_auto", "nifty_metal", "nifty_realty"]
for mk in INDICES:
    m = add_forward_targets(build_monthly(mk)); m.to_csv(PROC / f"monthly_{mk}.csv")
    ok = m.dropna(subset=["log_vix", "vp_bh", "us_log_vix", "usdinr_3m", "brent_3m", "mom_12m", "rf_m", "y_1m"])
    print(f"{mk:15s} complete rows {len(ok):3d}  {ok.index.min().date()} .. {ok.index.max().date()}")
