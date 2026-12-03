"""Data-availability audit. Downloads public daily series and reports coverage.
Only public ticker symbols / public series IDs are sent to external services.
Outputs: data/raw/<name>.csv and results/data_availability.csv"""
import pathlib, io
import pandas as pd, yfinance as yf, requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
YF = {  # name: ticker
    "india_vix": "^INDIAVIX", "nifty50": "^NSEI", "bank_nifty": "^NSEBANK", "nifty_it": "^CNXIT",
    "nifty_pharma": "^CNXPHARMA", "nifty_fmcg": "^CNXFMCG", "nifty_auto": "^CNXAUTO", "nifty_metal": "^CNXMETAL",
    "nifty_energy": "^CNXENERGY", "nifty_realty": "^CNXREALTY", "nifty_psu_bank": "^CNXPSUBANK",
    "nifty_midcap100": "^CRSMID", "nifty_next50": "^NSMIDCP", "usdinr": "INR=X", "us_vix": "^VIX", "sp500": "^GSPC",
    "brent": "BZ=F", "gold": "GC=F",
}
FRED = {  # public series ids (India)
    "fred_tbill_india": "INTGSTINM193N", "fred_interbank3m_india": "IR3TIB01INM156N",
    "fred_govbond10y_india": "INDIRLTLT01STM", "fred_cpi_india": "INDCPIALLMINMEI",
}
rows = []
for name, tkr in YF.items():
    try:
        d = yf.download(tkr, start="2007-01-01", end="2026-11-30", auto_adjust=False, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d.dropna(subset=["Close"])
        d.reset_index().to_csv(RAW / f"{name}.csv", index=False)
        rows.append(dict(name=name, source="yfinance", id=tkr, ok=len(d) > 0, first=d.index.min().date() if len(d) else None,
                         last=d.index.max().date() if len(d) else None, n=len(d),
                         has_ohlc=all(c in d.columns for c in ("Open", "High", "Low")) and bool((d["High"] > d["Low"]).mean() > .5) if len(d) else False))
    except Exception as e:
        rows.append(dict(name=name, source="yfinance", id=tkr, ok=False, err=str(e)[:80]))
for name, sid in FRED.items():
    try:
        r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=30)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text)); d.columns = ["date", "value"]
        d["value"] = pd.to_numeric(d["value"], errors="coerce"); d = d.dropna()
        d.to_csv(RAW / f"{name}.csv", index=False)
        rows.append(dict(name=name, source="FRED", id=sid, ok=True, first=d.date.min(), last=d.date.max(), n=len(d)))
    except Exception as e:
        rows.append(dict(name=name, source="FRED", id=sid, ok=False, err=str(e)[:80]))
out = pd.DataFrame(rows); out.to_csv(RES / "data_availability.csv", index=False)
pd.set_option("display.width", 200); print(out.to_string(index=False))
