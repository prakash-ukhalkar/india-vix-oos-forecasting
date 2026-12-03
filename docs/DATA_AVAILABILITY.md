# Data availability audit (2026-11-29)

Reproduce: `python scripts/01_data_availability_check.py` → `results/data_availability.csv`.

| Series | Source | Coverage | Status |
|---|---|---|---|
| India VIX (daily OHLC) | Yahoo Finance `^INDIAVIX` (mirror of NSE) | 2008-03-03 → 2026-11-27 (4,590 days) | OK. No gaps > 7 days, no duplicates |
| Nifty 50 / Bank Nifty / Nifty Next 50 / Nifty IT | `^NSEI` `^NSEBANK` `^NSMIDCP` `^CNXIT` | 2007-09-17 → 2026-11-27 | OK (**price** indices, not total return) |
| Sector indices: Pharma, FMCG, Energy, PSU Bank | `^CNXPHARMA` `^CNXFMCG` `^CNXENERGY` `^CNXPSUBANK` | 2011-01-31 → | OK |
| Sector indices: Auto, Metal; Realty | `^CNXAUTO` `^CNXMETAL`; `^CNXREALTY` | 2011-07-12 →; 2010-07-19 → | OK |
| Nifty Midcap 100 | `^CRSMID` | — | **Not available** (delisted ticker) |
| USD/INR, Brent, Gold, S&P 500, US VIX | Yahoo Finance | 2007 → 2026-11 | OK |
| Risk-free proxy | FRED `IRSTCI01INM156N` (India call-money/immediate rate, monthly) | 1968 → 2026-10 | OK, **proxy** (not a T-bill) |
| 3-month interbank (sensitivity) | FRED `INDIR3TIB01STM` | 2011-11 → 2026-10 | OK, shorter |
| 10-year G-sec yield | FRED `INDIRLTLT01STM` | 2011-12 → 2026-10 | OK, shorter (term spread only from 2011-12) |
| India CPI | FRED `INDCPIALLMINMEI` | → 2025-03 | **Stale**, not used |
| 91-day T-bill | FRED `INTGSTINM193N` | — | 404, **must be obtained from RBI/FBIL manually** |
| Total-return indices (Nifty 50 TRI etc.) | niftyindices.com | — | **Not fetched** (manual download needed) |
| Intraday index prices (for realised variance) | — | — | **Not available free** (fallback: Garman–Klass range estimator) |
| Nifty options chain (model-free variance) | NSE bhavcopy | — | **Not fetched** (optional upgrade) |

## Constructed monthly dataset (`data/processed/monthly_{nifty50,bank_nifty}.csv`)
- 231 month-ends 2007-09 → 2026-11; **203 months with complete predictors (2009-12 → 2026-10)**.
- Targets (excess log return over h months): y_1m 229 obs, y_3m 227, y_6m 224, y_12m 218 (last observable target end date shrinks with h).
- Variance premium needs a real-time HAR forecast (daily HAR, 22-day target, expanding window, ≥ 500 daily observations) → predictors are complete from 2009-12.
- Window split used by the protocol: **unseen 2009-12 → 2015-12 (73 months); exposed 2016-01 → 2026-10 (130 months)**; see PREREGISTRATION §3.

## Limits that shape the design
1. **Only ~17 years of monthly data** (India VIX starts 2008-03). See `results/power_simulation.csv`: a single-index monthly OOS test detects R² ≈ 4% with ~68% power for log-VIX at h = 1, and far less at longer horizons or for the variance-premium predictor. The design therefore adds a panel of indices, reports minimum detectable effects, and treats informative nulls as a valid outcome.
2. **Price indices, not total return:** dividend yield (~1.2% p.a.) is omitted; it is nearly constant and cannot create predictability, but the level of excess returns is slightly understated. Total-return series would remove this limitation.
3. **Risk-free proxy** (call-money rate) is not a T-bill; sensitivity with the 3-month interbank rate and the RBI 91-day T-bill (to be supplied).
4. **Realised variance** from daily range data (Garman–Klass), not 5-minute returns: noisier, which biases the Bekaert–Hoerova variance premium toward weaker predictive power. Acknowledge as a limitation; upgrade if intraday data can be licensed.
5. Yahoo Finance mirrors of NSE series matched the NSE-derived series previously used (Bank Nifty max relative difference 1.2e-5; VIX identical on 2016–2026-03), so provenance risk is low, but disclose it and archive a snapshot with a hash.

## Possible data upgrades
- Nifty 50 / Bank Nifty total-return indices (free from niftyindices.com).
- RBI/FBIL 91-day T-bill monthly yield.
- Optional: NSE options bhavcopy or intraday index data to build model-free variance and a better realised variance.
