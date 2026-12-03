# Confirmatory results (run once, 2026-11-29; protocol locked first: `docs/LOCK.txt`; deviation D1 in `docs/DEVIATIONS.md`)

Files: `results/confirmatory/*.csv|json`, `results/data_hashes.json`, `plots/oos_csfe_and_indices.png`. Reproduce: `python scripts/06_build_all_monthly.py && python scripts/07_run_confirmatory.py && python scripts/08_figures.py` (≈ 2 min).

## Pre-registered verdict: **H1 NOT confirmed** (suggestive, underpowered)
| | Result |
|---|---|
| **H1 (OOS):** Nifty 50, log VIX, h = 1, 129 OOS months (2016-01 →) | OOS R² = **+0.65%** (95% CI −8.3% to +6.8%); Clark–West t = 1.37, one-sided **p = 0.086** → fails α = 0.05 |
| **C1 (unseen 2009-12 → 2015-12, n = 72):** IVX slope, log VIX, h = 1 | +0.046 per log-VIX unit (t = 1.91, one-sided **p = 0.028**) → passes; OLS 0.042 (t = 1.79); Stambaugh-adjusted 0.043; block-bootstrap 95% CI [0.009, 0.093] |
| Confirmation rule (needs both) | **Not confirmed** |

## Secondary (all multiplicity-adjusted as pre-registered)
- **S1 horizons (Nifty 50, log VIX):** OOS R² +2.9% (h = 3), +2.5% (h = 6), −8.0% (h = 12); CW p 0.096 / 0.143 / 0.535; Holm min 0.288 → none significant.
- **S2 variance premium / two-variable / combination:** nominal best ols_vp at h = 3 (R² +2.8%, CW p = 0.039) but Holm p = 0.47; at h = 6–12 large point estimates (R² 7–18%) with very wide CIs and CW p 0.05–0.20 → none significant after correction. Romano–Wolf (6 models) min adjusted p = 0.169.
- **S3 ML:** boosting is far *worse* than the mean (OOS R² −11% to −38%); elastic net collapses to the historical mean (R² ≈ 0 at most horizons). ML adds nothing in this sample. (Bank Nifty nominal CW rejections for boosting occur with negative R² and have Holm p ≥ 0.17: not evidence of skill.)
- **S4 indices (h = 1, log VIX):** per-index OOS R² from −4.4% (Realty) to +1.3% (FMCG); none significant after Holm; **pooled R² = −1.3%, CW p = 0.246** (11 indices).
- **S5 economic value (Nifty 50, h = 1, γ = 3, 10 bps cost):** CER gain +1.9% p.a. (log VIX), +1.0% (combination), +2.8% (boosting); Sharpe difference vs the historical-mean rule +0.52 for log VIX (95% CI −0.05 to +1.32; one-sided bootstrap p = 0.036), but Holm p = 0.21 → not significant. The benchmark's Sharpe is −0.24, so the gain partly reflects a poor benchmark rule in this window.
- **Robustness of H1 (baseline p = 0.086):** excluding 2020 → R² −1.6%, p = 0.198; Campbell–Thompson non-negative forecasts → R² +3.9%, p = 0.011; first origin 2015-01 → +1.6%, p = 0.041; 2017-01 → +0.5%, p = 0.103; interbank risk-free → +0.5%, p = 0.101. Evidence depends on specification and on 2020; none of the robustness cells is a registered primary.
- **Other horizons in the unseen window (C1, no registered threshold):** positive log-VIX slopes at every horizon; IVX p = 0.008 (h = 6), < 0.001 (h = 12) for Nifty 50, 0.001 (h = 12) for Bank Nifty, but bootstrap CIs at h = 12 include zero (Nifty 50) and only 61–72 overlapping monthly observations → exploratory.

## Honest reading
1. The direction is consistently positive (higher VIX → higher subsequent returns) in the unseen 2009–2015 window and weakly so out of sample, but **out-of-sample evidence is not statistically reliable**: R² ≈ 0–3% with intervals spanning ±7–8% at h = 1.
2. The simulation (`results/power_simulation.csv`) says this design has only ~39% power for a true R² of 2% (h = 1) — a non-rejection is partly lack of power, as pre-registered.
3. ML does not help; simple models are no worse than complex ones, consistent with the Goyal–Welch tradition.
4. Nothing here supports a trading claim.
