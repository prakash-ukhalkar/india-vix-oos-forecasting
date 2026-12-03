# Pre-registration v1.0 — LOCKED (hash in `docs/LOCK.txt`)

Locked 2026-11-29 **before** any predictor–return relationship was computed on real data (only data coverage, a power simulation on synthetic returns,
and engine tests on synthetic data had been run). Supersedes the v0.1 draft and the A+ proposal (dropped: required NSE option files that cannot be obtained legitimately).
Registry: the lead author should deposit this file and `LOCK.txt` on a public registry (OSF Registries is free and self-service) before/when posting the preprint; the SHA-256 lets anyone verify it is unchanged.

## 1. Title
*Does the India VIX forecast Indian equity returns out of sample? A pre-specified test across indices, horizons and model classes.*

## 2. Hypotheses
**Primary (H1; one test; α = 0.05):** log of end-of-month India VIX predicts Nifty 50 excess returns over the next month (h = 1) with a **positive** sign, and the forecast has a positive out-of-sample R² against the expanding historical mean
(Clark–West one-sided p < 0.05), evaluation window 2016-01 → latest available month.
**Secondary families (multiplicity in §7):**
- S1 horizons h ∈ {3, 6, 12} for log VIX (Nifty 50).
- S2 variance premium (VP) and the two-variable model; combination forecast (Nifty 50, all h).
- S3 elastic net and shallow gradient boosting vs the best single predictor (Nifty 50 and Bank Nifty, all h).
- S4 other indices at h = 1 with log VIX: Bank Nifty, Next 50, IT, Pharma, FMCG, Energy, PSU Bank, Auto, Metal, Realty (each needs ≥ 60 complete months before its first OOS forecast, so sector indices start in 2017); per-index and pooled.
- S5 economic value at h = 1 (certainty-equivalent gain; Sharpe difference) for log VIX, VP, two-variable, combination, elastic net, boosting on Nifty 50.
Non-rejection is reported as "no detectable predictability at the stated power" (minimum detectable effects: `results/power_simulation.csv`), never as proof of absence.

## 3. Prior exposure and sample partition (disclosure)
In an earlier, separate project (ML direction classification, 2018–2026 data) the authors observed post hoc that 21-day forward returns of Nifty 50 / Bank Nifty were higher after High-VIX days (+2.1 to +2.5 pp; 8 of 8 years).
The **positive sign in H1 is therefore not blind** and 2016–2026 is *exposed*. Clean elements:
| Window | Months | Status | Use |
|---|---|---|---|
| 2009-12 → 2015-12 | 73 | **Unseen** (no predictor–return relation computed) | initial estimation window; **C1 in-sample confirmation** (targets realised by 2015-12) |
| 2016-01 → latest | ~130 | **Exposed** | primary OOS evaluation window |
| 2026-12-01 → onward | accrues | **Prospective** | supplementary tranche reported at ≥ 12 months |
H1 counts as **confirmed** only if the OOS result holds (CW p < 0.05, OOS R² > 0) **and** C1 shows a positive IVX slope for log VIX at h = 1 with one-sided p < 0.05. Otherwise it is reported as "suggestive / not confirmed".

## 4. Data (frozen; see `docs/DATA_AVAILABILITY.md`)
Month-end observations (last trading day). Target y_{t,h} = log price change over (t, t+h] minus cumulative monthly risk-free (India call-money rate, FRED IRSTCI01INM156N, proxy). **Price indices** (total-return series not obtainable by the authors).
Predictors known at month-end t: log VIX; VP = (VIX/100)²/12 − EV, EV = real-time daily-HAR forecast of next-22-day Garman–Klass variance (expanding window ≥ 500 daily obs, rows whose target closed by t);
controls (multi-predictor models only): US log VIX, USD/INR 3-month change, Brent 3-month change, 12-month momentum. Yahoo Finance/FRED sources; raw snapshot hashed at run time (`results/data_hashes.json`).

## 5. Models (no tuning on OOS data)
M0 expanding historical mean. OLS: log VIX; VP; log VIX + VP. Combination = mean(OLS log VIX, OLS VP). Elastic net on all six predictors (l1_ratio ∈ {0.1, 0.5, 0.9}, 20 alphas, 5-fold TimeSeriesSplit with gap = h inside training data).
Gradient boosting (100 trees, depth 2, lr 0.05, subsample 0.7, seed 2026). Re-estimated every month using only targets realised by the origin (rows j ≤ i − h). First OOS origin 2016-01 (minimum 24 training rows; ≥ 60 complete months for indices with later start).

## 6. Evaluation
OOS R² vs M0 (95% CI: circular block bootstrap, block 12, B = 2,000). Clark–West test: loss differential f_t, Newey–West t with h lags, one-sided normal p.
Economic value (h = 1): mean-variance weight w = clip(forecast / (γ σ̂²), 0, 1.5), γ = 3, σ̂² = 60-month rolling variance of past monthly excess returns, cost 10 bps × |Δw|; CER gain (annualised %) and Sharpe difference (circular block bootstrap, block 6, B = 10,000).
C1 (unseen window): OLS slope with Newey–West t, **IVX** slope/t (Kostakis et al. 2015; c_z = −1, δ = 0.95), Stambaugh-adjusted slope (h = 1), circular block-bootstrap slope CI (block 6, B = 5,000), for log VIX and VP at h ∈ {1, 3, 6, 12}, Nifty 50 and Bank Nifty.

## 7. Multiple testing
H1: α = 0.05, unadjusted (single primary). Holm within each of S1, S2, S4, S5 (S4: per-index tests). Romano–Wolf step-down (stationary/circular block bootstrap, block 12, B = 5,000) across the model family at each horizon for Nifty 50, on common dates.
All tests run are reported, including those that fail.

## 8. Pre-listed robustness
Exclude 2020; 3-month interbank rate as risk-free (from 2011-11; FRED INDIR3TIB01STM); Campbell–Thompson restriction (negative forecasts set to 0); initial-window variation (first OOS origin 2015-01 and 2017-01).

## 9. Deviations and honesty rules
Any change after lock goes into `docs/DEVIATIONS.md` (date, reason). Analyses not listed here are labelled *exploratory*. Null and negative results get equal prominence. Code and data download scripts will be released.

## 10. Limitations stated in advance
~17 years of monthly data; price (not total-return) index; call-money proxy for the risk-free rate; range-based (not intraday) realised variance (biases the variance-premium predictor toward weaker performance);
Yahoo/FRED mirrors; the sign of H1 is informed by previously seen data (§3); the number of independent High-VIX episodes at monthly frequency is small; results for 2016+ are partially exposed.
