# Deviations from the locked protocol (PREREGISTRATION v1.0)

## D1 — 2026-11-29T21:13:32+05:30
**What:** `engine.py` elastic-net inner cross-validation: number of TimeSeriesSplit folds reduced from 5 to the largest k in (4, 3, 2) that is feasible, ONLY when 5 gapped folds are impossible.
**Why:** the first confirmatory run crashed (ValueError: too many splits for 62 samples with gap = 12) at h = 12 for the earliest origins, before any result file was written. No outcome had been seen, so the change cannot depend on results.
**Scope:** affects only the elastic-net model (S3, S5) at early origins for large h; the primary hypothesis H1 (OLS) and all OLS/combination/boosting results are unaffected.
**New engine.py sha256:** b2236231552b9bfd3ad7c6df28cd3cb5e8e6ea6894f6e05fb8ff72553ff5ab86
