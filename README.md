# India VIX out-of-sample return forecasting

Pre-registered, out-of-sample evaluation of whether the India VIX (the volatility index computed from Nifty 50 options) forecasts excess returns of Indian equity indices,
comparing linear and machine-learning forecasters against the historical-mean benchmark, with multiplicity control, power analysis and an economic-value test.

Author: Prakash Ukhalkar, Pimpri Chinchwad College of Engineering, Pune, India.

## Contents
| Path | Content |
|---|---|
| `docs/PREREGISTRATION.md`, `docs/LOCK.txt` | locked protocol v1.0 and its SHA-256 (plus code hashes at lock time) |
| `docs/DEVIATIONS.md` | the one logged deviation (D1) |
| `docs/RESULTS.md`, `results/confirmatory/` | confirmatory results (run once) |
| `docs/DATA_AVAILABILITY.md` | data sources, coverage and limitations |
| `src/vixfc/` | data builder (real-time daily-HAR expected variance) and estimation engine (out-of-sample forecasts, Clark-West, IVX, economic value, Holm, Romano-Wolf) |
| `scripts/` | 01 download/audit, 02/06 monthly datasets, 03 power simulation, 07 confirmatory run, 08/09 figures and tables |
| `tests/` | causality, size/power and inference tests on synthetic data |
| `data/processed/` | derived monthly predictor/target files |

## Reproduce (Python 3.10+)
```
pip install -r requirements.txt
python scripts/01_data_availability_check.py   # downloads public Yahoo Finance and FRED series into data/raw/
python scripts/06_build_all_monthly.py
python scripts/03_power_simulation.py
python scripts/07_run_confirmatory.py          # the pre-registered confirmatory analysis
python scripts/09_make_tables_figures.py       # tables and figures, written to output/
python -m pytest -q tests
```
Data providers may revise history; `results/data_hashes.json` records the inputs behind the reported results. Raw third-party data are not redistributed.

## Verifying the protocol
`docs/LOCK.txt` records the SHA-256 of `docs/PREREGISTRATION.md` at lock time (2026-11-29, before the confirmatory run); `docs/DEVIATIONS.md` records the engine hash after deviation D1.
Check with `sha256sum docs/PREREGISTRATION.md src/vixfc/data.py src/vixfc/engine.py` (or `certutil -hashfile <file> SHA256` on Windows).
The hash verifies the protocol text; the public timestamp of this archive is its release date.

## Licence
Code: MIT (see `LICENSE`). Derived data files are provided for replication; the underlying series belong to their providers (Yahoo Finance, FRED).
