# India VIX Out-of-Sample Return Forecasting

**Pre-registered research software · Python · Reproducible forecasting study**

Code, locked protocol and results for a pre-registered, out-of-sample evaluation of whether the **India VIX** (the volatility index computed from Nifty 50 options) forecasts excess returns of Indian equity indices. Linear and machine-learning forecasters are compared against the historical-mean benchmark, with dependence-robust inference, multiple-testing control, a power analysis and an economic-value test.

**New here? Start with the [results summary](docs/RESULTS.md)** and the [locked protocol](docs/PREREGISTRATION.md).

**Prakash Ukhalkar** · Educator · Mentor · Machine Learning, AI & Innovation  
Assistant Professor (MCA), PCCoE, Pune

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Prakash%20Ukhalkar-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/prakash-ukhalkar) [![GitHub](https://img.shields.io/badge/GitHub-prakash--ukhalkar-181717?logo=github&logoColor=white)](https://github.com/prakash-ukhalkar) [![Website](https://img.shields.io/badge/Website-prakash--ukhalkar.github.io-0B2E59?logo=githubpages&logoColor=white)](https://prakash-ukhalkar.github.io) [![ORCID](https://img.shields.io/badge/ORCID-0000--0002--0452--6574-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0002-0452-6574)  
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24787856.svg)](https://doi.org/10.5281/zenodo.24787856) [![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/) [![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/) [![Pre-registered](https://img.shields.io/badge/protocol-pre--registered%20%26%20hash--locked-2E7D32)](docs/PREREGISTRATION.md) [![License](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

---

## Study at a glance

| Item | Description |
|---|---|
| Question | Does the India VIX forecast Indian equity excess returns out of sample, better than the expanding historical mean? |
| Data | Daily India VIX (from 2008), Nifty 50 and ten other NSE indices, US VIX, USD/INR, Brent; monthly sample December 2009 to October 2026 |
| Primary hypothesis | Log VIX forecasts next-month Nifty 50 excess returns with a positive sign (Clark-West one-sided test, 5%) |
| Forecasters | Historical mean (benchmark), OLS on log VIX and on the variance premium, two-variable OLS, combination, elastic net, gradient boosting |
| Evaluation | Out-of-sample R², Clark-West tests, IVX inference in an unseen confirmation window, Holm and Romano-Wolf corrections, mean-variance economic value |
| Horizons and scope | 1, 3, 6 and 12 months; 11 Indian indices |

**Key results**

| Result | Value |
|---|---|
| Primary test (Nifty 50, log VIX, 1 month, 129 out-of-sample months) | R²<sub>OS</sub> = +0.65% (95% CI −8.3% to 6.8%), Clark-West p = 0.086: **not confirmed** |
| Unseen confirmation window (2009-12 to 2015-12) | IVX slope +0.046 (t = 1.91, one-sided p = 0.028): sign supported |
| Machine learning | Gradient boosting −11% to −38% R²<sub>OS</sub>; elastic net collapses to the mean |
| Eleven indices pooled | R²<sub>OS</sub> = −1.3% (Clark-West p = 0.25) |
| Power of the design | ≈ 39% for a true R² of 2% at the 1-month horizon |

Full tables are in [`results/confirmatory/`](results/confirmatory/) and [`docs/RESULTS.md`](docs/RESULTS.md).

## How to use this repository

1. **Create an environment and install the packages:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
2. **Download the public data and build the monthly datasets:**
   ```bash
   python scripts/01_data_availability_check.py   # Yahoo Finance and FRED series -> data/raw/
   python scripts/06_build_all_monthly.py         # monthly predictors and targets -> data/processed/
   ```
3. **Reproduce the analysis:**
   ```bash
   python scripts/03_power_simulation.py          # power analysis (a few minutes)
   python scripts/07_run_confirmatory.py          # the pre-registered confirmatory analysis
   python scripts/09_make_tables_figures.py       # tables and figures -> output/
   ```
4. **Run the tests:**
   ```bash
   python -m pytest -q tests
   ```

## Repository structure

```text
.
├── README.md                     <- you are here
├── LICENSE                       <- MIT
├── CITATION.cff                  <- how to cite this software
├── requirements.txt              <- Python packages
├── .gitattributes                <- byte-exact storage so recorded hashes verify everywhere
├── docs/
│   ├── PREREGISTRATION.md        <- locked protocol v1.0
│   ├── LOCK.txt                  <- SHA-256 of the protocol and code at lock time
│   ├── DEVIATIONS.md             <- logged deviation (D1) and updated engine hash
│   ├── DATA_AVAILABILITY.md      <- sources, coverage and data limitations
│   └── RESULTS.md                <- results summary
├── src/vixfc/
│   ├── data.py                   <- monthly dataset builder, real-time HAR expected variance
│   └── engine.py                 <- forecasts, Clark-West, IVX, economic value, Holm, Romano-Wolf
├── scripts/                      <- 01 data · 02/06 datasets · 03 power · 07 confirmatory · 08/09 figures and tables
├── tests/                        <- causality, size/power and inference tests on synthetic data
├── data/processed/               <- derived monthly datasets (raw series are downloaded, not stored)
└── results/                      <- confirmatory outputs, power simulation, input-data hashes
```

## Pre-registration and integrity

* The protocol was **written and hash-locked on 2026-11-29 before the confirmatory run**; [`docs/LOCK.txt`](docs/LOCK.txt) records its SHA-256 and that of the code.
* One deviation (D1, elastic-net cross-validation folds at early origins) arose before any result was seen; it is logged in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).
* Verify the files yourself:
  ```bash
  sha256sum docs/PREREGISTRATION.md src/vixfc/data.py src/vixfc/engine.py      # Windows: certutil -hashfile <file> SHA256
  ```
* The hashes verify the protocol text and code; the public timestamp of this repository and its archive is the release date.

## Data

All inputs are public: index levels and the India VIX from Yahoo Finance, and the risk-free proxy from FRED. Raw third-party series are **not redistributed**; the scripts download them, and [`results/data_hashes.json`](results/data_hashes.json) records the inputs behind the reported results. Providers may revise history, so a fresh download can differ slightly.

## Important note

This repository is **research software**. Nothing in it is investment advice, and the forecasting rules are not trading recommendations.

## Citation

If you use this software, please cite the archived release:

> Ukhalkar, P. (2026). *India VIX out-of-sample return forecasting* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24787857

To cite all versions, use the concept DOI [10.5281/zenodo.24787856](https://doi.org/10.5281/zenodo.24787856). GitHub's *Cite this repository* button in the About sidebar provides the same information from [`CITATION.cff`](CITATION.cff).

## License

Source code is licensed under the **MIT License**. Derived data files are provided for replication; the underlying series belong to their providers. See [LICENSE](LICENSE).

---

<div align="center">

### Prakash Ukhalkar
**Educator · Mentor · Machine Learning, AI & Innovation**  
Assistant Professor (MCA), PCCoE, Pune

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Prakash%20Ukhalkar-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/prakash-ukhalkar) [![GitHub](https://img.shields.io/badge/GitHub-prakash--ukhalkar-181717?logo=github&logoColor=white)](https://github.com/prakash-ukhalkar) [![Website](https://img.shields.io/badge/Website-prakash--ukhalkar.github.io-0B2E59?logo=githubpages&logoColor=white)](https://prakash-ukhalkar.github.io)

*India VIX Out-of-Sample Return Forecasting · Pre-registered research software*  
© 2026 Prakash Ukhalkar

[![License](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

</div>
