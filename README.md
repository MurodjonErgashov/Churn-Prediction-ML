# Churn prediction (KKBox)

Who will not renew their subscription? See [ARCHITECTURE.md](ARCHITECTURE.md) for the design. Covers cleaning, EDA, features, models and a web report.

## Setup
```bash
uv sync
```
On macOS without Homebrew, if `import lightgbm` fails on `libomp.dylib`:
```bash
uv run python scripts/fix_lightgbm_mac.py
```

## Get the data

**Real data** (needs a free Kaggle account, about 60 GB of free disk):
1. Accept the rules at https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules
2. `uv run kaggle auth login`
3. `uv run python scripts/download_data.py`

**Practice data** (synthetic, a few seconds, for learning the steps):
```bash
uv run python scripts/make_practice_data.py
```
The patterns in it are invented. Never report its numbers.

The notebooks use the real files automatically once all seven are present. `CHURN_DATA=practice` forces practice mode.

## Run
```bash
uv run jupyter lab
```
In VS Code, pick the kernel from `.venv`. Run in order:

| notebook | you learn |
|---|---|
| `01_data_consolidation` | file grains, Parquet, reconciliation, keys, join coverage |
| `02_data_cleaning` | measure, decide, apply, test |
| `03_churn_definition_and_cutoff` | target, cut-off, leakage, censoring |
| `04_eda` | hypotheses, churn by group, signal strength, drift |
| `05_feature_engineering` | point-in-time features, future-deletion leakage test |
| `06_modeling` | cross-validation, baselines, final test month, fairness |
| `07_decision_and_explanation` | threshold from cost, SHAP themes, retention list |

## Web report
```bash
uv run python scripts/build_app.py
open app/index.html
```
One self-contained file. It contains user ids, so do not publish a report built from competition data.

Each step is explained, run and then tested:
* `RULE HOLDS`: must be true, otherwise the notebook stops.
* `CONFIRMED` / `NOT CONFIRMED`: a belief about the data. "Not confirmed" is a finding.

The saved outputs come from **practice data**. After the download, rerun all seven, rebuild the report and reread the findings. The real-data run has not been tried yet, so expect the first pass to be slow and possibly to need fixes.
