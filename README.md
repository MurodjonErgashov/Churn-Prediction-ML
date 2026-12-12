# Churn prediction (KKBox)

Who will not renew their subscription? See [ARCHITECTURE.md](ARCHITECTURE.md) for the design. Current stage: **EDA**, no model yet.

## Setup
```bash
uv sync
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

Each step is explained, run and then tested:
* `RULE HOLDS`: must be true, otherwise the notebook stops.
* `CONFIRMED` / `NOT CONFIRMED`: a belief about the data. "Not confirmed" is a finding.

The saved outputs come from **practice data**. After the download, rerun all four and reread the findings. The real-data run has not been tried yet, so expect the first pass to be slow and possibly to need fixes.
