# Churn and retention model: high-level architecture

Project 1 of the AI and ML roadmap. Predict which KKBox subscribers will not renew, explain why, and turn the scores into a retention action list.

**Status:** data pipeline and EDA are built. Modelling is **not** started; section 5 is a proposal to discuss.

## 1. System view

```mermaid
flowchart LR
    A[Kaggle KKBox<br/>7 CSV files] --> B[Bronze<br/>typed Parquet, unchanged]
    B --> C[Silver<br/>cleaned tables]
    C --> D[Churn definition<br/>and cut-off dates]
    D --> E[EDA]
    E --> F[Gold<br/>point-in-time features]
    F --> G[Train and validate<br/>time-based split]
    G --> H[Explain<br/>SHAP]
    H --> I[Scoring job<br/>ranked list with reasons]
    I --> J[Dashboard<br/>expected revenue saved]
    classDef todo stroke-dasharray:5 5
    class F,G,H,I,J todo
```

Solid boxes are built. Dashed boxes are planned.

## 2. Stages

| # | stage | question it answers | where | status |
|---|---|---|---|---|
| 1 | Consolidation | What is each file, and did anything get lost? | `notebooks/01` | built |
| 2 | Cleaning | What is impossible or duplicated, and what rule fixes it? | `notebooks/02` | built |
| 3 | Churn definition and cut-off | What exactly do we predict, and when? | `notebooks/03` | built |
| 4 | EDA | Who churns, and which signals look useful? | `notebooks/04` | built |
| 5 | Feature engineering | Which numbers describe a user as of the cut-off? | `notebooks/05` | planned |
| 6 | Modelling | Which model ranks churners best and gives honest probabilities? | `notebooks/06` | planned |
| 7 | Threshold and business value | Who gets an offer? | `notebooks/07` | planned |
| 8 | Explanation and scoring | Why is this user at risk? | job + table | planned |
| 9 | Operations | Tracking (MLflow), API (FastAPI, Docker), monitoring | later | planned |

## 3. Data model

| table | grain | key |
|---|---|---|
| labels (`train`, `train_v2`) | user in one expiry month | `msno` |
| `members` | user | `msno` |
| `transactions` | payment or cancel | many per `msno` |
| `user_logs` | user per day | `msno`, `log_date` |
| gold features (planned) | user per cut-off | `cohort`, `msno` |

Tools: DuckDB over Parquet (runs on a laptop, streams the 30 GB log), pandas for the small results.

## 4. Time design

| role | cohort | features use data up to | label = no new purchase within 30 days of expiry in |
|---|---|---|---|
| train | `train.csv` | 2017-01-31 | February 2017 |
| validate | `train_v2.csv` | 2017-02-28 | March 2017 |

Two limits to remember:
* Most users are in both cohorts. That matches real use (scoring known customers again), but the score says little about brand-new users.
* With two cohorts there is one validation month and no untouched test month. Tuning many times on March will make its score optimistic. Option: build extra earlier cohorts (for example January 2017) from transactions, using the rule checked in notebook 03.

## 5. Model plan (proposal, decide after EDA on real data)

| order | model | why | role |
|---|---|---|---|
| 0 | Constant churn rate; simple rule "manual renewal = risk" | the floor any model must beat | reference |
| 1 | Logistic regression | simple, readable coefficients, usually well calibrated | **baseline** |
| 2 | LightGBM | handles missing values, categories and interactions; the roadmap notes the winning entry used gradient boosting | **main candidate** |
| 3 | CatBoost | strong with categorical columns | optional comparison |

Not planned: deep networks (more work, rarely better on tables like this) and SMOTE (distorts probabilities; try class weights only if needed).

**Metrics:** PR-AUC (primary, compare against the churn rate), log loss and a calibration curve (are the probabilities true?), ROC-AUC (secondary). Not accuracy.

**Threshold:** from money, not 0.5. Contact a user when
`P(churn) × P(offer saves them) × customer value > offer cost`.
The save rate and costs are business assumptions; this data cannot tell us them. Who *can be saved* (uplift) needs an experiment with a control group.

## 6. Decisions you own

| decision | current choice | your call |
|---|---|---|
| churn definition | no non-cancel purchase within 30 days of expiry (train on the official label) | |
| cut-off | last day of the month before expiry | |
| validation split | train February, validate March | |
| age range kept | 10 to 90 | |
| exact duplicate payments | removed | |
| threshold | not set | |

## 7. Risk note
* **Leakage:** features use data on or before the cut-off only; notebook 04 tests this for transactions and logs. `members` has no timestamp per attribute, so we cannot verify when profile values were entered.
* **Fairness:** age, gender and city can steer who receives offers. Compare model quality across these groups, and consider leaving them out.
* **Privacy:** `msno` is an anonymised id. Competition data is not committed to git or shared.
* **Drift:** prices, plans and behaviour from 2017 will not hold forever; a live system needs monitoring and retraining.

## 8. Folders

```
data/{real,practice}/{raw,bronze,silver,gold}/   not in git
notebooks/   01 to 04
scripts/     download_data.py, make_practice_data.py
src/         common.py (paths, checks, charts)
```
