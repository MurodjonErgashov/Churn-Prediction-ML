"""Shared plumbing for the notebooks: paths, database connection, checks, charts.

Data logic (cleaning rules, churn definition, cut-offs) deliberately lives in the
notebooks, not here, so that you read it in the place where it is explained.
"""

import os
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILES = [
    "train.csv", "train_v2.csv", "members_v3.csv", "transactions.csv",
    "transactions_v2.csv", "user_logs.csv", "user_logs_v2.csv",
]


def _pick_mode():
    """Use real KKBox files when all of them are present, otherwise practice data."""
    forced = os.environ.get("CHURN_DATA")
    if forced:
        if forced not in ("real", "practice"):
            raise ValueError("CHURN_DATA must be 'real' or 'practice'")
        return forced
    # Accept the bronze copy too, so raw CSVs may be deleted to free disk space.
    real = ROOT / "data" / "real"
    have = lambda f: (real / "raw" / f).exists() or (
        real / "bronze" / f.replace(".csv", ".parquet")).exists()
    return "real" if all(have(f) for f in RAW_FILES) else "practice"


MODE = _pick_mode()
DATA = ROOT / "data" / MODE
RAW, BRONZE, SILVER, GOLD = (DATA / d for d in ("raw", "bronze", "silver", "gold"))


def start():
    """Print which data is in use and return a DuckDB connection."""
    for d in (BRONZE, SILVER, GOLD, DATA / "tmp"):
        d.mkdir(parents=True, exist_ok=True)
    if MODE == "practice":
        print("⚠️  PRACTICE DATA: synthetic users, NOT KKBox customers.")
        print("    Use it to learn the steps. Do not quote any number below as a finding.")
    else:
        print("✅ REAL DATA: KKBox competition files.")
    con = duckdb.connect()
    con.sql("SET memory_limit='10GB'")
    con.sql(f"SET temp_directory='{sql_path(DATA / 'tmp')}'")
    con.sql("SET preserve_insertion_order=false")
    con.sql("SET enable_progress_bar=false")
    pd.set_option("display.max_columns", 40, "display.width", 160)
    _style()
    return con


def sql_path(p):
    """Escape a path for use inside a quoted SQL string."""
    return str(p).replace("'", "''")


# --- checks -----------------------------------------------------------------

def check(rule, ok, detail=""):
    """A rule that MUST hold. If it fails the pipeline is wrong, so stop."""
    if not bool(ok):
        raise AssertionError(f"❌ {rule} {detail}")
    print(f"✅ RULE HOLDS   {rule}" + (f"  ({detail})" if detail else ""))


def claim(text, ok, detail=""):
    """A belief about the data. It may be wrong, and that is a finding, not an error."""
    tag = "🔎 CONFIRMED    " if bool(ok) else "❗ NOT CONFIRMED"
    print(f"{tag} {text}" + (f"  ({detail})" if detail else ""))


def auc(feature, target):
    """Chance that a random churner has a higher value than a random non-churner.

    0.5 = no information. Missing values are dropped. Computed from ranks.
    """
    d = pd.DataFrame({"x": pd.to_numeric(feature).astype(float), "y": target}).dropna()
    pos, neg = (d.y == 1).sum(), (d.y == 0).sum()
    if pos == 0 or neg == 0:
        return np.nan
    return (d.x.rank()[d.y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)


# --- charts -----------------------------------------------------------------

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
COHORT_COLORS = {"2017-02": BLUE, "2017-03": ORANGE}


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "figure.dpi": 110,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "font.size": 9, "legend.frameon": False,
        "xtick.major.size": 0, "ytick.major.size": 0,
    })


def finish(fig):
    """Stamp practice charts so a copied image still says what it is, then show."""
    if MODE == "practice":
        fig.text(0.995, 0.005, "simulated practice data", ha="right", va="bottom",
                 fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    plt.show()


def churn_table(df, by):
    """Users, churners, churn rate and a 95% Wilson interval for each group."""
    g = df.groupby(by, observed=True, dropna=False)["is_churn"].agg(users="size", churners="sum")
    g = g.reset_index()
    n, p, z = g.users, g.churners / g.users, 1.96
    mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return g.assign(churn_pct=100 * p, low=100 * (mid - half), high=100 * (mid + half))


def churn_bars(df, by, title, ax=None, min_users=30):
    """Bar chart of churn rate per group, with uncertainty and the overall average."""
    if df[by].isna().any():
        col = df[by] if isinstance(df[by].dtype, pd.CategoricalDtype) else df[by].astype("string").astype("category")
        if "unknown" not in col.cat.categories:
            col = col.cat.add_categories("unknown")
        df = df.assign(**{by: col.fillna("unknown")})
    t = churn_table(df, by)
    shown = t[t.users >= min_users].reset_index(drop=True)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = range(len(shown))
    ax.bar(x, shown.churn_pct, width=0.6, color=BLUE)
    err = [(shown.churn_pct - shown.low).clip(lower=0), (shown.high - shown.churn_pct).clip(lower=0)]
    ax.errorbar(x, shown.churn_pct, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    avg = 100 * df.is_churn.mean()
    ax.axhline(avg, color=MUTED, lw=1, ls="--", label=f"average {avg:.1f}%")
    for i, r in shown.iterrows():
        ax.text(i, r.high, f"{r.churn_pct:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x), [f"{v}\nn={n:,}" for v, n in zip(shown[by], shown.users)], fontsize=7.5)
    ax.set_ylim(0, max(shown.high.max(), avg) * 1.22)
    ax.set_ylabel("churn rate, %")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    if own:
        finish(fig)
    return t


# --- small SQL helpers --------------------------------------------------------

def pq(path):
    """SQL expression that reads a parquet file (or a glob of files)."""
    return f"read_parquet('{sql_path(path)}')"


def one(con, query):
    """First value of the first row: handy for counts used in checks."""
    return con.execute(query).fetchall()[0][0]
