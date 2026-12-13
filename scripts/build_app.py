"""Collect the notebook results into one self-contained page: app/index.html.

Run notebooks 01-07 first, then: uv run python scripts/build_app.py
The page holds no server code: open the file in a browser.
"""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import BRONZE, GOLD, MODE, SILVER, auc, churn_table, one, pq, start  # noqa: E402
from model_utils import FEATURES, LABELS  # noqa: E402


def data_facts(con):
    files = [{"file": p.stem + ".csv", "rows": one(con, f"SELECT count(*) FROM {pq(p)}")}
             for p in sorted(BRONZE.glob("*.parquet"))]
    tx = f"(SELECT * FROM {pq(BRONZE / 'transactions.parquet')} UNION ALL SELECT * FROM {pq(BRONZE / 'transactions_v2.parquet')})"
    logs = f"(SELECT * FROM {pq(BRONZE / 'user_logs.parquet')} UNION ALL SELECT * FROM {pq(BRONZE / 'user_logs_v2.parquet')})"
    members = pq(BRONZE / "members_v3.parquet")
    cleaning = [
        {"problem": "Payments identical in every column", "rule": "Keep one",
         "rows": one(con, f"SELECT count(*) FROM {tx}") - one(con, f"SELECT count(*) FROM {pq(SILVER / 'transactions.parquet')}")},
        {"problem": "Expiry date is a placeholder (before 2004 or after 2019)", "rule": "Set to missing",
         "rows": one(con, f"SELECT count(*) FROM {tx} WHERE membership_expire_date NOT BETWEEN 20040101 AND 20191231")},
        {"problem": "Age missing or outside 10 to 90", "rule": "Set to missing, add an 'age filled in' flag",
         "rows": one(con, f"SELECT count(*) FROM {members} WHERE bd NOT BETWEEN 10 AND 90")},
        {"problem": "Gender not filled in", "rule": "Category 'unknown'",
         "rows": one(con, f"SELECT count(*) FROM {members} WHERE gender IS NULL")},
        {"problem": "Listening time negative or over 24 hours", "rule": "Set to missing, keep the day",
         "rows": one(con, f"SELECT count(*) FROM {logs} WHERE total_secs < 0 OR total_secs > 86400")},
    ]
    return {"files": files, "cleaning": cleaning}


def notebook_checks():
    """Read the test results straight from the executed notebooks."""
    tags = {"✅ RULE HOLDS": "rule", "🔎 CONFIRMED": "confirmed", "❗ NOT CONFIRMED": "not"}
    out = []
    for path in sorted((ROOT / "notebooks").glob("0*.ipynb")):
        for cell in json.loads(path.read_text())["cells"]:
            for output in cell.get("outputs", []):
                for line in "".join(output.get("text", "")).splitlines():
                    for tag, kind in tags.items():
                        if line.startswith(tag):
                            out.append({"notebook": path.stem, "kind": kind, "text": line[len(tag):].strip()})
    return out


def eda_block(con):
    eda = pd.read_parquet(GOLD / "eda_base.parquet")
    eda = eda[eda.cohort == "2017-02"].copy()

    def groups(title, series, order=None, note=""):
        d = pd.DataFrame({"g": series.astype("string").fillna("unknown"), "is_churn": eda.is_churn})
        t = churn_table(d, "g").set_index("g")
        order = [o for o in (order or sorted(t.index)) if o in t.index and t.users[o] >= 30]
        if "unknown" in t.index and "unknown" not in order and t.users["unknown"] >= 30:
            order.append("unknown")
        return {"title": title, "note": note, "rows": [
            {"label": o, "users": int(t.users[o]), "pct": float(t.churn_pct[o]),
             "low": float(t.low[o]), "high": float(t.high[o])} for o in order]}

    activity = ["none", "1-5", "6-10", "11-20", "21-30"]
    change = ["big drop", "drop", "stable", "rise", "big rise"]
    tenure = ["<6 months", "6-12 months", "1-2 years", "2-4 years", "4+ years"]
    charts = [
        groups("Auto-renew setting", eda.is_auto_renew.map({1: "auto-renew", 0: "manual"}),
               note="Manual payers must choose to pay again every time."),
        groups("Last action before the cut-off", eda.last_is_cancel.map({1: "cancel", 0: "purchase"})),
        groups("Active days, last 30", pd.cut(eda.active_days_30, [-1, 0, 5, 10, 20, 30], labels=activity), activity),
        groups("Change against the 30 days before", pd.cut(eda.active_days_change, [-31, -8, -3, 2, 7, 30], labels=change), change),
        groups("Time since registration", pd.cut(eda.tenure_days, [-1, 180, 365, 730, 1460, np.inf], labels=tenure), tenure),
        groups("Latest plan length, days",
               pd.cut(eda.payment_plan_days, [-1, 0, 29, 31, 180, np.inf], labels=["0", "1-29", "30-31", "32-180", "181+"]),
               ["0", "1-29", "30-31", "32-180", "181+"]),
    ]
    con.register("flags", eda[["msno", "is_churn"]])
    daily = con.sql(f"""SELECT date_diff('day', DATE '2017-01-31', log_date) AS day, f.is_churn, count(*) AS n
                        FROM {pq(SILVER / 'user_logs' / '*.parquet')} JOIN flags f USING (msno)
                        WHERE log_date > DATE '2017-01-31' - 60 AND log_date <= DATE '2017-01-31'
                        GROUP BY 1, 2""").df()
    size = eda.is_churn.value_counts()
    daily["pct"] = 100 * daily.n / daily.is_churn.map(size)
    wide = daily.pivot(index="day", columns="is_churn", values="pct").sort_index().fillna(0)
    features = pd.read_parquet(GOLD / "features.parquet")
    features = features[features.cohort == "2017-02"]
    signal = [{"label": LABELS[f], "auc": float(auc(features[f], features.is_churn))}
              for f in FEATURES if f not in ("gender", "city", "registered_via", "payment_method_id")
              and features[f].nunique() > 1]
    signal = sorted(signal, key=lambda r: -abs(r["auc"] - 0.5))[:10]
    return {"users": len(eda), "churn": float(eda.is_churn.mean()), "charts": charts, "signal": signal,
            "daily": {"day": [int(d) for d in wide.index], "stayed": wide[0].round(2).tolist(),
                      "churned": wide[1].round(2).tolist()}}


def decision_block():
    model = GOLD / "model"
    scores = pd.read_parquet(model / "scores.parquet")
    bins = np.minimum((scores.p * 1000).astype(int), 999)
    hist = scores.groupby(bins).is_churn.agg(["size", "sum"]).reindex(range(1000), fill_value=0)
    top = pd.read_parquet(model / "retention_list.parquet").head(200)
    rows = [{**r, "reasons": [dict(x) for x in r["reasons"]]} for r in top.to_dict("records")]
    return {**json.loads((model / "decision.json").read_text()),
            "hist": {"users": hist["size"].tolist(), "churners": hist["sum"].tolist()}, "list": rows}


def main():
    needed = [GOLD / "eda_base.parquet", GOLD / "features.parquet", GOLD / "model" / "results.json",
              GOLD / "model" / "decision.json"]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        sys.exit("Run the notebooks first. Missing: " + ", ".join(missing))
    con = start()
    payload = {"mode": MODE, "built": date.today().isoformat(), "data": data_facts(con),
               "checks": notebook_checks(), "eda": eda_block(con),
               "model": json.loads((GOLD / "model" / "results.json").read_text()), "decision": decision_block()}
    if payload["model"]["mode"] != MODE:
        sys.exit("Model results come from different data. Rerun notebooks 05-07.")
    # "<" is escaped so that no value can close the <script> tag early.
    text = json.dumps(payload, allow_nan=False, default=lambda o: o.item()).replace("<", "\\u003c")
    html = (ROOT / "app" / "template.html").read_text().replace("__DATA__", text)
    (ROOT / "app" / "index.html").write_text(html)
    print(f"wrote app/index.html ({len(html) / 1e3:.0f} KB, {MODE} data)")


if __name__ == "__main__":
    main()
