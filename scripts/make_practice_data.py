"""Create SYNTHETIC data with the same files and columns as the KKBox competition.

Purpose: run and learn the notebooks before the real download is ready.
The patterns here are invented (see `stop_probability`), so anything the EDA
"finds" was put in by this script. Never present these numbers as results.

Run: uv run python scripts/make_practice_data.py
"""

import base64
import hashlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "practice" / "raw"
N_USERS = 15_000
SIM_END = date(2017, 5, 15)       # simulate past March so March labels can be computed
EXPORT_END = date(2017, 3, 31)    # the competition files stop here
V1_END = date(2017, 2, 28)        # *.csv stops here, *_v2.csv holds March
LOG_START = date(2016, 10, 1)
COHORTS = {"train": (date(2017, 1, 31), date(2017, 2, 28)),
           "train_v2": (date(2017, 2, 28), date(2017, 3, 31))}
rng = np.random.default_rng(42)


def ymd(d):
    return d.year * 10000 + d.month * 100 + d.day


def user_id(i):
    return base64.b64encode(hashlib.sha256(f"practice-{i}".encode()).digest()).decode()


def stop_probability(auto, engagement, tenure_days, discount):
    """Invented chance that a user stops at each renewal."""
    p = 0.055 if auto else 0.30
    p *= 1.9 - 1.5 * engagement
    p *= 1.5 if tenure_days < 180 else 0.85
    p *= 1.3 if discount else 1.0
    return min(p, 0.6)


def simulate_user(i):
    u = user_id(i)
    reg = date(2017, 1, 25) - timedelta(days=int(min(rng.exponential(900), 4500)))
    auto = rng.random() < 0.82
    engagement = rng.beta(2.2, 2.0)
    method = int(rng.choice([41, 40, 39, 37] if auto else [38, 32, 36, 29]))
    tx, spans = [], []
    day = max(reg, date(2015, 1, 1) + timedelta(days=int(rng.integers(0, 30))))
    start = day
    while day <= SIM_END:
        plan = 30 if rng.random() < 0.94 else int(rng.choice([7, 90, 180, 395]))
        price = {7: 35, 30: int(rng.choice([99, 149, 129], p=[.45, .45, .1])),
                 90: 447, 180: 894, 395: 1788}[plan]
        discount = rng.random() < 0.06
        expire = day + timedelta(days=plan)
        tx.append([u, method, plan, price, 0 if discount else price, int(auto), day, expire, 0])
        stops = rng.random() < stop_probability(auto, engagement, (day - start).days, discount)
        spans.append((day, expire, stops))
        if not stops:
            late = 0 if auto or rng.random() < 0.5 else int(rng.integers(1, 22))
            day = expire + timedelta(days=late)
            continue
        if rng.random() < 0.35:   # an explicit cancellation shortens the membership
            cancel = day + timedelta(days=int(rng.integers(1, plan)))
            new_end = cancel + timedelta(days=int(rng.integers(0, (expire - cancel).days + 1)))
            tx.append([u, method, plan, price, price, int(auto), cancel, new_end, 1])
        if rng.random() < 0.55:   # gone for good
            break
        day = expire + timedelta(days=30 + int(rng.exponential(70)))
    return u, reg, engagement, tx, spans


def simulate_logs(u, engagement, spans):
    rows = []
    for a, b, stops in spans:
        for k in range((b - a).days):
            d = a + timedelta(days=k)
            if d < LOG_START or d > EXPORT_END:
                continue
            fade = 1 - 0.65 * k / (b - a).days if stops else 1   # interest fades before leaving
            if rng.random() > (0.12 + 0.8 * engagement) * fade:
                continue
            full = int(rng.poisson(4 + 32 * engagement * fade))
            part = rng.poisson([3.0, 0.9, 0.6, 0.7])
            rows.append([u, ymd(d), *part.tolist(), full, int((full + part.sum()) * rng.uniform(.6, 1)),
                         round(full * 245 + part.sum() * 60 + rng.uniform(0, 100), 3)])
    return rows


def label(frame, cutoff, last):
    """Competition rule: churn if nothing is bought within 30 days of expiry."""
    known = frame[frame.d <= cutoff].sort_values(["msno", "d", "e"]).groupby("msno").tail(1)
    known = known[(known.e > cutoff) & (known.e <= last)]
    buys = frame[(frame.d > cutoff) & (frame.is_cancel == 0)].groupby("msno").d.min()
    nxt = known.msno.map(buys)
    gap = [(n - e).days if isinstance(n, date) else 9999 for n, e in zip(nxt, known.e)]
    return pd.DataFrame({"msno": known.msno, "is_churn": (np.array(gap) >= 30).astype(int)})


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    members, tx, logs = [], [], []
    for i in range(N_USERS):
        u, reg, eng, t, spans = simulate_user(i)
        age = int(np.clip(rng.normal(29, 9), 14, 75)) if rng.random() < 0.42 else 0
        gender = rng.choice(["male", "female"]) if rng.random() < 0.38 else None
        members.append([u, int(rng.choice([1, 13, 5, 4, 15, 22])), age, gender,
                        int(rng.choice([7, 9, 3, 4])), ymd(reg)])
        tx += t
        logs += simulate_logs(u, eng, spans)

    cols = ["msno", "payment_method_id", "payment_plan_days", "plan_list_price",
            "actual_amount_paid", "is_auto_renew", "d", "e", "is_cancel"]
    t = pd.DataFrame(tx, columns=cols)
    for name, (cutoff, last) in COHORTS.items():
        label(t, cutoff, last).to_csv(RAW / f"{name}.csv", index=False)

    # Dirt, so that the cleaning notebook has something to find.
    m = pd.DataFrame(members, columns=["msno", "city", "bd", "gender", "registered_via",
                                       "registration_init_time"])
    odd = rng.choice(len(m), 90, replace=False)
    m.loc[odd, "bd"] = rng.choice([-38, 117, 930, 2015], 90)
    m = m.sample(frac=0.89, random_state=1)            # some payers have no member profile
    m.to_csv(RAW / "members_v3.csv", index=False)

    t = t[t.d <= EXPORT_END].reset_index(drop=True)
    part = np.where(t.d <= V1_END, "transactions", "transactions_v2")
    t["transaction_date"], t["membership_expire_date"] = t.d.map(ymd), t.e.map(ymd)
    bad = rng.choice(len(t), 120, replace=False)
    t.loc[bad, "membership_expire_date"] = 19700101
    out = [c for c in cols if c not in ("d", "e", "is_cancel")] + [
        "transaction_date", "membership_expire_date", "is_cancel"]
    for name in ("transactions", "transactions_v2"):
        f = t.loc[part == name, out]
        pd.concat([f, f.sample(frac=0.004, random_state=2)]).to_csv(RAW / f"{name}.csv", index=False)

    g = pd.DataFrame(logs, columns=["msno", "date", "num_25", "num_50", "num_75", "num_985",
                                    "num_100", "num_unq", "total_secs"])
    g.loc[rng.choice(len(g), 300, replace=False), "total_secs"] = -9223372036854.775
    g.loc[rng.choice(len(g), 100, replace=False), "total_secs"] = 250_000.0
    v1 = g.date <= ymd(V1_END)
    g[v1].to_csv(RAW / "user_logs.csv", index=False)
    g[~v1].to_csv(RAW / "user_logs_v2.csv", index=False)

    for p in sorted(RAW.glob("*.csv")):
        print(f"{p.name:22} {p.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
