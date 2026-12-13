"""Model plumbing shared by notebooks 06 and 07: column lists, preparation, explanations."""

import numpy as np
import pandas as pd

CATEGORICAL = ["payment_method_id", "city", "registered_via", "gender"]

# Every model feature with the plain-language name a business reader sees.
LABELS = {
    "is_auto_renew": "Auto-renew switched on",
    "last_is_cancel": "Last action was a cancellation",
    "days_to_expiry": "Days until membership expires",
    "payment_plan_days": "Length of current plan (days)",
    "plan_list_price": "List price of current plan",
    "actual_amount_paid": "Amount paid last time",
    "discount": "Discount on last payment",
    "price_per_day": "Price per day",
    "payment_method_id": "Payment method",
    "n_tx": "Number of past transactions",
    "n_cancel": "Number of past cancellations",
    "auto_renew_share": "Share of payments on auto-renew",
    "discount_share": "Share of payments discounted",
    "max_gap_days": "Longest break between renewals",
    "n_late": "Number of late renewals",
    "days_since_first_tx": "Days as a paying customer",
    "days_since_last_tx": "Days since last payment",
    "active_days_7": "Active days, last 7",
    "active_days_14": "Active days, last 14",
    "active_days_30": "Active days, last 30",
    "active_days_prev30": "Active days, 30 to 60 days ago",
    "active_days_change": "Change in active days",
    "recent_share": "Share of the month's activity in last 7 days",
    "hours_7": "Hours listened, last 7 days",
    "hours_30": "Hours listened, last 30 days",
    "hours_prev30": "Hours listened, 30 to 60 days ago",
    "unique_30": "Unique songs, last 30 days",
    "completed_share": "Share of songs played to the end",
    "skip_share": "Share of songs skipped early",
    "days_since_last_play": "Days since last listened",
    "age": "Age",
    "age_known": "Age filled in",
    "gender": "Gender",
    "city": "City",
    "registered_via": "Sign-up channel",
    "tenure_days": "Days since registration",
    "has_profile": "Has a member profile",
}
FEATURES = list(LABELS)
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]


def learn_categories(train):
    """Category lists come from TRAINING data only; unseen values become 'other'."""
    return {c: sorted(train[c].astype("string").dropna().unique().tolist()) + ["other", "missing"]
            for c in CATEGORICAL}


def prepare(df, categories):
    X = df[FEATURES].copy()
    X[NUMERIC] = X[NUMERIC].astype("float64")
    for c in CATEGORICAL:
        v = X[c].astype("string").fillna("missing")
        v = v.where(v.isin(categories[c]), "other")
        X[c] = pd.Categorical(v, categories=categories[c])
    return X


def predict(kind, model, X):
    if kind == "lightgbm":
        return model.predict(X)
    if kind == "catboost":
        return model.predict_proba(X.astype({c: str for c in CATEGORICAL}))[:, 1]
    return model.predict_proba(X)[:, 1]


def contributions(kind, model, X):
    """How much each feature pushed each user's score up or down (log-odds, SHAP values)."""
    if kind == "lightgbm":
        return pd.DataFrame(model.predict(X, pred_contrib=True)[:, :-1], columns=FEATURES)
    if kind == "catboost":
        from catboost import Pool
        pool = Pool(X.astype({c: str for c in CATEGORICAL}), cat_features=CATEGORICAL)
        return pd.DataFrame(model.get_feature_importance(pool, type="ShapValues")[:, :-1], columns=FEATURES)
    # Linear model: coefficient x (value - average value), summed back per original column.
    pre, clf = model[0], model[-1]
    Z = pre.transform(X)
    Z = np.asarray(Z.todense() if hasattr(Z, "todense") else Z)
    parts = (Z - Z.mean(axis=0)) * clf.coef_[0]
    owner = []
    for name in pre.get_feature_names_out():
        rest = name.split("__", 1)[1].replace("missingindicator_", "")
        owner.append(next(f for f in sorted(FEATURES, key=len, reverse=True) if rest.startswith(f)))
    return pd.DataFrame(parts, columns=owner).T.groupby(level=0).sum().T.reindex(columns=FEATURES, fill_value=0.0)


# --- themes: the level at which explanations are stable --------------------------
# Features inside a theme overlap heavily, so a model can split opposite signs between
# them. Their SUM is meaningful; the single pieces often are not.
THEMES = {
    "Listening activity": ["active_days_7", "active_days_14", "active_days_30", "active_days_prev30",
                           "active_days_change", "recent_share", "hours_7", "hours_30", "hours_prev30",
                           "unique_30", "completed_share", "skip_share", "days_since_last_play"],
    "Renewal setup": ["is_auto_renew", "last_is_cancel", "days_to_expiry", "payment_method_id"],
    "Plan and price": ["payment_plan_days", "plan_list_price", "actual_amount_paid", "discount",
                       "price_per_day", "discount_share"],
    "Payment history": ["n_tx", "n_cancel", "auto_renew_share", "max_gap_days", "n_late",
                        "days_since_first_tx", "days_since_last_tx"],
    "Member profile": ["age", "age_known", "gender", "city", "registered_via", "tenure_days", "has_profile"],
}


def by_theme(contrib):
    return pd.DataFrame({theme: contrib[cols].sum(axis=1) for theme, cols in THEMES.items()})


def _n(value, unit=""):
    return "unknown" if pd.isna(value) else f"{value:,.0f}{unit}"


def facts(theme, row):
    """A plain-language description of one user's situation within a theme."""
    if theme == "Listening activity":
        return f"{_n(row.active_days_7)} active days in the last 7, {_n(row.active_days_30)} in the last 30"
    if theme == "Renewal setup":
        auto = "unknown" if pd.isna(row.is_auto_renew) else "on" if row.is_auto_renew == 1 else "off"
        cancel = ", last action was a cancellation" if row.last_is_cancel == 1 else ""
        return f"auto-renew {auto}{cancel}"
    if theme == "Plan and price":
        return f"{_n(row.payment_plan_days)}-day plan, paid {_n(row.actual_amount_paid)}"
    if theme == "Payment history":
        return f"past transactions: {_n(row.n_tx)}, late renewals: {_n(row.n_late)}, cancellations: {_n(row.n_cancel)}"
    return f"registered {_n(row.tenure_days)} days ago"
