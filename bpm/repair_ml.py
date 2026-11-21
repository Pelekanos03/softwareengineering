"""Q5 (solution B) - Machine-learning repair of the timestamps.

A regression model learns the waiting time (minutes) before an event from
attributes that do not depend on the damaged timestamps: the activity, the
previous activity, the users of both events, their costs and the weekday.
It is trained only on clean cases. The prediction replaces the median of the
statistical method; swapped pairs are handled the same way in both methods.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data_loader import ACTIVITY_ORDER
from .repair_statistical import _flags, repair_cases

CATEGORICAL = ["Activity", "prev_activity", "User", "prev_user", "weekday"]
NUMERIC = ["Cost", "prev_cost"]

CANDIDATES = {
    "gradient_boosting": lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2,
                                                           learning_rate=0.05, random_state=0),
    "random_forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                                   random_state=0),
    "ridge": lambda: Ridge(alpha=1.0),
}


def canonical(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["rank"] = d["Activity"].map({a: i for i, a in enumerate(ACTIVITY_ORDER)})
    d = d.sort_values(["case_num", "rank"])
    g = d.groupby("CaseID")
    d["prev_activity"] = g["Activity"].shift().fillna("START")
    d["prev_user"] = g["User"].shift().fillna("NONE")
    d["prev_cost"] = g["Cost"].shift().fillna(0)
    case_day = g["ts"].transform(lambda s: s.dropna().min())
    d["weekday"] = case_day.dt.day_name()
    d["gap_min"] = g["ts"].diff().dt.total_seconds() / 60
    return d


def make_pipeline(name: str = "gradient_boosting") -> Pipeline:
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
                            remainder="passthrough")
    return Pipeline([("pre", pre), ("model", CANDIDATES[name]())])


def training_set(df: pd.DataFrame, bad_cases: set[str]) -> pd.DataFrame:
    d = canonical(df)
    return d[~d["CaseID"].isin(bad_cases) & d["gap_min"].notna()]


def compare_models(df: pd.DataFrame, bad_cases: set[str] | None = None, folds: int = 5) -> pd.DataFrame:
    if bad_cases is None:
        flags = _flags(df)
        bad_cases = set(flags["CaseID"]) if len(flags) else set()
    train = training_set(df, bad_cases)
    rows = []
    for name in CANDIDATES:
        scores = cross_val_score(make_pipeline(name), train[CATEGORICAL + NUMERIC], train["gap_min"],
                                 cv=folds, scoring="neg_mean_absolute_error")
        rows.append({"model": name, "cv_mae_min": round(-scores.mean(), 2), "cv_std": round(scores.std(), 2)})
    baseline = train.groupby(["prev_activity", "Activity"])["gap_min"].transform("median")
    rows.append({"model": "median per transition (in-sample)",
                 "cv_mae_min": round((train["gap_min"] - baseline).abs().mean(), 2), "cv_std": 0.0})
    return pd.DataFrame(rows)


def repair(df: pd.DataFrame, model_name: str = "gradient_boosting") -> pd.DataFrame:
    flags = _flags(df)
    bad_cases = set(flags["CaseID"]) if len(flags) else set()
    train = training_set(df, bad_cases)
    model = make_pipeline(model_name).fit(train[CATEGORICAL + NUMERIC], train["gap_min"])

    feats = canonical(df).set_index("event_id")
    predicted = pd.Series(model.predict(feats[CATEGORICAL + NUMERIC]), index=feats.index)
    fallback = pd.Timedelta(minutes=float(train["gap_min"].median()))

    def gap_fn(case, i, direction):
        ids = list(case["event_id"])
        j = i if direction == "before" else i + 1
        if j <= 0 or j >= len(ids):
            return fallback
        return pd.Timedelta(minutes=max(float(predicted[ids[j]]), 1.0))

    return repair_cases(df, flags, gap_fn)
