"""Q6 - Metrics for a timestamp repair, measured against the benchmark truth.

Every event is a binary decision: the method either changed its timestamp or
left it alone.

  TP  erroneous event that was changed       FP  clean event that was changed
  FN  erroneous event left unchanged         TN  clean event left unchanged

Accuracy, Precision, Recall and F1 follow from these counts (error detection).
The quality of the new values is measured separately:

  correction_acc   share of erroneous events repaired within ``tol`` minutes
  mae_min          mean absolute error (minutes) on the erroneous events
  order_ok         share of cases whose repaired order is the canonical one
  hallucination    share of the method's outputs that are unsupported: a clean
                   event that was altered, an invalid value (NaT, other day) or
                   a repair that breaks the process order
"""
from __future__ import annotations

import pandas as pd

from .data_loader import ACTIVITY_ORDER

KEY = ["CaseID", "Activity"]


def score(repaired: pd.DataFrame, damaged: pd.DataFrame, truth: pd.DataFrame,
          tol_min: float = 30.0) -> dict:
    m = truth.merge(damaged[KEY + ["ts"]], on=KEY, how="left")
    rep = repaired[KEY + ["ts_repaired"]].copy()
    rep["ts_repaired"] = pd.to_datetime(rep["ts_repaired"], errors="coerce")
    m = m.merge(rep, on=KEY, how="left")

    erroneous = m["injected"] != ""
    observed = m["ts"]
    diff = (m["ts_repaired"] - observed).abs().fillna(pd.Timedelta(days=1))
    changed = (m["ts_repaired"].notna() & observed.isna()) | (
        observed.notna() & (diff > pd.Timedelta(seconds=30)))
    tp = int((erroneous & changed).sum())
    fp = int((~erroneous & changed).sum())
    fn = int((erroneous & ~changed).sum())
    tn = int((~erroneous & ~changed).sum())
    n = tp + fp + fn + tn

    err_min = (m["ts_repaired"] - m["true_ts"]).abs().dt.total_seconds() / 60
    fixed = erroneous & (err_min <= tol_min)

    invalid = m["ts_repaired"].isna() | (m["ts_repaired"].dt.normalize() != m["true_ts"].dt.normalize())
    rank = m["Activity"].map({a: i for i, a in enumerate(ACTIVITY_ORDER)})
    order_ok_cases = (m.assign(rank=rank).sort_values(["CaseID", "ts_repaired"])
                      .groupby("CaseID")["rank"].apply(lambda s: list(s) == sorted(s)))
    broken_cases = set(order_ok_cases[~order_ok_cases].index)
    order_broken = m["CaseID"].isin(broken_cases) & changed
    unsupported = (~erroneous & changed) | (changed & invalid) | order_broken

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": round((tp + tn) / n, 4) if n else 0.0,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
        "correction_acc": round(float(fixed.sum() / erroneous.sum()), 4) if erroneous.any() else 0.0,
        "mae_min": round(float(err_min[erroneous].fillna(24 * 60).mean()), 2),
        "order_ok": round(float(order_ok_cases.mean()), 4),
        "hallucination": round(float(unsupported.sum() / max(int(changed.sum()), 1)), 4),
    }


def metric_tables(results: pd.DataFrame, metrics=("accuracy", "precision", "recall", "f1",
                                                     "correction_acc", "mae_min", "hallucination")):
    """One 2x2 table per metric: rows = solution (approach), columns = model."""
    return {
        metric: results.pivot_table(index="approach", columns="model", values=metric, aggfunc="mean").round(4)
        for metric in metrics
    }
