"""Ground truth for Q6.

The real errors have no known correct value, so the repair methods are scored
on a benchmark: we take the cases that have no timestamp error, inject the
same four error types at the same rates as in the real log, and keep the
original values as the truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import _finalise
from .timestamp_errors import erroneous_event_ids

# Same counts as in the real log (Q1).
INJECTION_PLAN = {"MISSING": 5, "LOW_PRECISION": 5, "NEGATIVE_GAP": 5, "ORDER_SWAP": 7}
KEY = ["CaseID", "Activity"]


def _fmt(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%S")


def make_benchmark(df: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (damaged log, truth). ``truth`` has CaseID, Activity, true_ts, injected (error type or "")."""
    rng = np.random.default_rng(seed)
    bad_cases = {e.split("#")[0] for e in erroneous_event_ids(df)}
    clean = df[~df["CaseID"].isin(bad_cases)].copy()
    clean = clean[["CaseID", "Activity", "Timestamp", "User", "Cost"]].reset_index(drop=True)
    clean["Timestamp"] = clean["Timestamp"].astype(object)
    truth = clean[KEY].copy()
    truth["true_ts"] = pd.to_datetime(clean["Timestamp"])
    truth["injected"] = ""

    cases = list(clean["CaseID"].unique())
    rng.shuffle(cases)
    pos = 0
    reorder = []
    for err_type, n in INJECTION_PLAN.items():
        for case_id in cases[pos:pos + n]:
            rows = clean.index[clean["CaseID"] == case_id]
            acts = clean.loc[rows, "Activity"]
            if err_type == "MISSING":
                r = rng.choice(rows)
                clean.loc[r, "Timestamp"] = None
                truth.loc[r, "injected"] = err_type
            elif err_type == "LOW_PRECISION":
                r = rng.choice(rows)
                clean.loc[r, "Timestamp"] = clean.loc[r, "Timestamp"][:13]
                truth.loc[r, "injected"] = err_type
            elif err_type == "NEGATIVE_GAP":
                ev = rows[acts == "Evaluate Claim"][0]
                ap = rows[acts == "Approve Claim"][0]
                clean.loc[ap, "Timestamp"] = _fmt(pd.Timestamp(clean.loc[ev, "Timestamp"]) - pd.Timedelta(minutes=15))
                truth.loc[ap, "injected"] = err_type
            elif err_type == "ORDER_SWAP":
                ev = rows[acts == "Evaluate Claim"][0]
                ap = rows[acts == "Approve Claim"][0]
                clean.loc[ev, "Timestamp"], clean.loc[ap, "Timestamp"] = clean.loc[ap, "Timestamp"], clean.loc[ev, "Timestamp"]
                truth.loc[[ev, ap], "injected"] = err_type
                reorder.append(case_id)
        pos += n

    # In the real log the swapped rows are also stored in timestamp order.
    clean["_order"] = range(len(clean))
    for case_id in reorder:
        rows = clean.index[clean["CaseID"] == case_id]
        order = pd.to_datetime(clean.loc[rows, "Timestamp"]).sort_values().index
        clean.loc[order, "_order"] = sorted(clean.loc[rows, "_order"])
    clean = clean.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return _finalise(clean), truth
