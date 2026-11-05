"""Q1 - Detection of timestamp errors in the event log.

All checks are rule based and run on the data with pandas; no LLM is involved.

Error types
-----------
MISSING          the event has no timestamp at all
LOW_PRECISION    the timestamp is truncated to the hour ("2026-09-13T16")
NEGATIVE_GAP     the event is recorded *before* the event that precedes it in the
                 log (negative waiting time)
ORDER_SWAP       Approve Claim happens before Evaluate Claim, i.e. the case does
                 not follow the canonical order although the file rows and the
                 timestamps agree; the two timestamps were swapped
DURATION_OUTLIER a waiting time far outside the normal range for that
                 transition (IQR rule). Reported as "suspicious", not as a
                 confirmed error.
"""
from __future__ import annotations

import pandas as pd

from .data_loader import ACTIVITY_ORDER, FULL_TS_LENGTH

CONFIRMED_TYPES = ["MISSING", "LOW_PRECISION", "NEGATIVE_GAP", "ORDER_SWAP"]

EXPLANATIONS = {
    "MISSING": "No timestamp was recorded for this event, so it cannot be placed in time.",
    "LOW_PRECISION": "The timestamp only has the hour (minutes and seconds are missing); "
    "the real time is somewhere inside that hour.",
    "NEGATIVE_GAP": "The event is timestamped before the previous event of the same case "
    "(negative waiting time). It was logged out of order, typically a clock or "
    "manual-entry error.",
    "ORDER_SWAP": "Approve Claim is timestamped before Evaluate Claim. A claim cannot be "
    "approved before it is evaluated, so the two timestamps were swapped.",
    "DURATION_OUTLIER": "The waiting time before this event is far outside the usual "
    "range for this transition (IQR rule).",
}


def _add_flag(flags, row, err_type, detail=""):
    flags.append(
        {
            "event_id": row.event_id,
            "CaseID": row.CaseID,
            "Activity": row.Activity,
            "Timestamp": row.Timestamp,
            "User": row.User,
            "error_type": err_type,
            "detail": detail,
            "explanation": EXPLANATIONS[err_type],
        }
    )


def detect_errors(df: pd.DataFrame, include_outliers: bool = True) -> pd.DataFrame:
    """Return one row per (event, error type) that was flagged."""
    flags: list[dict] = []
    rank = {a: i for i, a in enumerate(ACTIVITY_ORDER)}

    # 1. Missing and 2. truncated timestamps: a per-value format check.
    for row in df.itertuples():
        if row.Timestamp is None or pd.isna(row.ts):
            _add_flag(flags, row, "MISSING", "empty value")
        elif len(str(row.Timestamp)) < FULL_TS_LENGTH:
            _add_flag(flags, row, "LOW_PRECISION", f"value '{row.Timestamp}'")

    # 3./4. Ordering checks inside each case, in file order.
    for _, case in df.sort_values(["case_num", "event_idx"]).groupby("CaseID", sort=False):
        events = list(case.itertuples())
        for prev, cur in zip(events, events[1:]):
            if pd.notna(prev.ts) and pd.notna(cur.ts) and cur.ts < prev.ts:
                gap = (cur.ts - prev.ts).total_seconds() / 60
                _add_flag(
                    flags, cur, "NEGATIVE_GAP",
                    f"{gap:+.0f} min after '{prev.Activity}' ({prev.Timestamp})",
                )
        # Activities executed (by time, falling back to file order) in a non canonical order.
        ordered = case.sort_values(["ts", "event_idx"], na_position="last")
        seq = [rank[a] for a in ordered["Activity"]]
        if seq != sorted(seq):
            already = {f["event_id"] for f in flags if f["error_type"] == "NEGATIVE_GAP"}
            pos = {r.Activity: r for r in ordered.itertuples()}
            ev, ap = pos.get("Evaluate Claim"), pos.get("Approve Claim")
            if ev is not None and ap is not None and ap.ts < ev.ts and ap.event_id not in already:
                for r in (ap, ev):
                    _add_flag(
                        flags, r, "ORDER_SWAP",
                        f"Approve at {ap.Timestamp} but Evaluate at {ev.Timestamp}",
                    )

    result = pd.DataFrame(flags)
    if include_outliers:
        result = pd.concat([result, detect_duration_outliers(df, result)], ignore_index=True)
    return result


def detect_duration_outliers(df: pd.DataFrame, confirmed: pd.DataFrame | None = None,
                             k: float = 3.0) -> pd.DataFrame:
    """IQR outliers on waiting times per transition, computed on events that do not
    already carry a confirmed error (so the errors do not distort the quartiles)."""
    bad = set(confirmed["event_id"]) if confirmed is not None and len(confirmed) else set()
    bad_cases = set(confirmed["CaseID"]) if confirmed is not None and len(confirmed) else set()
    d = df.sort_values(["case_num", "event_idx"]).copy()
    d["prev_activity"] = d.groupby("CaseID")["Activity"].shift()
    d["gap_min"] = (d["ts"] - d.groupby("CaseID")["ts"].shift()).dt.total_seconds() / 60
    clean = d[~d["CaseID"].isin(bad_cases) & d["gap_min"].notna()]
    stats = clean.groupby(["prev_activity", "Activity"])["gap_min"].quantile([0.25, 0.75]).unstack()
    flags: list[dict] = []
    for row in d[d["gap_min"].notna() & ~d["event_id"].isin(bad)].itertuples():
        key = (row.prev_activity, row.Activity)
        if key not in stats.index:
            continue
        q1, q3 = stats.loc[key, 0.25], stats.loc[key, 0.75]
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        if row.gap_min > hi or row.gap_min < max(lo, 0):
            _add_flag(flags, row, "DURATION_OUTLIER",
                      f"{row.gap_min:.0f} min (normal {max(lo, 0):.0f}-{hi:.0f} min)")
    return pd.DataFrame(flags)


def erroneous_event_ids(df: pd.DataFrame) -> set[str]:
    """Event ids with a confirmed timestamp error (the set a repair has to fix)."""
    flags = detect_errors(df, include_outliers=False)
    if flags.empty:
        return set()
    return set(flags.loc[flags["error_type"].isin(CONFIRMED_TYPES), "event_id"])


def summary(flags: pd.DataFrame) -> pd.DataFrame:
    if flags.empty:
        return pd.DataFrame(columns=["error_type", "events", "cases", "explanation"])
    out = flags.groupby("error_type").agg(
        events=("event_id", "nunique"), cases=("CaseID", "nunique")
    ).reset_index()
    out["explanation"] = out["error_type"].map(EXPLANATIONS)
    return out
