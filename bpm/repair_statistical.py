"""Q5 (solution A) - Statistical repair of the timestamps.

Idea: the waiting time between two consecutive activities is stable (see the
Q1 analysis), so a damaged timestamp is re-estimated from its neighbours with
the median waiting time of each transition, computed only on clean cases.

  ORDER_SWAP     the timestamps of Evaluate and Approve are swapped back
  NEGATIVE_GAP   ts = previous event + median gap of that transition
  MISSING        interpolation between the neighbours, weighted with the
                 median gaps before and after the event
  LOW_PRECISION  same estimate as MISSING, then clipped into the recorded hour

Every estimate is finally clipped between the neighbouring timestamps so the
canonical order is always respected.
"""
from __future__ import annotations

import pandas as pd

from .data_loader import ACTIVITY_ORDER
from .timestamp_errors import CONFIRMED_TYPES, detect_errors

ONE_MIN = pd.Timedelta(minutes=1)


def transition_medians(df: pd.DataFrame, bad_cases: set[str]) -> dict[tuple[str, str], pd.Timedelta]:
    clean = df[~df["CaseID"].isin(bad_cases) & df["ts"].notna()].sort_values(["case_num", "ts"])
    gaps = clean.groupby("CaseID")["ts"].diff()
    prev = clean.groupby("CaseID")["Activity"].shift()
    table = pd.DataFrame({"prev": prev, "act": clean["Activity"], "gap": gaps}).dropna()
    return table.groupby(["prev", "act"])["gap"].median().to_dict()


def _flags(df):
    flags = detect_errors(df, include_outliers=False)
    return flags[flags["error_type"].isin(CONFIRMED_TYPES)] if not flags.empty else flags


def clip_to_window(est, lo, hi, hour=None):
    """Keep an estimate inside (lo, hi) and, for truncated values, inside the recorded hour."""
    if hour is not None:
        # The true value lies in [hour, hour+59] and between the neighbours. If the
        # estimate falls outside that window, the midpoint of the feasible window is
        # the value with the smallest expected error.
        low = max(hour, lo + ONE_MIN) if lo is not None else hour
        high = min(hour + pd.Timedelta(minutes=59), hi - ONE_MIN) if hi is not None else hour + pd.Timedelta(minutes=59)
        if not (low <= est <= high):
            est = low + (high - low) / 2 if high >= low else hour
    if lo is not None and est <= lo:
        est = lo + ONE_MIN
    if hi is not None and est >= hi:
        est = hi - ONE_MIN
    return est


def estimate_between(prev_ts, next_ts, gap_before, gap_after):
    """Point estimate from the known neighbours and the expected gaps."""
    if prev_ts is not None and next_ts is not None:
        total = gap_before + gap_after
        share = gap_before / total if total > pd.Timedelta(0) else 0.5
        return prev_ts + (next_ts - prev_ts) * share
    if prev_ts is not None:
        return prev_ts + gap_before
    return next_ts - gap_after


def repair_cases(df: pd.DataFrame, flags: pd.DataFrame, gap_fn) -> pd.DataFrame:
    """Shared repair loop. ``gap_fn(case, i, direction)`` returns the expected gap
    before ("before") or after ("after") the event at canonical position ``i``."""
    out = df.copy()
    out["ts_repaired"] = out["ts"]
    out["repair_note"] = ""
    by_case = flags.groupby("CaseID")["event_id"].apply(set).to_dict()
    types = flags.groupby("event_id")["error_type"].agg(set).to_dict()

    for case_id, bad_events in by_case.items():
        idx = out.index[out["CaseID"] == case_id]
        case = out.loc[idx].copy()
        case["rank"] = case["Activity"].map({a: i for i, a in enumerate(ACTIVITY_ORDER)})
        case = case.sort_values("rank")

        # 1. Swapped pairs: exchange the two timestamps.
        swapped = [e for e in bad_events if "ORDER_SWAP" in types.get(e, set())]
        if len(swapped) == 2:
            a, b = case.index[case["event_id"].isin(swapped)]
            case.loc[a, "ts_repaired"], case.loc[b, "ts_repaired"] = case.loc[b, "ts"], case.loc[a, "ts"]
            case.loc[[a, b], "repair_note"] = "swapped back"

        # 2. Re-estimate the other damaged events, in process order.
        todo = [e for e in bad_events if e not in swapped]
        known = case["ts_repaired"].copy()
        for e in todo:
            known[case.index[case["event_id"] == e][0]] = pd.NaT
        for i, (row_idx, row) in enumerate(case.iterrows()):
            if row["event_id"] not in todo:
                continue
            prev_ts = known.iloc[:i].dropna().iloc[-1] if known.iloc[:i].notna().any() else None
            nxt = known.iloc[i + 1:].dropna()
            next_ts = nxt.iloc[0] if len(nxt) else None
            est = estimate_between(prev_ts, next_ts, gap_fn(case, i, "before"), gap_fn(case, i, "after"))
            hour = row["ts"].floor("h") if "LOW_PRECISION" in types.get(row["event_id"], set()) else None
            est = clip_to_window(est, prev_ts, next_ts, hour).round("min")
            known[row_idx] = est
            case.loc[row_idx, "ts_repaired"] = est
            case.loc[row_idx, "repair_note"] = "re-estimated"
        out.loc[case.index, ["ts_repaired", "repair_note"]] = case[["ts_repaired", "repair_note"]]
    out["ts_repaired"] = pd.to_datetime(out["ts_repaired"])
    return out


def repair(df: pd.DataFrame) -> pd.DataFrame:
    flags = _flags(df)
    medians = transition_medians(df, set(flags["CaseID"]) if len(flags) else set())
    overall = pd.Series(list(medians.values())).median()

    def gap_fn(case, i, direction):
        acts = list(case["Activity"])
        if direction == "before":
            return medians.get((acts[i - 1], acts[i]), overall) if i > 0 else overall
        return medians.get((acts[i], acts[i + 1]), overall) if i + 1 < len(acts) else overall

    return repair_cases(df, flags, gap_fn)
