# openai/gpt-oss-120b, attempt 1
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def _parse_timestamp(ts: str):
    """
    Parse a timestamp string.
    Returns (datetime or pd.NaT, is_truncated_flag)
    """
    if pd.isna(ts):
        return pd.NaT, False

    ts = str(ts).strip()
    # hour‑only like "2026-09-13T16"
    if len(ts) <= 13:            # "YYYY-MM-DDTHH"
        try:
            dt = datetime.strptime(ts, "%Y-%m-%dT%H")
            return pd.Timestamp(dt), True
        except Exception:
            return pd.NaT, False
    else:
        try:
            dt = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S")
            return pd.Timestamp(dt), False
        except Exception:
            # fallback to pandas (it can cope with many ISO variants)
            try:
                dt = pd.to_datetime(ts, errors="coerce")
                return dt, False
            except Exception:
                return pd.NaT, False


def _format_iso(ts: pd.Timestamp) -> str:
    """Return ISO string with seconds."""
    return ts.strftime("%Y-%m-%dT%H:%M:%S")


# ----------------------------------------------------------------------
# Main repair function
# ----------------------------------------------------------------------
def repair(df: pd.DataFrame) -> pd.DataFrame:
    """
    Repair timestamps in an insurance‑claims event log.

    Parameters
    ----------
    df : pd.DataFrame
        Columns: CaseID (str), Activity (str), Timestamp (str or None),
                 User (str), Cost (int)

    Returns
    -------
    pd.DataFrame
        Columns: CaseID, Activity, Timestamp_repaired (ISO string)
    """
    # ------------------------------------------------------------------
    # 1. Parse timestamps and keep auxiliary flags
    # ------------------------------------------------------------------
    parsed = df["Timestamp"].apply(_parse_timestamp)
    df["_ts_parsed"] = parsed.apply(lambda x: x[0])
    df["_truncated"] = parsed.apply(lambda x: x[1])

    # ------------------------------------------------------------------
    # 2. Compute typical (median) waiting times per transition
    # ------------------------------------------------------------------
    order = [
        "Register Claim",
        "Verify Documents",
        "Evaluate Claim",
        "Approve Claim",
        "Close Claim",
    ]

    # Build a DataFrame with one row per case containing the parsed timestamps
    case_groups = df.groupby("CaseID", sort=False)
    # container for waiting times per transition
    wait_deltas = { (order[i], order[i+1]): [] for i in range(len(order)-1) }

    for case_id, grp in case_groups:
        # keep only the first occurrence of each activity (should be exactly one)
        act_to_ts = { row.Activity: row._ts_parsed for _, row in grp.iterrows() }
        act_to_trunc = { row.Activity: row._truncated for _, row in grp.iterrows() }

        # consider only transitions where both timestamps exist,
        # are not truncated, and are in correct order
        for i in range(len(order)-1):
            a_cur, a_nxt = order[i], order[i+1]
            ts_cur = act_to_ts.get(a_cur, pd.NaT)
            ts_nxt = act_to_ts.get(a_nxt, pd.NaT)
            trunc_cur = act_to_trunc.get(a_cur, False)
            trunc_nxt = act_to_trunc.get(a_nxt, False)

            if pd.notna(ts_cur) and pd.notna(ts_nxt) and not trunc_cur and not trunc_nxt:
                delta = ts_nxt - ts_cur
                if delta.total_seconds() > 0:
                    wait_deltas[(a_cur, a_nxt)].append(delta)

    # median waiting time per transition (as Timedelta)
    median_wait = {}
    for key, deltas in wait_deltas.items():
        if deltas:
            median_wait[key] = pd.Series(deltas).median()
        else:
            # fallback default of 60 minutes if we have no data
            median_wait[key] = pd.Timedelta(minutes=60)

    # ------------------------------------------------------------------
    # 3. Repair each case
    # ------------------------------------------------------------------
    repaired_ts = [pd.NaT] * len(df)   # placeholder for repaired timestamps

    for case_id, grp in case_groups:
        # keep original row order (the log order)
        indices = grp.index.tolist()
        activities = grp["Activity"].tolist()
        ts_vals = grp["_ts_parsed"].tolist()
        truncated = grp["_truncated"].tolist()

        # Build a dict for quick activity → position
        act_pos = {act: i for i, act in enumerate(activities)}

        # 3a. Detect swapped Evaluate / Approve timestamps
        if "Evaluate Claim" in act_pos and "Approve Claim" in act_pos:
            i_eval = act_pos["Evaluate Claim"]
            i_app  = act_pos["Approve Claim"]
            ts_eval = ts_vals[i_eval]
            ts_app  = ts_vals[i_app]

            if pd.notna(ts_eval) and pd.notna(ts_app):
                if ts_eval > ts_app:
                    # swap timestamps and their truncation flags
                    ts_vals[i_eval], ts_vals[i_app] = ts_app, ts_eval
                    truncated[i_eval], truncated[i_app] = truncated[i_app], truncated[i_eval]

        # 3b. Forward pass – enforce ordering and fill missing / bad values
        for i, act in enumerate(order):
            # locate the row belonging to this activity in the current case
            if act not in act_pos:
                continue  # activity missing entirely – nothing to repair here
            idx = act_pos[act]
            cur_ts = ts_vals[idx]

            # treat truncated timestamps as missing (they lack minute precision)
            if truncated[idx]:
                cur_ts = pd.NaT

            # negative waiting time detection (relative to previous activity)
            if i > 0:
                prev_act = order[i-1]
                if prev_act in act_pos:
                    prev_idx = act_pos[prev_act]
                    prev_ts = ts_vals[prev_idx]
                    # if previous is missing, we cannot judge yet – will be handled later
                    if pd.notna(prev_ts) and pd.notna(cur_ts):
                        if cur_ts < prev_ts:
                            cur_ts = pd.NaT  # mark as faulty

            # repair if missing or still NaT
            if pd.isna(cur_ts):
                # try to infer from previous activity
                if i > 0 and prev_act in act_pos:
                    prev_idx = act_pos[prev_act]
                    prev_ts = ts_vals[prev_idx]
                    if pd.notna(prev_ts):
                        cur_ts = prev_ts + median_wait[(prev_act, act)]
                # if still missing, try to infer from next activity (backward)
                if pd.isna(cur_ts) and i < len(order)-1:
                    next_act = order[i+1]
                    if next_act in act_pos:
                        next_idx = act_pos[next_act]
                        next_ts = ts_vals[next_idx]
                        if pd.notna(next_ts):
                            cur_ts = next_ts - median_wait[(act, next_act)]

                # final fallback: use date of any known timestamp in the case
                if pd.isna(cur_ts):
                    # pick first non‑null timestamp for the date component
                    known_ts = next((t for t in ts_vals if pd.notna(t)), None)
                    if known_ts is None:
                        # completely unknown case – use an arbitrary date (today)
                        base_date = pd.Timestamp(datetime.now().date())
                    else:
                        base_date = pd.Timestamp(known_ts.date())
                    # place it at 08:00 plus cumulative medians up to this step
                    cum = timedelta()
                    for j in range(i):
                        prev_a = order[j]
                        nxt_a = order[j+1]
                        cum += median_wait[(prev_a, nxt_a)].to_pytimedelta()
                    cur_ts = base_date + pd.Timedelta(hours=8) + pd.Timedelta(cum)

            # store the repaired timestamp (and mark as non‑truncated now)
            ts_vals[idx] = cur_ts
            truncated[idx] = False

        # 3c. Backward pass – catch any remaining NaT (should be rare)
        for i in reversed(range(len(order))):
            act = order[i]
            if act not in act_pos:
                continue
            idx = act_pos[act]
            cur_ts = ts_vals[idx]
            if pd.isna(cur_ts):
                # infer from next activity
                if i < len(order)-1:
                    next_act = order[i+1]
                    if next_act in act_pos:
                        next_idx = act_pos[next_act]
                        next_ts = ts_vals[next_idx]
                        if pd.notna(next_ts):
                            cur_ts = next_ts - median_wait[(act, next_act)]
                # final fallback as in forward pass
                if pd.isna(cur_ts):
                    known_ts = next((t for t in ts_vals if pd.notna(t)), None)
                    if known_ts is None:
                        base_date = pd.Timestamp(datetime.now().date())
                    else:
                        base_date = pd.Timestamp(known_ts.date())
                    cum = timedelta()
                    for j in range(i):
                        prev_a = order[j]
                        nxt_a = order[j+1]
                        cum += median_wait[(prev_a, nxt_a)].to_pytimedelta()
                    cur_ts = base_date + pd.Timedelta(hours=8) + pd.Timedelta(cum)

                ts_vals[idx] = cur_ts

        # 3d. Write repaired timestamps back to the global list
        for i, act in enumerate(order):
            if act in act_pos:
                idx = act_pos[act]
                repaired_ts[indices[idx]] = ts_vals[idx]

    # ------------------------------------------------------------------
    # 4. Assemble result DataFrame
    # ------------------------------------------------------------------
    result = pd.DataFrame({
        "CaseID": df["CaseID"],
        "Activity": df["Activity"],
        "Timestamp_repaired": [ _format_iso(t) if pd.notna(t) else None
                               for t in repaired_ts ]
    })

    return result
