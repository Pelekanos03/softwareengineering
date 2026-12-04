# openai/gpt-oss-120b, attempt 3
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict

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
        Columns: CaseID, Activity, Timestamp_repaired (ISO “YYYY-MM-DDTHH:MM:SS”)
    """
    # ------------------------------------------------------------------ #
    # 1. basic setup
    # ------------------------------------------------------------------ #
    df = df.copy()

    # expected order of activities
    order = [
        "Register Claim",
        "Verify Documents",
        "Evaluate Claim",
        "Approve Claim",
        "Close Claim",
    ]
    order_map = {act: i for i, act in enumerate(order)}

    # ------------------------------------------------------------------ #
    # 2. parse timestamps, detect truncated strings
    # ------------------------------------------------------------------ #
    orig_ts = df["Timestamp"]

    # convert to datetime, invalid / missing become NaT
    parsed_ts = pd.to_datetime(orig_ts, errors="coerce")
    df["_ts"] = parsed_ts

    # a truncated timestamp has the exact shape YYYY‑MM‑DDTHH (13 characters)
    truncated_mask = (
        orig_ts.notna()
        & orig_ts.str.fullmatch(r"^\d{4}-\d{2}-\d{2}T\d{2}$")
    ).fillna(False)

    # ------------------------------------------------------------------ #
    # 3. Global statistics (used for estimation)
    # ------------------------------------------------------------------ #
    # 3.1 median minute‑second offset inside the hour for each activity
    hour_offset: Dict[str, pd.Timedelta] = {}
    for act in order:
        mask = (
            (df["Activity"] == act)
            & df["_ts"].notna()
            & ~truncated_mask
        )
        if mask.any():
            offsets = df.loc[mask, "_ts"] - df.loc[mask, "_ts"].dt.floor("h")
            hour_offset[act] = offsets.median()
        else:
            hour_offset[act] = pd.Timedelta(minutes=30)   # fallback

    # 3.2 median waiting time for each consecutive transition
    wait_seconds: Dict[Tuple[str, str], List[float]] = {
        (a_from, a_to): [] for a_from, a_to in zip(order[:-1], order[1:])
    }

    for case_id, g in df.groupby("CaseID", sort=False):
        g = g.assign(_order=g["Activity"].map(order_map))
        g = g.sort_values("_order")
        acts = g["Activity"].values
        times = g["_ts"].values          # numpy.datetime64 values

        for i in range(len(g) - 1):
            a1, a2 = acts[i], acts[i + 1]
            if (a1, a2) not in wait_seconds:
                continue
            t1, t2 = times[i], times[i + 1]
            if pd.notna(t1) and pd.notna(t2):
                # t2 - t1 yields numpy.timedelta64; convert to seconds safely
                diff_sec = (pd.Timestamp(t2) - pd.Timestamp(t1)).total_seconds()
                if diff_sec >= 0:        # ignore negative waiting (errors)
                    wait_seconds[(a1, a2)].append(diff_sec)

    median_wait: Dict[Tuple[str, str], pd.Timedelta] = {}
    for trans, lst in wait_seconds.items():
        if lst:
            median_wait[trans] = pd.Timedelta(seconds=np.median(lst))
        else:
            median_wait[trans] = pd.Timedelta(minutes=60)   # generic fallback

    # 3.3 global median timestamp per activity (final fallback)
    global_median: Dict[str, pd.Timestamp] = {}
    for act in order:
        mask = (df["Activity"] == act) & df["_ts"].notna()
        if mask.any():
            global_median[act] = df.loc[mask, "_ts"].median()
        else:
            global_median[act] = pd.Timestamp("2000-01-01")

    # ------------------------------------------------------------------ #
    # 4. Repair per case
    # ------------------------------------------------------------------ #
    repaired_frames: List[pd.DataFrame] = []

    for case_id, g in df.groupby("CaseID", sort=False):
        g = g.copy()
        g["_order"] = g["Activity"].map(order_map)
        g = g.sort_values("_order")               # work on logical order

        acts = g["Activity"].values
        ts = g["_ts"].values                       # mutable numpy array
        orig = g["Timestamp"].values

        # --------------------------------------------------------------
        # 4.1 swap swapped timestamps of Evaluate / Approve
        # --------------------------------------------------------------
        try:
            i_eval = list(acts).index("Evaluate Claim")
            i_approv = list(acts).index("Approve Claim")
            t_eval, t_approv = ts[i_eval], ts[i_approv]
            if pd.notna(t_eval) and pd.notna(t_approv) and t_approv < t_eval:
                ts[i_eval], ts[i_approv] = t_approv, t_eval
        except ValueError:
            pass  # missing activity – nothing to swap

        # --------------------------------------------------------------
        # 4.2 go through activities in order and repair
        # --------------------------------------------------------------
        for idx, act in enumerate(order):
            if act not in acts:
                continue
            pos = list(acts).index(act)

            # ----- truncated timestamps -----
            if pd.isna(ts[pos]) and isinstance(orig[pos], str) and len(orig[pos]) == 13:
                hour_dt = pd.to_datetime(orig[pos], format="%Y-%m-%dT%H")
                ts[pos] = hour_dt + hour_offset[act]

            # ----- missing timestamps -----
            if pd.isna(ts[pos]):
                # estimate from previous activity
                if idx > 0:
                    prev_act = order[idx - 1]
                    if prev_act in acts:
                        prev_pos = list(acts).index(prev_act)
                        prev_ts = ts[prev_pos]
                        if pd.notna(prev_ts):
                            ts[pos] = pd.Timestamp(prev_ts) + median_wait[(prev_act, act)]

                # if still missing, estimate from next activity
                if pd.isna(ts[pos]) and idx < len(order) - 1:
                    next_act = order[idx + 1]
                    if next_act in acts:
                        next_pos = list(acts).index(next_act)
                        next_ts = ts[next_pos]
                        if pd.notna(next_ts):
                            ts[pos] = pd.Timestamp(next_ts) - median_wait[(act, next_act)]

            # ----- negative waiting times (after previous) -----
            if idx > 0:
                prev_act = order[idx - 1]
                if prev_act in acts:
                    prev_pos = list(acts).index(prev_act)
                    prev_ts = ts[prev_pos]
                    cur_ts = ts[pos]
                    if pd.notna(prev_ts) and pd.notna(cur_ts) and cur_ts < prev_ts:
                        ts[pos] = pd.Timestamp(prev_ts) + median_wait[(prev_act, act)]

        # --------------------------------------------------------------
        # 4.3 forward/backward propagation for any remaining gaps
        # --------------------------------------------------------------
        known_idx = [i for i, t in enumerate(ts) if pd.notna(t)]
        if known_idx:
            first_known = known_idx[0]

            # forward propagation
            for i in range(first_known + 1, len(order)):
                act = order[i]
                if act not in acts:
                    continue
                pos = list(acts).index(act)
                if pd.isna(ts[pos]):
                    prev_act = order[i - 1]
                    prev_pos = list(acts).index(prev_act)
                    ts[pos] = pd.Timestamp(ts[prev_pos]) + median_wait[(prev_act, act)]

            # backward propagation
            for i in range(first_known - 1, -1, -1):
                act = order[i]
                if act not in acts:
                    continue
                pos = list(acts).index(act)
                if pd.isna(ts[pos]):
                    next_act = order[i + 1]
                    next_pos = list(acts).index(next_act)
                    ts[pos] = pd.Timestamp(ts[next_pos]) - median_wait[(act, next_act)]

        # --------------------------------------------------------------
        # 4.4 final fallback: global median per activity
        # --------------------------------------------------------------
        for i, act in enumerate(order):
            if act not in acts:
                continue
            pos = list(acts).index(act)
            if pd.isna(ts[pos]):
                ts[pos] = global_median[act]

        g["_repaired"] = pd.to_datetime(ts)   # ensure pandas datetime dtype
        repaired_frames.append(g)

    # ------------------------------------------------------------------ #
    # 5. Assemble final result
    # ------------------------------------------------------------------ #
    result = pd.concat(repaired_frames, ignore_index=True)
    # format as required ISO string (guaranteed no NaT after the steps above)
    result["Timestamp_repaired"] = result["_repaired"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return result[["CaseID", "Activity", "Timestamp_repaired"]]
