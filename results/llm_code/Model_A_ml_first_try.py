# openai/gpt-oss-120b, attempt 1
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline


def repair(df: pd.DataFrame) -> pd.DataFrame:
    """
    Repair timestamps in an insurance‑claims event log.

    Parameters
    ----------
    df : pd.DataFrame
        Columns: CaseID (str), Activity (str), Timestamp (str or None),
        User (str), Cost (int). One row per event, already in file order.

    Returns
    -------
    pd.DataFrame
        Columns: CaseID, Activity, Timestamp_repaired (ISO string
        "YYYY‑MM‑DDTHH:MM:SS") – one row for every input row.
    """
    # --------------------------------------------------------------------- #
    # 1.  Prepare a working copy and parse timestamps
    # --------------------------------------------------------------------- #
    d = df.copy()

    # keep original string for later checks
    d["_orig_ts"] = d["Timestamp"].astype(object)

    # a truncated timestamp has length <= 13 (e.g. "2026-09-13T16")
    d["_truncated"] = d["_orig_ts"].astype(str).str.len() <= 13

    # parse, coercing errors (including truncated strings) to NaT
    d["_ts"] = pd.to_datetime(d["_orig_ts"], errors="coerce")

    # missing timestamps (None or unparsable)
    d["_missing"] = d["_ts"].isna()

    # keep original order – the input is already in file order
    d["_order"] = np.arange(len(d))

    # --------------------------------------------------------------------- #
    # 2.  Build a training set from the *correct* events
    # --------------------------------------------------------------------- #
    # previous timestamp and waiting time (in minutes)
    d["_prev_ts"] = d.groupby("CaseID")["_ts"].shift(1)
    d["_wait"] = (d["_ts"] - d["_prev_ts"]).dt.total_seconds() / 60

    # previous activity (needed as a feature)
    d["_prev_act"] = d.groupby("CaseID")["Activity"].shift(1)

    # a row is considered *good* when:
    #   – timestamp exists and is not truncated
    #   – waiting time is within the usual 30‑130 min interval
    good = (
        (~d["_missing"])
        & (~d["_truncated"])
        & d["_wait"].between(30, 130, inclusive="both")
    )

    # --------------------------------------------------------------------- #
    # 3.  Train a regression model that predicts the waiting time before an event
    # --------------------------------------------------------------------- #
    X_good = d.loc[good, ["Activity", "_prev_act", "User", "Cost"]]
    y_good = d.loc[good, "_wait"]

    categorical_features = ["Activity", "_prev_act", "User"]
    numeric_features = ["Cost"]

    preprocessing = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = Pipeline(
        [
            ("prep", preprocessing),
            ("reg", GradientBoostingRegressor(random_state=0)),
        ]
    )
    # If there are no good rows we fall back to a dummy model that always
    # returns the median waiting time of the whole log (30 min is a safe lower bound).
    if len(X_good) > 0:
        model.fit(X_good, y_good)
        default_wait = max(30.0, np.median(y_good))
    else:
        default_wait = 30.0

    # --------------------------------------------------------------------- #
    # 4.  Fix swapped timestamps between Approve and Evaluate
    # --------------------------------------------------------------------- #
    def _swap_approve_evaluate(g: pd.DataFrame) -> pd.DataFrame:
        # iterate sequentially; swap only when the order is wrong
        for i in range(len(g) - 1):
            act_cur = g.iloc[i]["Activity"]
            act_nxt = g.iloc[i + 1]["Activity"]
            ts_cur = g.iloc[i]["_ts"]
            ts_nxt = g.iloc[i + 1]["_ts"]
            if (
                act_cur == "Approve Claim"
                and act_nxt == "Evaluate Claim"
                and pd.notna(ts_cur)
                and pd.notna(ts_nxt)
                and ts_cur > ts_nxt
            ):
                # swap the timestamps
                g.iat[i, g.columns.get_loc("_ts")] = ts_nxt
                g.iat[i + 1, g.columns.get_loc("_ts")] = ts_cur
        return g

    d = d.groupby("CaseID", group_keys=False).apply(_swap_approve_evaluate)

    # recompute helpers after possible swaps
    d["_prev_ts"] = d.groupby("CaseID")["_ts"].shift(1)
    d["_prev_act"] = d.groupby("CaseID")["Activity"].shift(1)

    # --------------------------------------------------------------------- #
    # 5.  Determine a reasonable start‑time for cases whose first event is broken
    # --------------------------------------------------------------------- #
    first_mask = d.groupby("CaseID").cumcount() == 0
    good_first = first_mask & (~d["_missing"]) & (~d["_truncated"])
    if good_first.any():
        secs = (
            d.loc[good_first, "_ts"].dt.hour * 3600
            + d.loc[good_first, "_ts"].dt.minute * 60
            + d.loc[good_first, "_ts"].dt.second
        )
        median_start_sec = secs.median()
    else:
        # fallback – 09:00 is a typical start‑time for many processes
        median_start_sec = 9 * 3600
    median_start_delta = pd.Timedelta(seconds=median_start_sec)

    # --------------------------------------------------------------------- #
    # 6.  Sequentially repair each case
    # --------------------------------------------------------------------- #
    def _repair_case(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()

        for pos in range(len(g)):
            # -----------------------------------------------------------------
            #   a) first event – may miss a timestamp entirely
            # -----------------------------------------------------------------
            if pos == 0:
                if pd.isna(g.iloc[0]["_ts"]) or g.iloc[0]["_truncated"]:
                    # use the date of the first *available* timestamp in the case,
                    # or fall back to an arbitrary date
                    later_ts = g["_ts"].dropna()
                    if not later_ts.empty:
                        day = later_ts.iloc[0].date()
                    else:
                        day = pd.Timestamp("2026-01-01").date()
                    g.iat[0, g.columns.get_loc("_ts")] = pd.Timestamp(day) + median_start_delta
                continue

            # -----------------------------------------------------------------
            #   b) subsequent events – decide whether the current timestamp is faulty
            # -----------------------------------------------------------------
            prev_ts = g.iloc[pos - 1]["_ts"]
            cur_ts = g.iloc[pos]["_ts"]
            needs_fix = False

            if pd.isna(cur_ts):
                needs_fix = True
            elif g.iloc[pos]["_truncated"]:
                needs_fix = True
            elif cur_ts < prev_ts:
                needs_fix = True

            if needs_fix:
                # Build feature vector for the model
                feat = pd.DataFrame(
                    {
                        "Activity": [g.iloc[pos]["Activity"]],
                        "_prev_act": [g.iloc[pos - 1]["Activity"]],
                        "User": [g.iloc[pos]["User"]],
                        "Cost": [g.iloc[pos]["Cost"]],
                    }
                )
                # Predict waiting time (minutes)
                if len(X_good) > 0:
                    pred_wait = float(model.predict(feat)[0])
                else:
                    pred_wait = default_wait
                # enforce a plausible lower bound
                pred_wait = max(pred_wait, 30.0)

                new_ts = prev_ts + pd.Timedelta(minutes=pred_wait)
                # ensure the new timestamp stays on the same day as the previous one
                new_ts = new_ts.replace(
                    year=prev_ts.year, month=prev_ts.month, day=prev_ts.day
                )
                g.iat[pos, g.columns.get_loc("_ts")] = new_ts

        return g

    d = d.groupby("CaseID", group_keys=False).apply(_repair_case)

    # --------------------------------------------------------------------- #
    # 7.  Assemble final output
    # --------------------------------------------------------------------- #
    d["Timestamp_repaired"] = d["_ts"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out = d[["CaseID", "Activity", "Timestamp_repaired"]].reset_index(drop=True)
    return out
