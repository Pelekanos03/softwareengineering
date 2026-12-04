# openai/gpt-oss-120b, attempt 1
import re
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def repair(df: pd.DataFrame) -> pd.DataFrame:
    """Repair timestamps in an insurance‑claims event log.

    The function detects four kinds of errors (missing, hour‑only, negative waiting,
    swapped Evaluate/Approve) and replaces only the faulty timestamps.  A
    regression model trained on the correct waiting times predicts missing values.
    The returned DataFrame contains the columns ``CaseID``, ``Activity`` and
    ``Timestamp_repaired`` (ISO ``YYYY-MM-DDTHH:MM:SS``).

    Parameters
    ----------
    df : pd.DataFrame
        Input log with columns: CaseID, Activity, Timestamp, User, Cost.

    Returns
    -------
    pd.DataFrame
        Repaired log with the three columns mentioned above.
    """

    # --------------------------------------------------------------------- #
    # 1.  Parse timestamps – recognise hour‑only strings and convert them to
    #     proper pandas timestamps (minutes set to 0).  Invalid strings become NaT.
    # --------------------------------------------------------------------- #
    df = df.copy()

    def _parse_ts(val):
        if pd.isna(val):
            return pd.NaT
        s = str(val)
        # hour‑only like “2026-09-13T16”
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}", s):
            s = f"{s}:00:00"
        try:
            return pd.to_datetime(s, utc=False)
        except Exception:  # pragma: no cover
            return pd.NaT

    df["ts"] = df["Timestamp"].apply(_parse_ts)

    # --------------------------------------------------------------------- #
    # 2.  Detect swapped timestamps of “Approve Claim” / “Evaluate Claim”.
    #     If they appear in the wrong order, swap the timestamps.
    # --------------------------------------------------------------------- #
    for case_id, case_grp in df.groupby("CaseID", sort=False):
        idx_eval = case_grp[case_grp["Activity"] == "Evaluate Claim"].index
        idx_approv = case_grp[case_grp["Activity"] == "Approve Claim"].index
        if not idx_eval.empty and not idx_approv.empty:
            # only consider the first occurrence of each activity
            if idx_approv[0] < idx_eval[0]:
                ts_eval = df.at[idx_eval[0], "ts"]
                ts_approv = df.at[idx_approv[0], "ts"]
                df.at[idx_eval[0], "ts"] = ts_approv
                df.at[idx_approv[0], "ts"] = ts_eval

    # --------------------------------------------------------------------- #
    # 3.  Build training data from *correct* waiting times (positive intervals).
    # --------------------------------------------------------------------- #
    train_rows = []
    for _, case_grp in df.groupby("CaseID", sort=False):
        prev_ts = None
        prev_act = None
        for _, row in case_grp.iterrows():
            cur_ts = row["ts"]
            if prev_ts is not None and pd.notna(prev_ts) and pd.notna(cur_ts):
                wait_min = (cur_ts - prev_ts).total_seconds() / 60.0
                if wait_min >= 0:  # keep only sensible intervals
                    train_rows.append(
                        {
                            "activity": row["Activity"],
                            "prev_activity": prev_act,
                            "user": row["User"],
                            "cost": row["Cost"],
                            "prev_hour": prev_ts.hour,
                            "prev_dayofweek": prev_ts.dayofweek,
                            "wait_min": wait_min,
                        }
                    )
            prev_ts = cur_ts
            prev_act = row["Activity"]

    train_df = pd.DataFrame(train_rows)

    # --------------------------------------------------------------------- #
    # 4.  Fit a regression model on the waiting times (or fall back to a median).
    # --------------------------------------------------------------------- #
    if not train_df.empty:
        X_train = train_df.drop(columns="wait_min")
        y_train = train_df["wait_min"]

        cat_features = ["activity", "prev_activity", "user"]
        num_features = ["cost", "prev_hour", "prev_dayofweek"]

        preproc = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
                ("num", StandardScaler(), num_features),
            ]
        )
        model = GradientBoostingRegressor(random_state=0)
        pipe = Pipeline([("pre", preproc), ("model", model)])
        pipe.fit(X_train, y_train)

        median_wait = np.median(y_train)
    else:  # pragma: no cover
        # No training data – use a simple constant predictor.
        median_wait = 60.0

        class _DummyPipe:
            def predict(self, X):
                return np.full(len(X), median_wait)

        pipe = _DummyPipe()

    # --------------------------------------------------------------------- #
    # 5.  Helper to predict a waiting time given the previous event.
    # --------------------------------------------------------------------- #
    def _predict_wait(prev_ts, prev_act, cur_row):
        feat = {
            "activity": cur_row["Activity"],
            "prev_activity": prev_act,
            "user": cur_row["User"],
            "cost": cur_row["Cost"],
            "prev_hour": prev_ts.hour if pd.notna(prev_ts) else 0,
            "prev_dayofweek": prev_ts.dayofweek if pd.notna(prev_ts) else 0,
        }
        pred = pipe.predict(pd.DataFrame([feat]))[0]
        # Clip to a realistic interval (5 – 180 min)
        return float(np.clip(pred, 5, 180))

    # --------------------------------------------------------------------- #
    # 6.  Repair timestamps case‑by‑case, processing events in the order they
    #     appear in the original file.
    # --------------------------------------------------------------------- #
    repaired = {}  # index → repaired Timestamp (pd.Timestamp)

    for case_id, case_grp in df.groupby("CaseID", sort=False):
        case_grp = case_grp.sort_index()
        # Determine the calendar day of the case from any existing timestamp.
        known_dates = case_grp["ts"].dropna().dt.date.unique()
        case_date = (
            pd.Timestamp(known_dates[0])
            if len(known_dates) > 0
            else pd.Timestamp("2026-01-01")
        )

        prev_ts = None
        prev_act = None

        for idx, row in case_grp.iterrows():
            cur_ts = row["ts"]
            needs_fix = False

            # Missing timestamp
            if pd.isna(cur_ts):
                needs_fix = True
            # Negative waiting time
            elif prev_ts is not None and pd.notna(prev_ts) and cur_ts < prev_ts:
                needs_fix = True

            if needs_fix:
                if prev_ts is None:
                    # First activity missing – place it at midnight of the case day.
                    cur_ts = pd.Timestamp.combine(
                        case_date, pd.Timestamp("00:00:00").time()
                    )
                else:
                    wait = _predict_wait(prev_ts, prev_act, row)
                    cur_ts = prev_ts + pd.Timedelta(minutes=wait)

                # Ensure the timestamp stays on the same day.
                cur_ts = cur_ts.replace(
                    year=case_date.year,
                    month=case_date.month,
                    day=case_date.day,
                )

            repaired[idx] = cur_ts
            prev_ts = cur_ts
            prev_act = row["Activity"]

    # --------------------------------------------------------------------- #
    # 7.  Fill any still‑missing values (unlikely) with the median waiting time.
    # --------------------------------------------------------------------- #
    repaired_series = pd.Series(repaired)
    missing = repaired_series.isna()
    if missing.any():
        for idx in repaired_series[missing].index:
            # Use the previous repaired timestamp if possible.
            pos = df.index.get_loc(idx)
            if pos > 0:
                prev_ts = repaired_series.iloc[pos - 1]
                if pd.isna(prev_ts):
                    prev_ts = pd.Timestamp("2026-01-01")
            else:
                prev_ts = pd.Timestamp("2026-01-01")
            repaired_series.at[idx] = prev_ts + pd.Timedelta(minutes=median_wait)

    # --------------------------------------------------------------------- #
    # 8.  Format the final timestamps as ISO strings.
    # --------------------------------------------------------------------- #
    df["Timestamp_repaired"] = repaired_series.dt.strftime("%Y-%m-%dT%H:%M:%S")
    return df[["CaseID", "Activity", "Timestamp_repaired"]]
