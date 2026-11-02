"""Loading the insurance claims event log (CSV or XES) into a pandas DataFrame.

The raw timestamp string is kept in ``Timestamp`` so that malformed values
remain visible for the error analysis (Q1). The parsed value is stored in
``ts`` (NaT when the value is missing or cannot be parsed).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "insurance_claims_log.csv"
XES_PATH = DATA_DIR / "insurance_claims_log.xes"

# Canonical order of the insurance process (the dominant variant of the log).
ACTIVITY_ORDER = [
    "Register Claim",
    "Verify Documents",
    "Evaluate Claim",
    "Approve Claim",
    "Close Claim",
]
FULL_TS_LENGTH = len("2026-09-01T12:53:00")


def _parse_timestamp(value) -> pd.Timestamp:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT
    try:
        return pd.Timestamp(str(value))
    except (ValueError, TypeError):
        return pd.NaT


def _finalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Cost"] = pd.to_numeric(df["Cost"], errors="coerce")
    df["ts"] = df["Timestamp"].map(_parse_timestamp)
    df["case_num"] = df["CaseID"].str.extract(r"(\d+)").astype(int)
    df["event_idx"] = df.groupby("CaseID").cumcount()  # position in the file
    df["event_id"] = df["CaseID"] + "#" + df["event_idx"].astype(str)
    return df.reset_index(drop=True)


def load_csv(path: Path | str = CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"Timestamp": "string"})
    df["Timestamp"] = df["Timestamp"].astype(object).where(df["Timestamp"].notna(), None)
    return _finalise(df)


def load_xes(path: Path | str = XES_PATH) -> pd.DataFrame:
    """Parse XES with ElementTree. pm4py's importer silently drops events whose
    timestamp is missing or truncated, which would hide exactly the errors we
    are asked to find, so we read the XML ourselves."""
    rows = []
    for trace in ET.parse(path).getroot().iter("trace"):
        case_id = next(
            (a.get("value") for a in trace if a.get("key") == "concept:name"), None
        )
        for event in trace.findall("event"):
            attrs = {a.get("key"): a.get("value") for a in event}
            rows.append(
                {
                    "CaseID": case_id,
                    "Activity": attrs.get("concept:name"),
                    "Timestamp": attrs.get("time:timestamp"),
                    "User": attrs.get("org:resource"),
                    "Cost": attrs.get("cost"),
                }
            )
    return _finalise(pd.DataFrame(rows))


def load_log(path: Path | str | None = None) -> pd.DataFrame:
    path = Path(path) if path else CSV_PATH
    return load_xes(path) if path.suffix.lower() == ".xes" else load_csv(path)


def to_pm4py(df: pd.DataFrame, ts_column: str = "ts") -> pd.DataFrame:
    """Return a copy formatted with the standard pm4py column names.

    Events without a usable timestamp are dropped, which is what any
    timestamp-based discovery algorithm has to do with them.
    """
    import pm4py

    out = df[df[ts_column].notna()].copy()
    out = out.rename(
        columns={
            "CaseID": "case:concept:name",
            "Activity": "concept:name",
            "User": "org:resource",
        }
    )
    out["time:timestamp"] = pd.to_datetime(out[ts_column])
    out = out.sort_values(["case:concept:name", "time:timestamp", "event_idx"])
    return pm4py.format_dataframe(
        out,
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )


def enrich(df: pd.DataFrame, ts_column: str = "ts") -> pd.DataFrame:
    """Add per-event performance columns used by the assistant (Q3/Q4).

    waiting_min  minutes since the previous event of the same case
    case_start / case_end / case_duration_h  per-case aggregates
    """
    out = df.copy()
    out = out.sort_values(["case_num", ts_column, "event_idx"], na_position="last")
    prev = out.groupby("CaseID")[ts_column].shift()
    out["prev_activity"] = out.groupby("CaseID")["Activity"].shift()
    out["waiting_min"] = (out[ts_column] - prev).dt.total_seconds() / 60
    g = out.groupby("CaseID")[ts_column]
    out["case_start"] = g.transform("min")
    out["case_end"] = g.transform("max")
    out["case_duration_h"] = (out["case_end"] - out["case_start"]).dt.total_seconds() / 3600
    out["case_cost"] = out.groupby("CaseID")["Cost"].transform("sum")
    return out.sort_values(["case_num", "event_idx"]).reset_index(drop=True)
