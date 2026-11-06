"""Q3 - Natural-language questions over the event log.

The LLM never sees the whole log. It receives the schema and a few sample
rows, and answers with a small pandas snippet plus a chart specification. The
snippet is executed locally (``safe_exec``) so every number in the answer comes
from the data, not from the model's memory.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pandas as pd
import plotly.express as px

from . import llm_client
from .data_loader import enrich
from .safe_exec import run_snippet
from .timestamp_errors import CONFIRMED_TYPES, detect_errors

SCHEMA = """DataFrame `df` - one row per event of an insurance-claims process (100 cases, 500 events).
Columns:
  CaseID (str, e.g. "Case_42"), case_num (int 1..100), event_idx (int, position in the case)
  Activity (str): Register Claim, Verify Documents, Evaluate Claim, Approve Claim, Close Claim
  ts (datetime64, may be NaT when the timestamp is missing), Timestamp (raw string)
  User (str): User_A .. User_E, the employee who performed the event
  Cost (int, USD): operational cost of the event
  prev_activity (str or NaN), waiting_min (float): minutes since the previous event of the case
  case_start, case_end (datetime64), case_duration_h (float), case_cost (int, sum of the case)
  ts_error (bool): the event has a known timestamp error, error_type (str or "")"""

SYSTEM_PROMPT = f"""You are a process-mining data assistant. You answer questions about an
event log by writing pandas code.

{SCHEMA}

Rules:
- Reply with ONE JSON object inside a ```json fenced block and nothing else.
- Keys: "code" (Python, assigns the answer to a DataFrame named `result`),
  "chart" (object with "type": one of bar, line, pie, scatter, histogram, box, none;
  and "x", "y", optional "color" naming columns of `result`), "explanation" (one or two
  sentences in the user's language describing what the table shows).
- `df`, `pd` and `np` are already defined. Do not import anything, read files or print.
- Prefer readable column names in `result`, round floats to 2 decimals, sort meaningfully.
- When a user name is written like "User 42" or "User_42", match the `User` column; if it
  does not exist the result is simply empty.
- "waiting time" of an activity = waiting_min of its events; percentages over the total
  should sum to 100."""


@dataclass
class QueryAnswer:
    question: str
    table: pd.DataFrame | None
    chart: dict | None
    explanation: str
    code: str
    llm: llm_client.LLMResult | None = None
    error: str | None = None


def assistant_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = enrich(df)
    flags = detect_errors(df, include_outliers=False)
    flags = flags[flags["error_type"].isin(CONFIRMED_TYPES)]
    types = flags.groupby("event_id")["error_type"].agg(", ".join)
    out["error_type"] = out["event_id"].map(types).fillna("")
    out["ts_error"] = out["error_type"] != ""
    return out


def _parse_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    raw = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    return json.loads(raw)


def ask(question: str, df: pd.DataFrame, cfg: llm_client.ModelConfig) -> QueryAnswer:
    frame = assistant_frame(df)
    sample = frame.head(6).to_csv(index=False)
    user = f"Sample rows:\n{sample}\nQuestion: {question}"
    res = llm_client.complete(cfg, SYSTEM_PROMPT, user, max_tokens=4000)
    if not res.ok:
        return QueryAnswer(question, None, None, "", "", res, res.error)
    try:
        payload = _parse_json(res.text)
        code = payload["code"]
        table = run_snippet(code, frame)
        return QueryAnswer(question, table, payload.get("chart"),
                           payload.get("explanation", ""), code, res)
    except Exception as e:  # noqa: BLE001 - any failure is shown to the user
        return QueryAnswer(question, None, None, "", locals().get("code", res.text), res,
                           f"{type(e).__name__}: {e}")


def make_chart(table: pd.DataFrame, spec: dict | None):
    if table is None or table.empty or not spec or spec.get("type", "none") == "none":
        return None
    kind, x, y, color = spec.get("type"), spec.get("x"), spec.get("y"), spec.get("color")
    cols = set(table.columns)
    if x not in cols or (y and y not in cols and kind != "histogram"):
        return None
    color = color if color in cols else None
    if kind == "bar":
        return px.bar(table, x=x, y=y, color=color)
    if kind == "line":
        return px.line(table, x=x, y=y, color=color, markers=True)
    if kind == "pie":
        return px.pie(table, names=x, values=y)
    if kind == "scatter":
        return px.scatter(table, x=x, y=y, color=color)
    if kind == "histogram":
        return px.histogram(table, x=x, color=color)
    if kind == "box":
        return px.box(table, x=x, y=y, color=color)
    return None


# Deterministic answers to the example questions. They work without an API key
# and are the ground truth used to check the LLM answers.
def preset_claims_by_user_over(frame: pd.DataFrame, user: str = "User_A",
                               threshold: float = 500) -> tuple[pd.DataFrame, dict]:
    cases = (frame[frame["User"] == user].groupby("CaseID")
             .agg(events_by_user=("Activity", "count"), case_cost=("case_cost", "first"))
             .reset_index())
    table = cases[cases["case_cost"] > threshold].sort_values("case_cost", ascending=False)
    return table, {"type": "bar", "x": "CaseID", "y": "case_cost"}


def preset_waiting_times(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    w = frame[frame["waiting_min"].notna() & ~frame["ts_error"]]
    table = (w.groupby("Activity")["waiting_min"].agg(["mean", "median", "sum", "count"])
             .reset_index().rename(columns={"mean": "avg_wait_min", "median": "median_wait_min",
                                            "sum": "total_wait_min", "count": "events"}))
    table["share_of_total_%"] = 100 * table["total_wait_min"] / table["total_wait_min"].sum()
    table = table.sort_values("avg_wait_min", ascending=False).round(2)
    return table, {"type": "pie", "x": "Activity", "y": "share_of_total_%"}


def preset_cost_per_user(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    table = (frame.groupby("User")["Cost"].agg(["sum", "mean", "count"]).reset_index()
             .rename(columns={"sum": "total_cost", "mean": "avg_cost", "count": "events"})
             .round(2).sort_values("total_cost", ascending=False))
    return table, {"type": "bar", "x": "User", "y": "total_cost"}


def preset_case_durations(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    table = (frame.groupby("CaseID").agg(case_duration_h=("case_duration_h", "first"),
                                         case_cost=("case_cost", "first"),
                                         has_error=("ts_error", "any"))
             .reset_index().round(2).sort_values("case_duration_h", ascending=False))
    return table, {"type": "histogram", "x": "case_duration_h", "color": "has_error"}


PRESETS = {
    "Show me all claims handled by User_A whose total cost exceeded $1500":
        lambda f: preset_claims_by_user_over(f, "User_A", 1500),
    "Which activities have the longest waiting times and what is their percentage over the total?":
        preset_waiting_times,
    "Show me all claims handled by User_42 that exceeded $500":
        lambda f: preset_claims_by_user_over(f, "User_42", 500),
    "Total and average cost per user": preset_cost_per_user,
    "Distribution of case durations (hours)": preset_case_durations,
}
