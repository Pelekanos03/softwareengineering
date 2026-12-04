"""Q4 - Summary of a single trace with enhancement information.

The facts (durations, comparison with the average case, costs, bottleneck,
data-quality warnings) are computed in Python. The LLM only turns these facts
into a short narrative, which keeps it from inventing numbers.
"""
from __future__ import annotations

import json

import pandas as pd

from . import llm_client
from .query_engine import assistant_frame


def _fmt_minutes(m: float) -> str:
    if pd.isna(m):
        return "unknown"
    if m < 60:
        return f"{m:.0f} min"
    h, mm = divmod(int(round(m)), 60)
    return f"{h} h {mm} min" if mm else f"{h} h"


def trace_facts(df: pd.DataFrame, case_id: str) -> dict:
    frame = assistant_frame(df)
    case = frame[frame["CaseID"] == case_id].sort_values(["ts", "event_idx"], na_position="last")
    if case.empty:
        raise KeyError(f"{case_id} does not exist in the log")

    clean = frame[~frame["ts_error"] & frame["waiting_min"].notna()]
    avg_wait = clean.groupby(["prev_activity", "Activity"])["waiting_min"].mean()
    avg_case_h = clean.groupby("CaseID")["case_duration_h"].first().mean()
    avg_case_cost = frame.groupby("CaseID")["case_cost"].first().mean()

    steps = []
    for r in case.itertuples():
        typical = avg_wait.get((r.prev_activity, r.Activity), float("nan"))
        steps.append({
            "step": len(steps) + 1,
            "activity": r.Activity,
            "user": r.User,
            "timestamp": None if pd.isna(r.ts) else r.ts.strftime("%Y-%m-%d %H:%M"),
            "wait_since_previous": _fmt_minutes(r.waiting_min) if steps else "-",
            "wait_min": None if pd.isna(r.waiting_min) else round(float(r.waiting_min), 1),
            "typical_wait_min": None if pd.isna(typical) else round(float(typical), 1),
            "cost_usd": int(r.Cost),
            "timestamp_problem": r.error_type or None,
        })

    measured = [s for s in steps if s["wait_min"] is not None and s["typical_wait_min"]]
    bottleneck = max(measured, key=lambda s: s["wait_min"] / s["typical_wait_min"], default=None)
    duration_h = float(case["case_duration_h"].iloc[0])
    total_cost = int(case["Cost"].sum())
    return {
        "case_id": case_id,
        "variant": " -> ".join(case["Activity"]),
        "follows_standard_order": list(case["Activity"]) == [
            "Register Claim", "Verify Documents", "Evaluate Claim", "Approve Claim", "Close Claim"],
        "steps": steps,
        "total_duration": _fmt_minutes(duration_h * 60),
        "average_case_duration": _fmt_minutes(avg_case_h * 60),
        "total_cost_usd": total_cost,
        "average_case_cost_usd": round(float(avg_case_cost), 2),
        "most_expensive_step": max(steps, key=lambda s: s["cost_usd"])["activity"],
        "bottleneck": None if bottleneck is None else {
            "step": bottleneck["step"],
            "activity": bottleneck["activity"],
            "wait": _fmt_minutes(bottleneck["wait_min"]),
            "ratio_to_typical_wait": round(bottleneck["wait_min"] / bottleneck["typical_wait_min"], 2),
            "compared_with_typical": "longer than usual"
            if bottleneck["wait_min"] > bottleneck["typical_wait_min"] else "shorter than or equal to usual",
        },
        "data_quality_warnings": [f"step {s['step']} ({s['activity']}): {s['timestamp_problem']}"
                                  for s in steps if s["timestamp_problem"]],
    }


SYSTEM_PROMPT = """You are a process analyst at an insurance company. You receive the facts
of one claim (a trace of an event log) as JSON and write a short summary for a manager.

Write 4-6 sentences of plain prose that:
- tell the story of the claim in order: who did each step and how long it took,
- compare its duration and cost with the average claim,
- name the bottleneck step and compare its wait with the usual wait (ratio_to_typical_wait below 1 means it was faster than usual),
- mention the operational cost in USD,
- mention any timestamp problems and that the related durations are uncertain.
Use only numbers that appear in the JSON. Do not invent causes, people or amounts."""


def summarise(df: pd.DataFrame, case_id: str, cfg: llm_client.ModelConfig):
    facts = trace_facts(df, case_id)
    res = llm_client.complete(cfg, SYSTEM_PROMPT, json.dumps(facts, indent=2), max_tokens=2000)
    return facts, res


def template_summary(facts: dict) -> str:
    """Rule-based summary used without an API key (and as a reference text)."""
    s = facts["steps"]
    parts = [f"{facts['case_id']} was registered by {s[0]['user']} on {s[0]['timestamp']}."]
    for step in s[1:]:
        parts.append(f"{step['activity']} was done by {step['user']} after {step['wait_since_previous']}.")
    parts.append(f"The whole claim took {facts['total_duration']} (average {facts['average_case_duration']}) "
                 f"and cost ${facts['total_cost_usd']} in operational overhead "
                 f"(average ${facts['average_case_cost_usd']:.0f}).")
    if facts["bottleneck"]:
        b = facts["bottleneck"]
        parts.append(f"The bottleneck was step {b['step']} ({b['activity']}), {b['wait']}, "
                     f"{b['ratio_to_typical_wait']}x the usual waiting time.")
    if facts["data_quality_warnings"]:
        parts.append("Timestamp problems: " + "; ".join(facts["data_quality_warnings"]) + ".")
    return " ".join(parts)
