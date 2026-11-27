import json

import pytest

from bpm import llm_client, query_engine, trace_summary
from bpm.safe_exec import UnsafeCodeError, run_snippet

CFG = llm_client.ModelConfig("Model A", "openai_compatible", "fake-model", api_key="x")


def fake(text):
    return lambda cfg, system, user, max_tokens=0: llm_client.LLMResult(text, cfg.model, cfg.provider, 10, 20, 0.1)


def test_query_engine_runs_generated_code(log, monkeypatch):
    payload = {"code": "result = df.groupby('User')['Cost'].sum().reset_index()",
               "chart": {"type": "bar", "x": "User", "y": "Cost"}, "explanation": "Cost per user"}
    monkeypatch.setattr(llm_client, "complete", fake(f"```json\n{json.dumps(payload)}\n```"))
    ans = query_engine.ask("cost per user", log, CFG)
    assert ans.error is None
    assert ans.table["Cost"].sum() == log["Cost"].sum()
    assert query_engine.make_chart(ans.table, ans.chart) is not None


def test_query_engine_reports_bad_code(log, monkeypatch):
    payload = {"code": "import os\nresult = 1", "chart": {"type": "none"}, "explanation": ""}
    monkeypatch.setattr(llm_client, "complete", fake(f"```json\n{json.dumps(payload)}\n```"))
    assert "imports are not allowed" in query_engine.ask("x", log, CFG).error


def test_safe_exec_blocks_dunder(log):
    with pytest.raises(UnsafeCodeError):
        run_snippet("result = df.__class__", log)


def test_trace_summary_facts(log, monkeypatch):
    monkeypatch.setattr(llm_client, "complete", fake("A summary."))
    facts, res = trace_summary.summarise(log, "Case_5", CFG)
    assert res.text == "A summary."
    assert facts["total_cost_usd"] == int(log[log.CaseID == "Case_5"].Cost.sum())
    assert facts["data_quality_warnings"]
    assert "Case_5" in trace_summary.template_summary(facts)


def test_missing_key_is_reported():
    res = llm_client.complete(llm_client.ModelConfig("Model B", "openai_compatible", "m", None), "s", "u")
    assert not res.ok and "No API key" in res.error