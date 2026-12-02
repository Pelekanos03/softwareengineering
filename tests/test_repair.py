"""Q5/Q6 - benchmark, reference repairs, LLM repair (with a fake model) and metrics."""
import pandas as pd

from bpm import llm_client, llm_repair, repair_ml, repair_statistical
from bpm.benchmark import INJECTION_PLAN, make_benchmark
from bpm.data_loader import _finalise
from bpm.evaluation import metric_tables, score
from bpm.timestamp_errors import erroneous_event_ids


def test_benchmark_injects_planned_errors(log):
    damaged, truth = make_benchmark(log, seed=1)
    injected = truth.loc[truth["injected"] != "", "injected"].value_counts().to_dict()
    expected = {k: v * (2 if k == "ORDER_SWAP" else 1) for k, v in INJECTION_PLAN.items()}
    assert injected == expected
    assert len(erroneous_event_ids(damaged)) == sum(expected.values())


def test_identity_repair_scores_zero_recall(log):
    damaged, truth = make_benchmark(log, seed=2)
    identity = damaged.assign(ts_repaired=damaged["ts"])
    s = score(identity, damaged, truth)
    assert s["recall"] == 0 and s["FP"] == 0


def test_reference_repairs_fix_the_benchmark(log):
    damaged, truth = make_benchmark(log, seed=3)
    for fn in (repair_statistical.repair, repair_ml.repair):
        s = score(fn(damaged), damaged, truth)
        assert s["precision"] == 1.0
        assert s["recall"] >= 0.95
        assert s["order_ok"] == 1.0
        assert s["hallucination"] == 0.0


def test_real_log_repair_restores_order(log):
    repaired = repair_statistical.repair(log)
    assert repaired["ts_repaired"].notna().all()
    # Store the repaired log in time order, as a fixed log would be, and check it again.
    again = repaired.drop(columns=["ts"]).rename(columns={"ts_repaired": "ts"})
    again = again.sort_values(["case_num", "ts"]).reset_index(drop=True)
    again["Timestamp"] = again["ts"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    again = _finalise(again[["CaseID", "Activity", "Timestamp", "User", "Cost"]])
    assert erroneous_event_ids(again) == set()


def test_metric_tables_are_two_by_two():
    runs = pd.DataFrame([{"model": m, "approach": a, "accuracy": 1.0, "precision": 1.0,
                          "recall": 1.0, "f1": 1.0, "correction_acc": 1.0, "mae_min": 0.0,
                          "hallucination": 0.0}
                         for m in ("A", "B") for a in ("statistical", "ml")])
    tables = metric_tables(runs)
    assert all(t.shape == (2, 2) for t in tables.values())


def fake(text):
    return lambda cfg, system, user, max_tokens=0: llm_client.LLMResult(text, cfg.model, cfg.provider, 10, 20, 0.1)


CFG = llm_client.ModelConfig("Model A", "openai_compatible", "fake-model", api_key="x")


def test_llm_repair_code_is_executed_and_scored(log, monkeypatch):
    code = '''```python
import pandas as pd
def repair(df):
    out = df.copy()
    out["Timestamp_repaired"] = out["Timestamp"].fillna("2026-01-01T00:00:00")
    return out
```'''
    monkeypatch.setattr(llm_client, "complete", fake(code))
    damaged, truth = make_benchmark(log, 0)
    run = llm_repair.run(CFG, "statistical", damaged)
    assert run.error is None
    s = score(run.repaired, damaged, truth)
    assert s["TP"] == 5 and s["hallucination"] == 1.0  # it changed only the missing ones, to a wrong day


def test_crashing_llm_code_gets_one_fix_up_retry(log, monkeypatch):
    broken = "```python\ndef repair(df):\n    return df['NoSuchColumn']\n```"
    fixed = '''```python
def repair(df):
    out = df.copy()
    out["Timestamp_repaired"] = out["Timestamp"]
    return out
```'''
    prompts = []

    def fake_complete(cfg, system, user, max_tokens=0):
        prompts.append(user)
        text = broken if len(prompts) == 1 else fixed
        return llm_client.LLMResult(text, cfg.model, cfg.provider, 10, 20, 0.1)

    monkeypatch.setattr(llm_client, "complete", fake_complete)
    damaged, _ = make_benchmark(log, 0)
    run = llm_repair.run(CFG, "statistical", damaged)
    assert run.error is None and run.attempts == 2
    assert "NoSuchColumn" in run.first_error
    assert "NoSuchColumn" in prompts[1]                    # the error was sent back
    assert run.llm.input_tokens == 20 and run.llm.output_tokens == 40  # both calls counted
