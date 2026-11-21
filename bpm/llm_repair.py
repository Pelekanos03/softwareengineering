"""Q5 - Timestamp repair driven by the two LLMs.

Each LLM is asked, with a prompt per approach, to write a Python function
``repair(df)`` that detects and fixes the timestamp errors:

  statistical  rule/median based imputation
  ml           a scikit-learn model that predicts the missing times

The generated code is run in a separate Python process with a timeout, on a
copy of the log, so a broken or slow answer cannot hang the GUI. The output is
then scored with ``evaluation.score`` exactly like the reference methods.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import llm_client
from .data_loader import ACTIVITY_ORDER

COMMON = f"""You are a process-mining engineer. An insurance-claims event log has timestamp errors.

Input: a pandas DataFrame `df` with one row per event, in file order, columns
  CaseID (str), Activity (str), Timestamp (str or None), User (str), Cost (int).
Every case should contain the activities in this order: {" -> ".join(ACTIVITY_ORDER)}.
All events of a case happen on the same day; waiting times between steps are usually 30-130 minutes.

The errors present in the log are of four kinds:
  1. missing timestamp (None)
  2. truncated timestamp with only the hour, e.g. "2026-09-13T16" (true value is inside that hour)
  3. an event timestamped before the previous event of its case (negative waiting time)
  4. Approve Claim timestamped before Evaluate Claim because the two values were swapped

Write a Python function

    def repair(df: pd.DataFrame) -> pd.DataFrame:

that returns a DataFrame with columns CaseID, Activity, Timestamp_repaired (ISO string
"YYYY-MM-DDTHH:MM:SS") for EVERY input row. Detect the faulty events yourself, change only
those, and leave every correct timestamp exactly as it is.
You may use pandas, numpy, scipy and scikit-learn only. No file or network access, no printing.
Reply with a single ```python code block containing the imports and the function."""

APPROACHES = {
    "statistical": COMMON + """

Approach: STATISTICAL. Estimate the faulty timestamps with descriptive statistics of the
correct events (e.g. median waiting time per transition, interpolation between the
neighbouring events, constraints from the process order). Do not train an ML model.""",
    "ml": COMMON + """

Approach: MACHINE LEARNING. Train a scikit-learn regression model on the correct events
to predict the waiting time before an event (features such as activity, previous
activity, user, cost), then use its predictions to place the faulty events between
their neighbours.""",
}

HARNESS = """
import sys, pandas as pd
ns = {}
exec(open(sys.argv[1]).read(), ns)
df = pd.read_csv(sys.argv[2], dtype={"Timestamp": "string"})
df["Timestamp"] = df["Timestamp"].astype(object).where(df["Timestamp"].notna(), None)
out = ns["repair"](df.copy())
out[["CaseID", "Activity", "Timestamp_repaired"]].to_csv(sys.argv[3], index=False)
"""


@dataclass
class LLMRepairRun:
    model_label: str
    approach: str
    llm: llm_client.LLMResult
    code: str
    repaired: pd.DataFrame | None
    exec_time_s: float = 0.0
    error: str | None = None


def generate_code(cfg: llm_client.ModelConfig, approach: str) -> tuple[str, llm_client.LLMResult]:
    res = llm_client.complete(cfg, "You write correct, self-contained Python code.",
                              APPROACHES[approach], max_tokens=8000)
    return (llm_client.extract_code(res.text) if res.ok else ""), res


def execute(code: str, df: pd.DataFrame, timeout_s: int = 180) -> tuple[pd.DataFrame | None, float, str | None]:
    raw = df[["CaseID", "Activity", "Timestamp", "User", "Cost"]]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "generated.py").write_text(code)
        (tmp / "harness.py").write_text(HARNESS)
        raw.to_csv(tmp / "in.csv", index=False)
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(tmp / "harness.py"), str(tmp / "generated.py"),
                 str(tmp / "in.csv"), str(tmp / "out.csv")],
                capture_output=True, text=True, timeout=timeout_s, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return None, time.perf_counter() - start, f"timeout after {timeout_s}s"
        elapsed = time.perf_counter() - start
        if proc.returncode != 0:
            return None, elapsed, proc.stderr.strip().splitlines()[-1] if proc.stderr else "failed"
        out = pd.read_csv(tmp / "out.csv")
    out["ts_repaired"] = pd.to_datetime(out["Timestamp_repaired"], errors="coerce", format="mixed")
    return out, elapsed, None


def run(cfg: llm_client.ModelConfig, approach: str, df: pd.DataFrame) -> LLMRepairRun:
    code, res = generate_code(cfg, approach)
    if not res.ok or not code:
        return LLMRepairRun(cfg.label, approach, res, code, None, error=res.error or "no code returned")
    repaired, elapsed, err = execute(code, df)
    return LLMRepairRun(cfg.label, approach, res, code, repaired, elapsed, err)
