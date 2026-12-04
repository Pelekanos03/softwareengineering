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
import sklearn

from . import llm_client
from .data_loader import ACTIVITY_ORDER

# A pandas 3 change that code written for pandas 2 often trips over.
PANDAS3_NOTE = (" (e.g. in pandas 3 groupby().apply() no longer passes the grouping columns to the function)"
                if int(pd.__version__.split(".")[0]) >= 3 else "")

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
The code runs with Python {sys.version_info.major}.{sys.version_info.minor}, pandas {pd.__version__} and scikit-learn {sklearn.__version__}:
write code for these versions{PANDAS3_NOTE}.

Avoid these two bugs, which broke earlier answers:
  - Keep CaseID as a normal column the whole time. Do not rely on groupby().apply() to keep the
    grouping column; loop over `for case_id, g in df.groupby("CaseID", sort=False)` or use transform.
  - Every output row must get a real timestamp. Never call .strftime() or .isoformat() on a value
    that can be NaT: fill any time you could not estimate (e.g. from the previous event plus the
    median wait) before formatting, or format the whole column with Series.dt.strftime.
Reply with a single ```python code block containing the imports and the function."""

FIX_PROMPT = """Your function `repair(df)` failed when it was run on the event log:

```python
{code}
```

Error (end of the traceback):
{error}

Fix the bug and return the complete corrected code, same task and same rules as before.
Reply with a single ```python code block."""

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
if "CaseID" not in out.columns:          # grouping column moved to the index
    out = out.reset_index()
ts = out["Timestamp_repaired"]
if pd.api.types.is_datetime64_any_dtype(ts):   # datetimes instead of ISO strings: format them here
    out["Timestamp_repaired"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%S")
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
    attempts: int = 1
    first_error: str | None = None


def _add(a: llm_client.LLMResult, b: llm_client.LLMResult) -> llm_client.LLMResult:
    """One LLMResult for two calls: times and tokens add up, the last call's text and error win."""
    return llm_client.LLMResult(b.text, b.model, b.provider,
                                input_tokens=a.input_tokens + b.input_tokens,
                                output_tokens=a.output_tokens + b.output_tokens,
                                latency_s=a.latency_s + b.latency_s, error=b.error)


def generate_code(cfg: llm_client.ModelConfig, approach: str) -> tuple[str, llm_client.LLMResult]:
    res = llm_client.complete(cfg, "You write correct, self-contained Python code.",
                              APPROACHES[approach], max_tokens=8000)
    return (llm_client.extract_code(res.text) if res.ok else ""), res


def fix_code(cfg: llm_client.ModelConfig, approach: str, code: str,
             error: str) -> tuple[str, llm_client.LLMResult]:
    """Send the crashing code and its error back to the model once, for a corrected version."""
    res = llm_client.complete(cfg, "You write correct, self-contained Python code.",
                              APPROACHES[approach] + "\n\n" + FIX_PROMPT.format(code=code, error=error),
                              max_tokens=8000)
    return (llm_client.extract_code(res.text) if res.ok else ""), res


def generate_working_code(cfg: llm_client.ModelConfig, approach: str, log: pd.DataFrame,
                          retries: int = 2) -> tuple[str, llm_client.LLMResult, list[tuple[str, str | None]]]:
    """Generate code and, if it crashes on the given (real) log, ask for a fix up to `retries` times.

    Only the error message is sent back, never the answer key, so a retry cannot leak
    the benchmark. Returns the final code, the combined usage of all calls and the
    list of (code, error) per attempt.
    """
    code, res = generate_code(cfg, approach)
    history: list[tuple[str, str | None]] = []
    total = res
    for attempt in range(retries + 1):
        if not res.ok or not code:
            history.append((code, res.error or "no code returned"))
            break
        _, _, err = execute(code, log)
        history.append((code, err))
        if err is None or attempt == retries:
            break
        code, res = fix_code(cfg, approach, code, err)
        total = _add(total, res)
    return code, total, history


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
            # Keep the end of the traceback: the line and the error, which the fix prompt needs.
            return None, elapsed, "\n".join(proc.stderr.strip().splitlines()[-12:]) if proc.stderr else "failed"
        out = pd.read_csv(tmp / "out.csv")
    out["ts_repaired"] = pd.to_datetime(out["Timestamp_repaired"], errors="coerce", format="mixed")
    return out, elapsed, None


def run(cfg: llm_client.ModelConfig, approach: str, df: pd.DataFrame,
        retries: int = 2) -> LLMRepairRun:
    code, res, history = generate_working_code(cfg, approach, df, retries)
    first_error = history[0][1] if history else None
    if not res.ok or not code:
        return LLMRepairRun(cfg.label, approach, res, code, None, error=res.error or "no code returned",
                            attempts=len(history), first_error=first_error)
    repaired, elapsed, err = execute(code, df)
    return LLMRepairRun(cfg.label, approach, res, code, repaired, elapsed, err,
                        attempts=len(history), first_error=first_error)
