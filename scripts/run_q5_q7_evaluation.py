"""Q5-Q7 - run every repair approach on the benchmark and on the real log.

Reference methods (our own code):  statistical, ml
LLM methods: Model A / Model B x statistical / ml (code written by the LLM)

Usage:
    python scripts/run_q5_q7_evaluation.py               # reference methods only
    python scripts/run_q5_q7_evaluation.py --llm         # + the LLM runs (needs API keys)
    python scripts/run_q5_q7_evaluation.py --llm --seeds 3 --llm-seeds 1

Outputs (results/): q5_reference_repairs.csv, q5_ml_model_selection.csv,
q6_runs.csv, q6_tables.md, q7_cost.csv, llm_code/*.py, repaired_log_*.csv
"""
import argparse
import time

import _setup  # noqa: F401
import pandas as pd

from bpm import llm_client, llm_repair, repair_ml, repair_statistical
from bpm.benchmark import make_benchmark
from bpm.data_loader import load_log
from bpm.evaluation import metric_tables, score

REFERENCE = {"statistical": repair_statistical.repair, "ml": repair_ml.repair}

parser = argparse.ArgumentParser()
parser.add_argument("--llm", action="store_true", help="also run the two LLMs")
parser.add_argument("--seeds", type=int, default=10, help="benchmark replicas for the reference methods")
parser.add_argument("--llm-seeds", type=int, default=1, help="benchmark replicas scored per LLM run")
parser.add_argument("--fix-retries", type=int, default=2,
                    help="how many times a crashing LLM answer is sent back with its error for a fix")
args = parser.parse_args()

log = load_log()
runs = []

# Model selection for the ML approach (cross-validated MAE of the waiting time).
repair_ml.compare_models(log).to_csv(_setup.RESULTS / "q5_ml_model_selection.csv", index=False)

# Reference methods: benchmark scores + timing.
for seed in range(args.seeds):
    damaged, truth = make_benchmark(log, seed)
    for approach, fn in REFERENCE.items():
        start = time.perf_counter()
        repaired = fn(damaged)
        elapsed = time.perf_counter() - start
        runs.append({"model": "reference (no LLM)", "approach": approach, "seed": seed,
                     "exec_time_s": elapsed, "llm_time_s": 0.0, "input_tokens": 0,
                     "output_tokens": 0, "cost_usd": 0.0, "status": "ok",
                     **score(repaired, damaged, truth)})

# Repaired real log with both reference methods, side by side.
stat, ml = repair_statistical.repair(log), repair_ml.repair(log)
side = stat[stat["repair_note"] != ""][["event_id", "CaseID", "Activity", "User", "Timestamp"]].copy()
side["statistical"] = stat.loc[side.index, "ts_repaired"].dt.strftime("%Y-%m-%d %H:%M")
side["ml"] = ml.loc[side.index, "ts_repaired"].dt.strftime("%Y-%m-%d %H:%M")
side["method"] = stat.loc[side.index, "repair_note"]
side.to_csv(_setup.RESULTS / "q5_reference_repairs.csv", index=False)
(ml.drop(columns=["ts"]).rename(columns={"ts_repaired": "ts"})
 .sort_values(["case_num", "ts"])[["CaseID", "Activity", "ts", "User", "Cost", "repair_note"]]
 .to_csv(_setup.RESULTS / "repaired_log_ml.csv", index=False))

# LLM runs: each model writes code for each approach; the code is scored on the benchmark.
first_try_runs = []
if args.llm:
    code_dir = _setup.RESULTS / "llm_code"
    code_dir.mkdir(exist_ok=True)
    models = llm_client.available_models()
    if not models:
        print("No API keys configured - skipping the LLM runs.")
    for label, cfg in models.items():
        for approach in llm_repair.APPROACHES:
            print(f"{label} ({cfg.model}) - {approach} ...", flush=True)
            # Generate the code; if it crashes on the real log, the error (never the answer
            # key) is sent back for a fix, up to --fix-retries times. The first try and the
            # final code are scored.
            first_code, first_res = llm_repair.generate_code(cfg, approach)
            attempts = [(first_code, first_res, first_res)]
            for _ in range(args.fix_retries):
                code, res, total = attempts[-1]
                if not (res.ok and code):
                    break
                _, _, err = llm_repair.execute(code, log)
                if not err:
                    break
                print(f"  attempt {len(attempts)} failed on the real log ({err.splitlines()[-1]}); "
                      "asking for a fix ...", flush=True)
                code2, res2 = llm_repair.fix_code(cfg, approach, code, err)
                attempts.append((code2, res2, llm_repair._add(total, res2)))
            slug = f"{label.replace(' ', '_')}_{approach}"
            for i, (code, _, _) in enumerate(attempts):
                suffix = "" if i == len(attempts) - 1 else ("_first_try" if i == 0 else f"_try{i + 1}")
                (code_dir / f"{slug}{suffix}.py").write_text(f"# {cfg.model}, attempt {i + 1}\n{code}\n")
            for i, (code, res, total) in enumerate(attempts):
                # Scored rows: the first try, and the final code (the first try again if it worked).
                targets = []
                if i == 0:
                    targets.append(first_try_runs)
                if i == len(attempts) - 1:
                    targets.append(runs)
                for target in targets:
                    usage = res if target is first_try_runs else total
                    for seed in range(args.llm_seeds):
                        damaged, truth = make_benchmark(log, seed)
                        row = {"model": f"{label} ({cfg.model})", "approach": approach, "seed": seed,
                               "attempts": 1 if target is first_try_runs else len(attempts),
                               "llm_time_s": usage.latency_s, "input_tokens": usage.input_tokens,
                               "output_tokens": usage.output_tokens, "cost_usd": usage.cost_usd}
                        if not res.ok or not code:
                            target.append({**row, "status": f"llm error: {res.error}", "exec_time_s": 0.0,
                                           "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                                           "correction_acc": 0.0, "hallucination": 1.0})
                            continue
                        repaired, elapsed, err = llm_repair.execute(code, damaged)
                        if err:
                            # Code that crashes counts as a fully failed (hallucinated) repair.
                            target.append({**row, "status": f"code error: {err.splitlines()[-1]}", "exec_time_s": elapsed,
                                           "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                                           "correction_acc": 0.0, "hallucination": 1.0})
                            continue
                        target.append({**row, "status": "ok", "exec_time_s": elapsed,
                                       **score(repaired, damaged, truth)})
            # Apply the final code to the real log for inspection.
            code = attempts[-1][0]
            repaired, _, err = llm_repair.execute(code, log) if code else (None, 0, "no code")
            if repaired is not None:
                repaired.to_csv(_setup.RESULTS / f"repaired_log_{slug}.csv", index=False)

runs = pd.DataFrame(runs)
runs.to_csv(_setup.RESULTS / "q6_runs.csv", index=False)
if first_try_runs:
    pd.DataFrame(first_try_runs).to_csv(_setup.RESULTS / "q6_runs_first_try.csv", index=False)

# Q6 tables (rows = solution, columns = model).
with open(_setup.RESULTS / "q6_tables.md", "w") as fh:
    for metric, table in metric_tables(runs).items():
        fh.write(f"### {metric}\n\n{table.to_markdown()}\n\n")
        print(f"\n{metric}\n{table}")
    if first_try_runs:
        # The same metrics for the LLM code as first written, before the one fix-up retry.
        first = pd.concat([runs[runs["model"].str.startswith("reference")], pd.DataFrame(first_try_runs)])
        fh.write("## First try only (before the retry)\n\n")
        for metric, table in metric_tables(first).items():
            fh.write(f"### {metric} (first try)\n\n{table.to_markdown()}\n\n")

# Q7 time and cost per (model, approach).
cost = (runs.groupby(["model", "approach"])
        .agg(llm_time_s=("llm_time_s", "mean"), exec_time_s=("exec_time_s", "mean"),
             input_tokens=("input_tokens", "mean"), output_tokens=("output_tokens", "mean"),
             cost_usd=("cost_usd", "mean"), runs=("seed", "count"))
        .round(4).reset_index())
cost.to_csv(_setup.RESULTS / "q7_cost.csv", index=False)
print("\n" + cost.to_string(index=False))
