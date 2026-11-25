"""Q2 - alpha / heuristics / inductive Petri nets on the raw and on the repaired log."""
import _setup  # noqa: F401
import pandas as pd

from bpm import repair_statistical
from bpm.data_loader import load_log, to_pm4py
from bpm.process_discovery import metrics_table, mine, save_dfg, variants_table

raw = load_log()
repaired = repair_statistical.repair(raw)
(repaired.drop(columns=["ts"]).rename(columns={"ts_repaired": "ts"})
 .sort_values(["case_num", "ts"])[["CaseID", "Activity", "ts", "User", "Cost", "repair_note"]]
 .to_csv(_setup.RESULTS / "repaired_log_statistical.csv", index=False))

models = []
for name, df, col in [("raw", raw, "ts"), ("repaired", repaired, "ts_repaired")]:
    variants_table(to_pm4py(df, col)).to_csv(_setup.RESULTS / f"q2_variants_{name}.csv", index=False)
    save_dfg(df, name, col)
    models += mine(df, name, col)

table = metrics_table(models)
table.to_csv(_setup.RESULTS / "q2_model_metrics.csv", index=False)
print(table.to_string(index=False))
