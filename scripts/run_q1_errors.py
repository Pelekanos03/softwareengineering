"""Q1 - find and explain the timestamp errors. Writes results/q1_*.csv and a figure."""
import _setup  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from bpm.data_loader import CSV_PATH, XES_PATH, load_csv, load_xes
from bpm.timestamp_errors import detect_errors, summary

csv, xes = load_csv(CSV_PATH), load_xes(XES_PATH)
same = (csv["Timestamp"].fillna("") == xes["Timestamp"].fillna("")).all()
print(f"CSV and XES contain the same timestamps: {same}")

flags = detect_errors(csv)
flags.to_csv(_setup.RESULTS / "q1_errors.csv", index=False)
table = summary(flags)
table.to_csv(_setup.RESULTS / "q1_summary.csv", index=False)
print(table[["error_type", "events", "cases"]].to_string(index=False))
print(f"\nConfirmed erroneous events: {flags[flags.error_type != 'DURATION_OUTLIER'].event_id.nunique()}"
      f" in {flags[flags.error_type != 'DURATION_OUTLIER'].CaseID.nunique()} cases")

# Waiting time per event in file order: negative gaps stand out below zero.
d = csv.sort_values(["case_num", "event_idx"]).copy()
d["gap_min"] = (d["ts"] - d.groupby("CaseID")["ts"].shift()).dt.total_seconds() / 60
bad = set(flags.loc[flags.error_type != "DURATION_OUTLIER", "event_id"])
fig, ax = plt.subplots(figsize=(10, 4))
ok = d[~d.event_id.isin(bad)]
ax.scatter(ok["case_num"], ok["gap_min"], s=10, label="normal events", color="#4c78a8")
err = d[d.event_id.isin(bad)]
ax.scatter(err["case_num"], err["gap_min"], s=40, marker="x", color="#e45756", label="timestamp error")
ax.axhline(0, color="grey", lw=0.8)
ax.set_xlabel("case number")
ax.set_ylabel("minutes since previous event (file order)")
ax.set_title("Waiting time between consecutive events")
ax.legend()
fig.tight_layout()
fig.savefig(_setup.FIGURES / "q1_waiting_times.png", dpi=150)

# Activity order per case: how many cases follow each sequence (by timestamp).
seq = (csv.sort_values(["case_num", "ts", "event_idx"]).groupby("CaseID")["Activity"]
       .agg(" -> ".join).value_counts().rename_axis("sequence by timestamp").reset_index(name="cases"))
seq.to_csv(_setup.RESULTS / "q1_sequences.csv", index=False)
print("\n" + seq.to_string(index=False))
