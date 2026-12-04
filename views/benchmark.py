"""Benchmark & cost - how good each repair is, and what it costs in time and money."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from bpm import ui
from bpm.evaluation import metric_tables

ui.page_setup()
ui.hero(
    "Benchmark & cost",
    "The true value of a damaged timestamp is unknown, so we built a test we can grade: damage the clean "
    "claims on purpose, keep the originals as the answer key, and score every repair method against it.",
    eyebrow="Timestamp lab · Assignments Q6 and Q7",
    badges=["Accuracy", "Precision", "Recall", "Hallucination", "Seconds and USD"],
)

results = Path(__file__).resolve().parent.parent / "results"
runs_path = results / "q6_runs.csv"
if not runs_path.exists():
    ui.callout("No results yet. Run <b>python scripts/run_q5_q7_evaluation.py --llm</b> and reload.", "warning")
    st.stop()
runs = pd.read_csv(runs_path)
ok = runs[runs["status"] == "ok"]

ui.steps([
    ("Take clean claims", "The 78 claims without any timestamp error."),
    ("Damage them", "Inject the same four error types at the same rates as the real log (5 / 5 / 5 / 7 claims)."),
    ("Repair", "Run each method: our statistical and ML code, and the code written by each AI."),
    ("Grade", "Compare every repaired time with the original. Our code is scored on 10 random seeds, each AI's code on one."),
])

best = ok.groupby(["model", "approach"])[["f1", "correction_acc", "mae_min", "hallucination"]].mean()
top = best["correction_acc"].idxmax()
ui.kpis([
    ("Runs scored", len(runs), " · ".join(f"{m}: {n}" for m, n in
                                          runs.groupby(runs["model"].str.split(" (", regex=False).str[0])
                                          .size().items())),
    ("Best correction", f"{best.loc[top, 'correction_acc']:.0%}", f"{top[0]} · {top[1]} (within 30 min)", "good"),
    ("Lowest mean error", f"{best['mae_min'].min():.1f} min", "on the damaged events"),
    ("Hallucination", f"{best['hallucination'].min():.0%}", "best method", "good"),
])
if runs["model"].nunique() == 1:
    ui.callout("Only the reference methods have been scored so far. Add API keys and run the evaluation script "
               "with <b>--llm</b> to fill in the columns for the two AI models.", "info")

ui.section("Metric tables", "Rows are the repair approach, columns the model that produced the repair.")
DEFS = {
    "accuracy": "share of all events where the decision (change or keep) was right",
    "precision": "of the events it changed, how many were really wrong",
    "recall": "of the wrong events, how many it changed",
    "f1": "balance of precision and recall",
    "correction_acc": "share of wrong events fixed to within 30 minutes",
    "mae_min": "mean error of the fixed times, in minutes (lower is better)",
    "hallucination": "share of changes that were not justified (lower is better)",
}
NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1 score",
         "correction_acc": "Correction accuracy", "mae_min": "Mean absolute error (min)", "hallucination": "Hallucination rate"}
tables = metric_tables(ok)
# A model/approach whose code crashed on every run has no score: show "failed" instead of a fake 0.
all_cells = runs.groupby(["approach", "model"]).size()
failed = [cell for cell in all_cells.index if cell not in set(map(tuple, ok[["approach", "model"]].values))]
failed_runs = runs[runs["status"] != "ok"]
if len(failed_runs):
    ui.callout("<b>Some AI-written code crashed.</b> " + "; ".join(
        f"{r.model} · {r.approach}: {r.status}" for r in failed_runs.itertuples())
        + ". A crashed run has no score, so it shows as “failed” in the tables.", "warning")
# Short column names so all three columns fit in the half-width cards; the full model names are in the caption.
SHORT = {m: ("Our code" if m.startswith("reference") else m.split(" (")[0]) for m in runs["model"].unique()}
order = sorted(runs["model"].unique(), key=lambda m: (m.startswith("reference"), m))
st.caption(" · ".join(f"**{SHORT[m]}** = {m.split(' (')[1].rstrip(')') if '(' in m else m}" for m in order))
cols = st.columns(2)
for i, (metric, table) in enumerate(tables.items()):
    table = table.reindex(index=sorted(runs["approach"].unique()), columns=order).astype(object)
    for approach, model in failed:
        table.loc[approach, model] = "failed"
    nice = table.map(lambda v: v if isinstance(v, str) else ("–" if pd.isna(v) else
                     (f"{v:.1f}" if metric == "mae_min" else f"{v:.0%}")))
    nice = nice.rename(columns=SHORT, index={"ml": "Machine learning", "statistical": "Statistical"})
    nice.index.name = ""
    with cols[i % 2].container(border=True):
        st.markdown(f"**{NAMES[metric]}**  \n<span style='color:#64748b;font-size:13px'>{DEFS[metric]}</span>",
                    unsafe_allow_html=True)
        st.dataframe(nice, width="stretch")

ui.section("Seed by seed", "Correction accuracy of each run, to show how stable the methods are.")
fig = px.strip(ok, x="approach", y="correction_acc", color="model", labels={"approach": "", "correction_acc": "fixed within 30 min"},
               hover_data=["seed", "mae_min"])
fig.update_traces(marker=dict(size=11, line=dict(color="white", width=2)))
fig.update_yaxes(tickformat=".0%", range=[min(0.5, ok["correction_acc"].min() - 0.05), 1.02])
st.plotly_chart(ui.style_fig(fig, 320), width="stretch")

ui.section("Time and cost", "Average per repair: time spent waiting for the AI, time running the code, tokens and USD.")
cost_path = results / "q7_cost.csv"
if cost_path.exists():
    cost = pd.read_csv(cost_path)
    cost["total_time_s"] = cost["llm_time_s"] + cost["exec_time_s"]
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(cost, x="model", y="total_time_s", color="approach", barmode="group",
                     labels={"model": "", "total_time_s": "seconds"}, title="Seconds per repair")
        st.plotly_chart(ui.style_fig(fig, 300), width="stretch")
    with c2:
        fig = px.bar(cost, x="model", y="cost_usd", color="approach", barmode="group",
                     labels={"model": "", "cost_usd": "USD"}, title="Cost per repair")
        st.plotly_chart(ui.style_fig(fig, 300), width="stretch")
    st.dataframe(cost, hide_index=True, width="stretch")
    ui.callout("Our own methods run in well under a second and cost nothing. An AI call adds seconds and a small fee, "
               "but the code it writes can be reused, so that cost is paid once and not per claim.", "info")

with st.expander("All runs"):
    st.dataframe(runs, hide_index=True, width="stretch")
ui.footer()
