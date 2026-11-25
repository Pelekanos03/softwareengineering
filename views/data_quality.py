"""Data quality - timestamp errors found with rule-based checks (no AI involved)."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bpm import ui
from bpm.timestamp_errors import CONFIRMED_TYPES, EXPLANATIONS, detect_errors

ui.page_setup()
log, fixed = ui.raw_log(), ui.repaired_log()
flags = detect_errors(log)
confirmed = flags[flags["error_type"].isin(CONFIRMED_TYPES)]

ui.hero(
    "Data quality check",
    "Before any analysis we audit every timestamp in the log. Four kinds of errors show up, each with a "
    "clear signature. All checks are ordinary pandas code, so the result is exact and repeatable.",
    eyebrow="Process analytics · Assignment Q1",
    badges=["Rule-based, no AI", "CSV and XES verified identical"],
)

n_cases = confirmed["CaseID"].nunique()
ui.kpis([
    ("Faulty events", confirmed["event_id"].nunique(), f"of {len(log)} events ({confirmed['event_id'].nunique() / len(log):.0%})", "alert"),
    ("Claims affected", n_cases, f"{n_cases / log['CaseID'].nunique():.0%} of all claims", "alert"),
    ("Error types", confirmed["error_type"].nunique(), "missing, truncated, too early, swapped"),
    ("Clean claims", log["CaseID"].nunique() - n_cases, "used as reference for the repair", "good"),
])

ui.section("Error catalogue", "What each error looks like and why it is impossible in a real process.")
counts = confirmed.groupby("error_type")["CaseID"].nunique()
CATALOGUE = [
    ("MISSING", "🕳️", "Missing timestamp", "Example: Case_28 · Verify Documents has no time at all."),
    ("LOW_PRECISION", "✂️", "Truncated to the hour", "Example: Case_13 · Evaluate Claim recorded as “2026-09-13T16”."),
    ("NEGATIVE_GAP", "⏪", "Logged too early", "Example: Case_5 · Approve at 13:55, but Evaluate (the step before) at 14:10."),
    ("ORDER_SWAP", "🔀", "Swapped steps", "Example: Case_4 · Approve at 12:27, Evaluate at 14:22."),
]
ui.cards([{"icon": icon, "title": title, "count": int(counts.get(key, 0)),
           "text": f"{EXPLANATIONS[key]} {example}", "meta": f"{int(counts.get(key, 0))} claims"}
          for key, icon, title, example in CATALOGUE])
ui.callout("<b>A pattern, not noise.</b> Every “too early” approval is exactly 15 minutes before its evaluation, "
           "which points to a systematic recording fault (for example a clock offset) rather than random typos. "
           "The two duration outliers the IQR rule finds sit in those same claims and disappear after the repair.",
           "warning")

ui.section("Where the errors are", "Minutes since the previous step of the same claim, in the order of the file. "
           "Below zero means a step was recorded before the one it follows.")
d = log.sort_values(["case_num", "event_idx"]).copy()
d["gap_min"] = (d["ts"] - d.groupby("CaseID")["ts"].shift()).dt.total_seconds() / 60
first_type = confirmed.groupby("event_id")["error_type"].first()
d["status"] = d["event_id"].map(first_type).fillna("OK")
fig = go.Figure()
ok = d[(d["status"] == "OK") & d["gap_min"].notna()]
fig.add_scatter(x=ok["case_num"], y=ok["gap_min"], mode="markers", name="OK",
                marker=dict(size=7, color="#b9c6d6"), customdata=ok[["CaseID", "Activity"]],
                hovertemplate="%{customdata[0]} · %{customdata[1]}<br>%{y:.0f} min<extra></extra>")
for i, t in enumerate(["NEGATIVE_GAP", "ORDER_SWAP", "LOW_PRECISION"]):
    sub = d[(d["status"] == t) & d["gap_min"].notna()]
    fig.add_scatter(x=sub["case_num"], y=sub["gap_min"], mode="markers", name=t.replace("_", " ").title(),
                    marker=dict(size=11, color=ui.PALETTE[[7, 1, 6][i]], line=dict(color="white", width=2)),
                    customdata=sub[["CaseID", "Activity"]],
                    hovertemplate="%{customdata[0]} · %{customdata[1]}<br>%{y:.0f} min<extra></extra>")
fig.add_hline(y=0, line_color="#94a3b8", line_dash="dot")
fig.update_layout(xaxis_title="claim number", yaxis_title="minutes since previous step")
st.plotly_chart(ui.style_fig(fig, 380), width="stretch")
st.caption("Missing timestamps cannot be plotted; they are listed in the table below.")

ui.section("Inspect a claim", "Pick a claim to compare the recorded timeline with the repaired one.")
case_ids = sorted(confirmed["CaseID"].unique(), key=lambda c: int(c.split("_")[1]))
left, right = st.columns([1, 2])
with left:
    case = st.selectbox("Claim", case_ids, index=case_ids.index("Case_5") if "Case_5" in case_ids else 0)
    for t in confirmed.loc[confirmed["CaseID"] == case, "error_type"].unique():
        ui.callout(f"<b>{t.replace('_', ' ').title()}.</b> {EXPLANATIONS[t]}", "critical")
with right:
    a = log[log["CaseID"] == case][["Activity", "Timestamp", "User"]].rename(columns={"Timestamp": "Recorded"})
    b = fixed[fixed["CaseID"] == case].set_index("Activity")["ts"].dt.strftime("%Y-%m-%d %H:%M")
    a["Repaired"] = a["Activity"].map(b)
    st.dataframe(a, hide_index=True, width="stretch")
    tl = fixed[fixed["CaseID"] == case].sort_values("ts")
    fig = px.scatter(tl, x="ts", y=[""] * len(tl), color="Activity", color_discrete_map=ui.ACTIVITY_COLORS,
                     category_orders={"Activity": list(ui.ACTIVITY_COLORS)}, labels={"ts": "", "y": ""})
    fig.update_traces(marker=dict(size=16, line=dict(color="white", width=2)))
    fig.update_yaxes(visible=False)
    st.plotly_chart(ui.style_fig(fig, 170), width="stretch")

with st.expander("All flagged events"):
    types = st.multiselect("Error types", sorted(flags["error_type"].unique()), default=sorted(flags["error_type"].unique()))
    st.dataframe(flags[flags["error_type"].isin(types)].drop(columns=["explanation"]), hide_index=True, width="stretch")

with st.expander("How the checks work"):
    ui.steps([
        ("Format", "Every value must be a full date and time. Empty values and values that stop at the hour are flagged."),
        ("Ordering", "Inside each claim, a step may not be timestamped before the step recorded just before it."),
        ("Process logic", "The steps must follow Register → Verify → Evaluate → Approve → Close, the order 83 of 100 claims follow."),
        ("Outliers", "Waiting times far outside the normal range for that transition (IQR × 3) are marked as suspicious."),
    ])
    st.caption("Code: bpm/timestamp_errors.py")
ui.footer()
