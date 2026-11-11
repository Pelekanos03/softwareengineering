"""Dashboard - the landing page of the site."""
from pathlib import Path

import plotly.express as px
import streamlit as st

from bpm import ui
from bpm.data_loader import ACTIVITY_ORDER, enrich
from bpm.timestamp_errors import CONFIRMED_TYPES, detect_errors

ui.page_setup()
raw, fixed = ui.raw_log(), ui.repaired_log()
flags = detect_errors(raw, include_outliers=False)
flags = flags[flags["error_type"].isin(CONFIRMED_TYPES)]
data = enrich(fixed)
cases = data.groupby("CaseID").agg(duration_h=("case_duration_h", "first"), cost=("case_cost", "first"),
                                   start=("case_start", "first"))

ui.hero(
    "Process intelligence for insurance claims",
    "ClaimFlow turns a raw claims event log into answers: where the data is wrong, how the process "
    "really runs, where time and money go, and what an AI assistant can tell you about any claim.",
    eyebrow=ui.APP_NAME,
    badges=["pm4py process mining", "Claude + Gemini", "Streamlit", "100 claims · 500 events"],
)

ui.kpis([
    ("Claims", f"{len(cases)}", f"{cases['start'].min():%d %b} – {cases['start'].max():%d %b %Y}"),
    ("Events", f"{len(raw)}", "5 activities, 5 employees"),
    ("Avg cycle time", ui.fmt_minutes(cases["duration_h"].mean() * 60),
     f"fastest {ui.fmt_minutes(cases['duration_h'].min() * 60)}, slowest {ui.fmt_minutes(cases['duration_h'].max() * 60)}"),
    ("Avg cost per claim", f"${cases['cost'].mean():,.0f}", f"total ${cases['cost'].sum():,.0f}"),
    ("Data issues", f"{flags['event_id'].nunique()} events",
     f"in {flags['CaseID'].nunique()} claims · repaired automatically", "alert"),
])

ui.section("The claims journey",
           "Every claim follows the same five steps. Times are typical waits before each step, measured on the repaired log.")
waits = data.groupby(["prev_activity", "Activity"])["waiting_min"].median()
step_stats = data.groupby("Activity").agg(cost=("Cost", "mean"), users=("User", "nunique"))
nodes = [{"name": a, "color": ui.ACTIVITY_COLORS[a],
          "lines": [f"avg cost ${step_stats.loc[a, 'cost']:.0f}", f"{step_stats.loc[a, 'users']} employees"]}
         for a in ACTIVITY_ORDER]
arrows = [f"~{ui.fmt_minutes(waits.get((a, b)))}" for a, b in zip(ACTIVITY_ORDER, ACTIVITY_ORDER[1:])]
ui.process_flow(nodes, arrows)

col1, col2 = st.columns(2)
with col1:
    trend = cases.assign(week=cases["start"].dt.to_period("W").dt.start_time).groupby("week")["duration_h"] \
        .agg(["median", "min", "max"]).reset_index()
    fig = px.line(trend, x="week", y="median", markers=True, title="Cycle time per week (median, hours)",
                  labels={"week": "", "median": "hours"}, color_discrete_sequence=[ui.PALETTE[0]])
    fig.add_scatter(x=trend["week"], y=trend["max"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=trend["week"], y=trend["min"], mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(42,120,214,.12)", name="range (fastest–slowest)", hoverinfo="skip")
    fig.update_traces(selector=dict(name="median"), line=dict(width=2), marker=dict(size=8))
    fig.update_traces(hovertemplate="Week of %{x|%d %b}: %{y:.1f} h<extra></extra>", selector=dict(mode="lines+markers"))
    st.plotly_chart(ui.style_fig(fig, 340, legend=False), width="stretch")
with col2:
    load = data.groupby(["User", "Activity"]).size().reset_index(name="events")
    fig = px.bar(load, x="User", y="events", color="Activity", title="Workload per employee",
                 category_orders={"Activity": ACTIVITY_ORDER}, color_discrete_map=ui.ACTIVITY_COLORS,
                 labels={"User": "", "events": "events handled"})
    fig.update_traces(marker_line_color="white", marker_line_width=1)
    st.plotly_chart(ui.style_fig(fig, 340), width="stretch")

ui.section("Explore", "Each area of the site answers a different question about the process.")
FEATURES = [
    ("views/data_quality.py", "🧪", "Data quality", "Four kinds of timestamp errors, found with plain rules and explained case by case."),
    ("views/process_discovery.py", "🧭", "Process discovery", "Petri nets from the alpha, heuristics and inductive miners, before and after the repair."),
    ("views/performance.py", "⏱️", "Performance", "Waiting times, cycle times, cost drivers and who does what."),
    ("views/ask_data.py", "💬", "Ask the data", "Type a question in plain English and get a table and a chart back."),
    ("views/claim_stories.py", "📖", "Claim stories", "Pick any claim and read what happened, where it got stuck and what it cost."),
    ("views/repair_studio.py", "🛠️", "Repair studio", "Fix the timestamps with statistics, machine learning, or code written by an AI."),
]
FEATURES = [f for f in FEATURES if (Path(__file__).resolve().parent.parent / f[0]).exists()]  # pages are added one by one while building
for row in range(0, len(FEATURES), 3):
    cols = st.columns(3)
    for col, (path, icon, title, text) in zip(cols, FEATURES[row:row + 3]):
        with col.container(border=True):
            st.markdown(f"### {icon} {title}")
            st.write(text)
            st.page_link(path, label=f"Open {title.lower()}", icon=":material/arrow_forward:")

ui.callout("<b>How the AI is used.</b> The language models never invent numbers. They write small pieces of "
           "code that run on the real data, or turn facts we computed into readable text, so every answer "
           "can be checked.", "info")
ui.footer()
