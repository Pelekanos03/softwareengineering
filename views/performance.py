"""Performance - waiting times, cycle times, cost drivers and workload."""
import plotly.express as px
import streamlit as st

from bpm import ui
from bpm.data_loader import ACTIVITY_ORDER, enrich

ui.page_setup()
ui.hero(
    "Performance",
    "Where does the time go and what does it cost? These views use the repaired log, so every claim has "
    "complete, correctly ordered timestamps.",
    eyebrow="Process analytics · Enhancement",
    badges=["Waiting times", "Cycle time", "Cost drivers", "Workload"],
)

data = enrich(ui.repaired_log())
steps_df = data[data["waiting_min"].notna()].copy()
steps_df["transition"] = steps_df["prev_activity"] + " → " + steps_df["Activity"]
cases = data.groupby("CaseID").agg(duration_h=("case_duration_h", "first"), cost=("case_cost", "first"))

trans = (steps_df.groupby("transition")["waiting_min"].agg(["median", "mean", "sum", "count"])
         .reindex([f"{a} → {b}" for a, b in zip(ACTIVITY_ORDER, ACTIVITY_ORDER[1:])]))
trans["share"] = trans["sum"] / trans["sum"].sum()
slowest = trans["mean"].idxmax()
step_cost = data.groupby("Activity")["Cost"].mean().reindex(ACTIVITY_ORDER)
busiest = data["User"].value_counts()

ui.kpis([
    ("Median cycle time", ui.fmt_minutes(cases["duration_h"].median() * 60),
     f"90% of claims under {ui.fmt_minutes(cases['duration_h'].quantile(.9) * 60)}"),
    ("Slowest hand-off", ui.fmt_minutes(trans.loc[slowest, "mean"]), slowest),
    ("Most expensive step", f"${step_cost.max():.0f}", f"{step_cost.idxmax()} (average)"),
    ("Busiest employee", busiest.index[0], f"{busiest.iloc[0]} events · {busiest.iloc[0] / len(data):.0%} of all work"),
])

ui.section("Waiting time between steps", "Spread of the wait before each step. The box holds the middle half of claims.")
fig = px.box(steps_df, x="transition", y="waiting_min", color="Activity", color_discrete_map=ui.ACTIVITY_COLORS,
             points="all", labels={"transition": "", "waiting_min": "minutes"},
             category_orders={"transition": list(trans.index)})
fig.update_traces(marker=dict(size=5, opacity=.55), boxmean=True)
st.plotly_chart(ui.style_fig(fig, 380, legend=False), width="stretch")
share = trans[["median", "mean", "share"]].copy()
share["median"] = share["median"].map(ui.fmt_minutes)
share["mean"] = share["mean"].map(ui.fmt_minutes)
share["share"] = (share["share"] * 100).round(1).astype(str) + "%"
st.dataframe(share.rename(columns={"median": "median wait", "mean": "average wait", "share": "share of all waiting"}),
             width="stretch")
ui.callout("<b>No single bottleneck.</b> The four hand-offs each take a similar 70–80 minutes and a quarter of the "
           "total waiting time. Speeding up the process means shortening every hand-off a little, not fixing one step.",
           "info")

col1, col2 = st.columns(2)
with col1:
    ui.section("Cycle time", "Time from registration to closing, per claim.")
    fig = px.histogram(cases, x="duration_h", nbins=14, labels={"duration_h": "hours"},
                       color_discrete_sequence=[ui.PALETTE[0]])
    fig.update_traces(marker_line_color="white", marker_line_width=2,
                      hovertemplate="%{x} h: %{y} claims<extra></extra>")
    fig.update_layout(yaxis_title="claims")
    st.plotly_chart(ui.style_fig(fig, 320, legend=False), width="stretch")
with col2:
    ui.section("Cost per step", "Average operational cost of each activity.")
    sc = step_cost.reset_index()
    fig = px.bar(sc, x="Activity", y="Cost", color="Activity", color_discrete_map=ui.ACTIVITY_COLORS,
                 labels={"Activity": "", "Cost": "USD"}, text=sc["Cost"].map(lambda v: f"${v:.0f}"))
    fig.update_traces(textposition="outside", cliponaxis=False)
    st.plotly_chart(ui.style_fig(fig, 320, legend=False), width="stretch")

ui.section("Who does what", "Number of steps each employee performed, by activity.")
matrix = data.pivot_table(index="User", columns="Activity", values="CaseID", aggfunc="count").reindex(columns=ACTIVITY_ORDER)
fig = px.imshow(matrix, text_auto=True, color_continuous_scale=ui.SEQUENTIAL, aspect="auto",
                labels={"color": "events", "x": "", "y": ""})
st.plotly_chart(ui.style_fig(fig, 300, legend=False), width="stretch")

users = data.groupby("User").agg(events=("Activity", "count"), claims=("CaseID", "nunique"),
                                 avg_cost=("Cost", "mean"), avg_wait_before=("waiting_min", "mean"))
users["avg_cost"] = users["avg_cost"].map(lambda v: f"${v:.0f}")
users["avg_wait_before"] = users["avg_wait_before"].map(ui.fmt_minutes)
st.dataframe(users.rename(columns={"avg_cost": "avg cost per step", "avg_wait_before": "avg wait before their steps"}),
             width="stretch")
ui.footer()
