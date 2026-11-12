"""Claim stories - one claim told as a story, with performance insights."""
import random

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bpm import trace_summary, ui

ui.page_setup()
ui.hero(
    "Claim stories",
    "Pick any claim and see what happened to it: who handled each step, how long every hand-off took "
    "compared with a typical claim, where it got stuck and what it cost the company.",
    eyebrow="AI workspace · Assignment Q4",
    badges=["Facts computed in Python", "Narrative written by the AI", "Bottleneck detection"],
)

settings = st.columns([2, 2, 2])
with settings[1]:
    df = ui.log_picker("story_log")
cfg = ui.model_picker("story_model", container=settings[2])
cases = sorted(df["CaseID"].unique(), key=lambda c: int(c.split("_")[1]))
if "story_case" not in st.session_state:
    st.session_state["story_case"] = "Case_5"
with settings[0]:
    case_id = st.selectbox("Claim", cases, key="story_case")
    st.button("Surprise me", icon=":material/casino:",
              on_click=lambda: st.session_state.update(story_case=random.choice(cases)))

facts = trace_summary.trace_facts(df, case_id)
steps = pd.DataFrame(facts["steps"])
issues = facts["data_quality_warnings"]

status = ui.pill("data issues: " + str(len(issues)), "bad") if issues else ui.pill("clean record", "ok")
order = ui.pill("standard order", "ok") if facts["follows_standard_order"] else ui.pill("unusual order", "bad")
st.markdown(f"### {case_id} &nbsp; {status} {order}", unsafe_allow_html=True)

delta_cost = facts["total_cost_usd"] - facts["average_case_cost_usd"]
b = facts["bottleneck"]
ui.kpis([
    ("Duration", facts["total_duration"], f"average claim: {facts['average_case_duration']}"),
    ("Operational cost", f"${facts['total_cost_usd']:,}",
     f"{'+' if delta_cost >= 0 else '−'}${abs(delta_cost):,.0f} vs average", "alert" if delta_cost > 0 else "good"),
    ("Bottleneck", b["activity"] if b else "–", f"{b['times_slower_than_typical']}× the usual wait" if b else "", "alert" if b and b["times_slower_than_typical"] > 1.3 else "accent"),
    ("Most expensive step", facts["most_expensive_step"], f"${steps['cost_usd'].max()}"),
])

ui.section("Timeline", "Each bar is the wait before a step. The grey marker shows the typical wait for that hand-off.")
s = steps[steps["wait_min"].notna()]
fig = go.Figure()
fig.add_bar(y=s["activity"], x=s["wait_min"], orientation="h", name="this claim",
            marker_color=[ui.ACTIVITY_COLORS.get(a, ui.PALETTE[0]) for a in s["activity"]],
            customdata=s[["user", "timestamp"]],
            hovertemplate="%{y}<br>waited %{x:.0f} min<br>by %{customdata[0]} at %{customdata[1]}<extra></extra>")
fig.add_scatter(y=s["activity"], x=s["typical_wait_min"], mode="markers", name="typical",
                marker=dict(symbol="line-ns", size=26, line=dict(width=3, color="#334155")),
                hovertemplate="typical %{x:.0f} min<extra></extra>")
fig.update_yaxes(autorange="reversed")
fig.update_layout(xaxis_title="minutes waited before the step")
st.plotly_chart(ui.style_fig(fig, 300), width="stretch")

ui.section("The story")
ai_res = st.session_state.get(f"story_{case_id}_{cfg.label}")
if ai_res is not None and ai_res.ok:
    ui.story(ai_res.text)
    ui.usage_caption(ai_res)
else:
    ui.story(trace_summary.template_summary(facts))
    st.caption("Rule-based version, built from the facts below. Use the button to have the AI write it.")
    if ai_res is not None:
        st.error(ai_res.error)
if st.button("Write it with the AI", type="primary", icon=":material/edit_note:", disabled=not cfg.api_key,
             help=None if cfg.api_key else "No API key configured for this model"):
    with st.spinner("Writing…"):
        _, res = trace_summary.summarise(df, case_id, cfg)
    st.session_state[f"story_{case_id}_{cfg.label}"] = res
    st.rerun()

if issues:
    ui.callout("<b>Data issues in this claim:</b> " + "; ".join(issues) +
               ". Durations around these steps are uncertain. Switch to the repaired log for corrected times.", "warning")

with st.expander("Step details"):
    st.dataframe(steps.drop(columns=["wait_min"]), hide_index=True, width="stretch")
with st.expander("Facts given to the AI"):
    st.json(facts)
ui.footer()
