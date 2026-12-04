"""Process discovery - Petri nets from the alpha, heuristics and inductive miners."""
import plotly.express as px
import streamlit as st

from bpm import ui
from bpm.data_loader import to_pm4py
from bpm.process_discovery import metrics_table, mine, save_dfg, variants_table

ui.page_setup()
ui.hero(
    "Process discovery",
    "Three classic algorithms reconstruct the process model straight from the event log. Comparing them on "
    "the original and the repaired log shows exactly how much the timestamp errors distort what we see.",
    eyebrow="Process analytics · Assignment Q2",
    badges=["α-miner", "Heuristics miner", "Inductive miner", "Token-based replay"],
)


@st.cache_resource
def discover(name):
    df = ui.raw_log() if name == "original" else ui.repaired_log()
    models = mine(df, name if name == "repaired" else "raw")
    dfg = save_dfg(df, name if name == "repaired" else "raw")
    return models, variants_table(to_pm4py(df)), dfg


choice = st.segmented_control("Event log", ["Original (with errors)", "Repaired"], default="Original (with errors)")
key = "repaired" if choice == "Repaired" else "original"
models, variants, dfg_path = discover(key)
table = metrics_table(models).set_index("miner")

ui.kpis([
    ("Process variants", len(variants), "distinct step orders", "alert" if len(variants) > 1 else "good"),
    ("Main variant", f"{variants['cases'].iloc[0]} claims", "follow the standard order"),
    ("Sound models", f"{int(table['sound'].sum())} / 3", "can always finish correctly", "good" if table["sound"].all() else "alert"),
    ("Best precision", f"{table['precision'].max():.2f}", "1.0 = allows nothing extra"),
])

if key == "original":
    ui.callout("<b>What goes wrong.</b> The swapped and early approvals make it look as if Evaluate and Approve can "
               "happen in any order, and missing timestamps make steps look optional. Each miner reacts differently, "
               "so the three models disagree.", "warning")
else:
    ui.callout("<b>After the repair</b> all three miners find the same sequential model with perfect fitness and "
               "precision. The differences on the original log were caused only by the timestamp errors.", "good")

ui.section("The three models")
DESCRIPTIONS = {
    "alpha": "Builds the net from direct “follows” relations. It has no notion of noise, so a single wrong order "
             "changes the structure. On the original log it marks Evaluate and Approve as parallel and the net is not sound.",
    "heuristics": "Uses frequencies and a dependency threshold, so rare orders are treated as noise and dropped. "
                  "The model looks clean, but only the claims that match it replay perfectly.",
    "inductive": "Always produces a sound, block-structured model that fits every claim. It does that by adding "
                 "skips and parallel blocks, which lowers precision: the model allows behaviour that is not valid.",
}
tabs = st.tabs([m.miner.title() + " miner" for m in models])
for tab, m in zip(tabs, models):
    with tab:
        left, right = st.columns([3, 1])
        with left:
            if m.image and m.image.exists():
                st.image(str(m.image), width="stretch")
        with right:
            st.metric("Fitness", f"{m.metrics['fitness']:.2f}")
            st.metric("Precision", f"{m.metrics['precision']:.2f}")
            st.metric("Fully fitting claims", f"{m.metrics['perc_fit_traces']:.0f}%")
            st.markdown(ui.pill("sound" if m.metrics["sound"] else "not sound",
                                "ok" if m.metrics["sound"] else "bad"), unsafe_allow_html=True)
        st.write(DESCRIPTIONS[m.miner])

ui.section("Side-by-side quality", "Token-based replay of every claim on every model.")
show = table[["fitness", "perc_fit_traces", "precision", "generalization", "simplicity", "places", "transitions", "sound"]]
st.dataframe(show.rename(columns={"perc_fit_traces": "fitting claims %"}), width="stretch")
long = table.reset_index().melt(id_vars="miner", value_vars=["fitness", "precision", "generalization", "simplicity"])
fig = px.bar(long, x="variable", y="value", color="miner", barmode="group", labels={"variable": "", "value": ""},
             range_y=[0, 1.05], title="Quality dimensions (higher is better)")
st.plotly_chart(ui.style_fig(fig, 330), width="stretch")

# Stacked, full width: side by side the variant text was cut off and the graph was too small to read.
ui.section("Variants", "How many claims follow each order of steps.")
v = variants.copy()
v["variant"] = v["variant"].str.replace(" -> ", " → ")
st.dataframe(v, hide_index=True, width="stretch",
             column_config={"variant": st.column_config.TextColumn("variant", width="large")})
ui.section("Directly-follows graph", "Every observed “A then B” transition with its frequency.")
st.image(str(dfg_path), width="stretch")
ui.footer()
