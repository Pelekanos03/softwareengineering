"""Repair studio - fix the timestamps with statistics, ML, or code written by an AI."""
import pandas as pd
import plotly.express as px
import streamlit as st

from bpm import llm_repair, ui
from bpm.benchmark import make_benchmark
from bpm.data_loader import ACTIVITY_ORDER
from bpm.evaluation import score

ui.page_setup()
ui.hero(
    "Repair studio",
    "Damaged timestamps are re-estimated from what the clean claims tell us about normal waiting times. "
    "Compare our statistical and machine-learning repairs, or let an AI write its own repair code and test it.",
    eyebrow="Timestamp lab · Assignment Q5",
    badges=["Median imputation", "Gradient boosting", "AI-generated code", "Sandboxed execution"],
)

log = ui.raw_log()
stat, ml = ui.repaired_log("statistical"), ui.repaired_log("ml")
changed = stat["ts"].ne(log["ts"]) | log["ts"].isna()
view = log.loc[changed, ["CaseID", "Activity", "Timestamp"]].copy()
view["Statistical"] = stat.loc[changed, "ts"]
view["ML"] = ml.loc[changed, "ts"]
shift = (view["Statistical"] - pd.to_datetime(view["Timestamp"], errors="coerce", format="mixed")).abs().dt.total_seconds() / 60
in_order = stat.assign(r=stat["Activity"].map({a: i for i, a in enumerate(ACTIVITY_ORDER)})).sort_values(["CaseID", "ts"]) \
    .groupby("CaseID")["r"].apply(lambda r: list(r) == sorted(r)).mean()
agree = (view["Statistical"] - view["ML"]).abs().dt.total_seconds().div(60).le(15).mean()

ui.kpis([
    ("Events repaired", len(view), f"in {view['CaseID'].nunique()} claims"),
    ("Claims in valid order", f"{in_order:.0%}", "after the repair", "good"),
    ("Typical correction", ui.fmt_minutes(shift.median()), "median shift of a recorded time"),
    ("Methods agree", f"{agree:.0%}", "statistical vs ML within 15 min"),
])

ui.steps([
    ("Detect", "The data-quality rules mark the damaged events (missing, truncated, too early, swapped)."),
    ("Learn normal", "From the 78 clean claims: the usual wait for each hand-off (median), or a model that predicts it."),
    ("Estimate", "Swapped pairs are swapped back. Other events are placed between their neighbours using the expected waits."),
    ("Constrain", "Results must stay between the neighbouring steps and, for truncated values, inside the recorded hour."),
])

tab_ref, tab_ai, tab_how = st.tabs(["Before & after", "AI-written repair", "How the methods differ"])

with tab_ref:
    ui.section("Every repaired event", "Recorded value and the two repaired values side by side.")
    show = view.copy()
    for c in ["Statistical", "ML"]:
        show[c] = show[c].dt.strftime("%Y-%m-%d %H:%M")
    show["Recorded"] = show.pop("Timestamp").fillna("— missing —")
    st.dataframe(show[["CaseID", "Activity", "Recorded", "Statistical", "ML"]], hide_index=True, width="stretch", height=320)

    ui.section("Claim timeline", "The recorded steps (top) and the repaired steps (bottom) of one claim.")
    cases = sorted(view["CaseID"].unique(), key=lambda c: int(c.split("_")[1]))
    case = st.selectbox("Claim", cases, index=cases.index("Case_4") if "Case_4" in cases else 0)
    a = log[log["CaseID"] == case].assign(version="Recorded")
    b = stat[stat["CaseID"] == case].assign(version="Repaired")
    both = pd.concat([a, b])[["version", "Activity", "ts", "User"]].dropna(subset=["ts"])
    fig = px.scatter(both, x="ts", y="version", color="Activity", color_discrete_map=ui.ACTIVITY_COLORS,
                     category_orders={"Activity": ACTIVITY_ORDER, "version": ["Recorded", "Repaired"]},
                     hover_data=["User"], labels={"ts": "", "version": ""})
    fig.update_traces(marker=dict(size=16, line=dict(color="white", width=2)))
    st.plotly_chart(ui.style_fig(fig, 260), width="stretch")
    st.download_button("Download the repaired log (CSV)", stat.to_csv(index=False), "repaired_log_statistical.csv",
                       icon=":material/download:")

with tab_ai:
    ui.callout("The AI receives a description of the data and of the four error types, plus instructions for one "
               "approach. It answers with a Python function. That function runs in a separate process with a time "
               "limit, first on a benchmark with known answers, then on the real log.", "info")
    c1, c2, c3 = st.columns([2, 2, 1])
    cfg = ui.model_picker("repair_model", container=c1)
    approach = c2.segmented_control("Approach", list(llm_repair.APPROACHES), default="statistical",
                                    format_func=lambda a: "Statistical" if a == "statistical" else "Machine learning")
    seed = c3.number_input("Benchmark seed", 0, 99, 0)
    with st.expander("Prompt sent to the AI"):
        st.code(llm_repair.APPROACHES[approach or "statistical"], language="markdown")
    if st.button("Generate and test repair code", type="primary", icon=":material/play_arrow:", disabled=not cfg.api_key):
        with st.spinner(f"{cfg.model} is writing code…"):
            # If the code crashes on the real log, the error is sent back (up to twice) for a fix.
            code, res, history = llm_repair.generate_working_code(cfg, approach or "statistical", log)
        st.session_state["repair_run"] = (code, res, approach or "statistical", int(seed), history)
    run = st.session_state.get("repair_run")
    if run:
        code, res, appr, sd, history = run
        ui.usage_caption(res)
        if len(history) > 1:
            fixed = history[-1][1] is None
            st.info(f"The first version crashed ({history[0][1].splitlines()[-1]}), so the error was sent back to the AI "
                    f"{len(history) - 1} time(s)" + (" and it fixed its code." if fixed else ", but it still crashes.")
                    + " Time and tokens above include all calls.")
        if not res.ok:
            st.error(res.error)
        else:
            with st.expander("Generated code", expanded=False):
                st.code(code, language="python")
            damaged, truth = make_benchmark(log, sd)
            repaired, elapsed, err = llm_repair.execute(code, damaged)
            if err:
                st.error(f"The generated code failed on the benchmark: {err.splitlines()[-1]}")
            else:
                s = score(repaired, damaged, truth)
                ui.kpis([
                    ("Precision", f"{s['precision']:.2f}", "changed only real errors"),
                    ("Recall", f"{s['recall']:.2f}", "found the real errors"),
                    ("Within 30 min", f"{s['correction_acc']:.0%}", f"mean error {s['mae_min']:.0f} min"),
                    ("Hallucination", f"{s['hallucination']:.0%}", "unsupported changes", "alert" if s["hallucination"] else "good"),
                ])
                st.caption(f"Ran in {elapsed:.2f}s on benchmark seed {sd}.")
                real, _, _ = llm_repair.execute(code, log)
                if real is not None:
                    real["Recorded"] = log["Timestamp"].values
                    diff = real[real["Recorded"].fillna("") != real["Timestamp_repaired"].fillna("")]
                    ui.section("Changes on the real log")
                    st.dataframe(diff[["CaseID", "Activity", "Recorded", "Timestamp_repaired"]], hide_index=True, width="stretch")
    elif not cfg.api_key:
        ui.callout("The AI is off because no API key is configured for this model.", "warning")

with tab_how:
    ui.cards([
        {"icon": "📐", "title": "Statistical",
         "text": "Uses the <b>median wait</b> of each hand-off in the clean claims and interpolates between the "
                 "neighbouring steps. Transparent, no training, robust to outliers.", "meta": "bpm/repair_statistical.py"},
        {"icon": "🌲", "title": "Machine learning",
         "text": "A <b>gradient boosting</b> model predicts the wait from the step, the previous step, the "
                 "employees, the costs and the weekday. It is chosen by 5-fold cross-validation.", "meta": "bpm/repair_ml.py"},
        {"icon": "🤖", "title": "AI-written code",
         "text": "gpt-oss-120b and Gemini each write their own repair for both approaches. We measure how "
                 "correct their code is and how often it invents changes.", "meta": "bpm/llm_repair.py"},
    ])
    ui.callout("<b>Finding:</b> machine learning does not beat the median here (cross-validated error ≈ 23 min vs "
               "22 min). The waits in this log do not depend on who handles the claim or what it costs, so there is "
               "no extra signal to learn. The simpler method is just as accurate and easier to explain.", "good")
ui.footer()
