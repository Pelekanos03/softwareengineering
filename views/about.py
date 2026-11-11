"""Method & team - how ClaimFlow is built, the assignment map and who did what."""
import pandas as pd
import streamlit as st

from bpm import llm_client, ui

ui.page_setup()
ui.hero(
    "Method & team",
    "ClaimFlow was built for the ΒΡΜ-GenAI assignment of ΜΗΥΠ 521. This page explains how the pieces fit "
    "together, where each assignment question is answered, and who built what.",
    eyebrow="Project",
    badges=["Python", "pm4py", "scikit-learn", "Streamlit", "Anthropic + OpenAI-compatible APIs"],
)

ui.section("Architecture", "Four layers. Each one only talks to the layer below it.")
ui.process_flow(
    [
        {"name": "Event log", "color": ui.PALETTE[0], "lines": ["CSV and XES", "100 claims, 500 events", "bpm/data_loader.py"]},
        {"name": "Analytics", "color": ui.PALETTE[1], "lines": ["error detection", "process discovery", "repair + evaluation"]},
        {"name": "AI layer", "color": ui.PALETTE[2], "lines": ["Model A: Claude", "Model B: Gemini / OpenAI", "bpm/llm_client.py"]},
        {"name": "Website", "color": ui.PALETTE[6], "lines": ["Streamlit pages", "shared design system", "bpm/ui.py"]},
    ],
    ["clean data", "facts & code", "answers"],
)
ui.callout("<b>Design principle: the AI never computes numbers on its own.</b> When you ask a question, it writes a "
           "query that runs on the data. When it tells a claim's story, it receives facts we computed. When it "
           "repairs timestamps, it writes code that we run and grade. That keeps every answer verifiable.", "info")

ui.section("Assignment map", "Where each question of the assignment is answered on this site and in the code.")
st.dataframe(pd.DataFrame([
    ("Q1", "Find and explain the timestamp errors", "Data quality", "bpm/timestamp_errors.py"),
    ("Q2", "α / heuristics / inductive Petri nets", "Process discovery", "bpm/process_discovery.py"),
    ("Q3", "AI assistant with tables and charts", "Ask the data", "bpm/query_engine.py"),
    ("Q4", "Trace summary with enhancement", "Claim stories", "bpm/trace_summary.py"),
    ("Q5", "Repair with 2 AIs × statistical / ML", "Repair studio", "bpm/repair_*.py, bpm/llm_repair.py"),
    ("Q6", "2×2 accuracy / precision / recall tables", "Benchmark & cost", "bpm/benchmark.py, bpm/evaluation.py"),
    ("Q7", "Time and token cost", "Benchmark & cost", "scripts/run_q5_q7_evaluation.py"),
    ("Q8", "Report with the web link", "–", "report/ → report.docx"),
], columns=["Question", "Asked", "Page", "Code"]), hide_index=True, width="stretch")

ui.section("Team")
ui.cards([
    {"icon": "🧭", "title": "Member 1", "text": "Data loading, data-quality rules, process discovery and the performance views. Assembles the report.",
     "meta": "Data quality · Process discovery · Performance"},
    {"icon": "💬", "title": "Member 2", "text": "AI layer, the website and its design system, the question assistant and claim stories. Deploys the site.",
     "meta": "Dashboard · Ask the data · Claim stories"},
    {"icon": "🛠️", "title": "Member 3", "text": "Statistical, ML and AI-written repairs, the benchmark, the metrics and the cost study.",
     "meta": "Repair studio · Benchmark & cost"},
])

ui.section("AI configuration")
for label, cfg in llm_client.configured_models().items():
    state = ui.pill("connected", "ok") if cfg.api_key else ui.pill("no key · offline", "bad")
    st.markdown(f"**{label}** &nbsp; `{cfg.model}` via {cfg.provider.replace('_', '-')} &nbsp; {state}",
                unsafe_allow_html=True)
st.caption("Keys are read from .streamlit/secrets.toml or environment variables (see README).")
ui.footer()
