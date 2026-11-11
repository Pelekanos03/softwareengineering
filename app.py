"""ClaimFlow Insights - entry point and site navigation.  Run with:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="ClaimFlow Insights", page_icon="📊", layout="wide")

HERE = Path(__file__).resolve().parent
SITE = {  # section -> [(file, title, icon)]
    "Overview": [("views/home.py", "Dashboard", ":material/space_dashboard:")],
    "Process analytics": [
        ("views/data_quality.py", "Data quality", ":material/rule:"),
        ("views/process_discovery.py", "Process discovery", ":material/account_tree:"),
        ("views/performance.py", "Performance", ":material/speed:"),
    ],
    "AI workspace": [
        ("views/ask_data.py", "Ask the data", ":material/forum:"),
        ("views/claim_stories.py", "Claim stories", ":material/auto_stories:"),
    ],
    "Timestamp lab": [
        ("views/repair_studio.py", "Repair studio", ":material/build:"),
        ("views/benchmark.py", "Benchmark & cost", ":material/leaderboard:"),
    ],
    "Project": [("views/about.py", "Method & team", ":material/info:")],
}

# Only list pages whose file exists, so the site also runs while it is being built page by page.
nav = {}
for section, pages in SITE.items():
    items = [st.Page(f, title=t, icon=i, default=(f == "views/home.py")) for f, t, i in pages if (HERE / f).exists()]
    if items:
        nav[section] = items
st.navigation(nav).run()
