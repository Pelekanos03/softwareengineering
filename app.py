"""ClaimFlow Insights - entry point and site navigation.  Run with:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="ClaimFlow Insights", page_icon="", layout="wide")

HERE = Path(__file__).resolve().parent
SITE = {  # section -> [(file, title)]
    "Overview": [("views/home.py", "Dashboard")],
    "Process analytics": [
        ("views/data_quality.py", "Data quality"),
        ("views/process_discovery.py", "Process discovery"),
        ("views/performance.py", "Performance"),
    ],
    "AI workspace": [
        ("views/ask_data.py", "Ask the data"),
        ("views/claim_stories.py", "Claim stories"),
    ],
    "Timestamp lab": [
        ("views/repair_studio.py", "Repair studio"),
        ("views/benchmark.py", "Benchmark & cost"),
    ],
    "Project": [("views/about.py", "Method & team")],
}

# Only list pages whose file exists, so the site also runs while it is being built page by page.
nav = {}
for section, pages in SITE.items():
    items = [st.Page(f, title=t, default=(f == "views/home.py")) for f, t in pages if (HERE / f).exists()]
    if items:
        nav[section] = items
st.navigation(nav).run()
