# ClaimFlow Insights: process mining and LLMs on an insurance-claims log

Team project for **ΜΗΥΠ 521 – Advanced Topics in Software Engineering** (2026–2027).
It answers the eight questions of *Εργασία ΒΡΜ-GenAI* on `data/insurance_claims_log.csv` / `.xes`
(100 cases, 500 events).

| Question | Where |
|---|---|
| Q1 timestamp errors (code only, no LLM) | `bpm/timestamp_errors.py`, `scripts/run_q1_errors.py`, page **Data quality** |
| Q2 alpha / heuristics / inductive Petri nets | `bpm/process_discovery.py`, `scripts/run_q2_discovery.py`, page **Process discovery** |
| Q3 natural-language assistant with tables and charts | `bpm/query_engine.py`, page **Ask the data** |
| Q4 trace summary with enhancement | `bpm/trace_summary.py`, page **Claim stories** |
| Q5 timestamp repair, 2 LLMs × statistical / ML | `bpm/repair_statistical.py`, `bpm/repair_ml.py`, `bpm/llm_repair.py`, page **Repair studio** |
| Q6 2×2 metric tables, Q7 time and cost | `bpm/benchmark.py`, `bpm/evaluation.py`, `scripts/run_q5_q7_evaluation.py`, page **Benchmark & cost** |
| Q8 report | `report/sections/*.md` → `scripts/build_report.py` → `report/report.docx` |

## The website

`streamlit run app.py` opens **ClaimFlow Insights**, a small website with a shared design system
(`bpm/ui.py`) and these sections:

| Section | Pages |
|---|---|
| Overview | Dashboard: key numbers, the claims journey, cycle-time trend, workload |
| Process analytics | Data quality · Process discovery · Performance (waits, cycle time, cost, who does what) |
| AI workspace | Ask the data (chat) · Claim stories |
| Timestamp lab | Repair studio · Benchmark & cost |
| Project | Method & team (architecture, assignment map, AI status) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Graphviz is needed for the Petri net images: https://graphviz.org/download/
#   macOS: brew install graphviz    Ubuntu: sudo apt install graphviz    Windows: winget install graphviz
```

### API keys (two LLMs)

Copy `.env.example` to `.env` in the project root and paste your two keys after the `=`
(or, for Streamlit Cloud, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`).
Both files are in `.gitignore`, so the keys are never committed.

Both models are free and use OpenAI-compatible APIs, so no credit card is needed:

* **Model A**: Meta Llama 3.3 70B on Groq, free key from <https://console.groq.com/keys> (`MODEL_A_API_KEY`)
* **Model B**: Google Gemini Flash (`gemini-flash-latest`; Google closed `gemini-2.5-flash` to new keys), free key from <https://aistudio.google.com/apikey> (`MODEL_B_API_KEY`)

To use another provider, change `MODEL_X_NAME` and `MODEL_X_BASE_URL`.

The same names also work as environment variables. Without keys, everything that does not
need an LLM still works (Q1, Q2, reference repairs, built-in queries, rule-based summaries).

## Run

```bash
python scripts/run_q1_errors.py              # Q1 tables + figure
python scripts/run_q2_discovery.py           # Q2 Petri nets (raw and repaired)
python scripts/run_q3_q4_examples.py --llm   # Q3/Q4 example answers from both LLMs
python scripts/run_q5_q7_evaluation.py --llm # Q5-Q7 benchmark of all approaches
python scripts/build_report.py               # Q8 report/report.docx
streamlit run app.py                         # the GUI
pytest -q                                    # tests (no API keys needed)
```

## Deploy the GUI (web link for the report)

1. Push this repository to GitHub.
2. On <https://share.streamlit.io> choose **Create app**, select the repo, branch `main` and file `app.py`.
3. Under **Advanced settings → Secrets**, paste the contents of your `secrets.toml`.
4. `packages.txt` installs Graphviz on Streamlit Cloud automatically.
5. Put the resulting `https://….streamlit.app` link on the first page of the report (`report/sections/00_cover.md`).

## How the LLMs are used

The LLMs never compute numbers from memory. In Q3 and Q5 the model writes code that runs on the
data (Q3 snippets run in a restricted namespace, Q5 code runs in a separate process with a time
limit). In Q4 the facts are computed in Python and the model only writes the narrative. This keeps
every answer checkable and is what makes the hallucination metric of Q6 measurable.

## Team

| Member | Part |
|---|---|
| Member 1 | Data loading, Q1 error detection, Q2 process discovery, performance page, report assembly |
| Member 2 | LLM client, website design system and dashboard, Q3 assistant, Q4 claim stories, deployment |
| Member 3 | Q5 statistical / ML / LLM repair, benchmark, Q6 metrics, Q7 cost study |
