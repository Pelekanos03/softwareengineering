"""Q3/Q4 - answers to the example questions and trace summaries.

Without --llm only the built-in (ground-truth) answers are written. With --llm
each configured model answers the same questions, so the report can compare
them with the ground truth.
"""
import argparse

import _setup  # noqa: F401

from bpm import llm_client, query_engine, trace_summary
from bpm.data_loader import load_log

QUESTIONS = [
    "Show me all claims handled by User_42 that exceeded $500",
    "Which activities have the longest waiting times and what is their percentage over the total?",
    "Which user has the highest average cost per event?",
    "How many cases have at least one timestamp error, per error type?",
]
CASES = ["Case_1", "Case_5", "Case_28"]

parser = argparse.ArgumentParser()
parser.add_argument("--llm", action="store_true")
args = parser.parse_args()

log = load_log()
frame = query_engine.assistant_frame(log)
table, _ = query_engine.preset_waiting_times(frame)
table.to_csv(_setup.RESULTS / "q3_waiting_times.csv", index=False)

lines = ["# Q4 rule-based summaries\n"]
for case in CASES:
    lines.append(f"## {case}\n\n{trace_summary.template_summary(trace_summary.trace_facts(log, case))}\n")
(_setup.RESULTS / "q4_summaries_template.md").write_text("\n".join(lines))

if args.llm and not llm_client.available_models():
    print("No API keys configured - skipping the LLM answers.")
elif args.llm:
    out = ["# Q3/Q4 answers by the LLMs\n"]
    for label, cfg in llm_client.available_models().items():
        out.append(f"## {label} ({cfg.model})\n")
        for q in QUESTIONS:
            ans = query_engine.ask(q, log, cfg)
            body = ans.error or ans.table.head(15).to_markdown(index=False)
            usage = f"{ans.llm.latency_s:.1f}s, {ans.llm.input_tokens}+{ans.llm.output_tokens} tokens" if ans.llm else ""
            out.append(f"### {q}\n\n{ans.explanation}\n\n{body}\n\n```python\n{ans.code}\n```\n\n_{usage}_\n")
        for case in CASES:
            _, res = trace_summary.summarise(log, case, cfg)
            out.append(f"### Summary of {case}\n\n{res.text or res.error}\n")
    (_setup.RESULTS / "q3_q4_llm_answers.md").write_text("\n".join(out))
    print("Wrote results/q3_q4_llm_answers.md")
print("Wrote results/q3_waiting_times.csv and results/q4_summaries_template.md")
