"""Ask the data - natural-language questions answered with tables and charts."""
import streamlit as st

from bpm import query_engine, ui

ui.page_setup()
ui.hero(
    "Ask the data",
    "Ask a question about the claims in plain English. The assistant writes a small pandas query, the app runs "
    "it on the real data, and you get a table and a chart back, with the code if you want to check it.",
    eyebrow="AI workspace · Assignment Q3",
    badges=["Natural language → pandas", "Runs locally on the data", "Guarded code execution"],
)

settings = st.columns([2, 2, 1])
cfg = ui.model_picker("ask_model", container=settings[0])
with settings[1]:
    df = ui.log_picker("ask_log")
with settings[2]:
    st.write("")
    if st.button("Clear chat", icon=":material/delete_sweep:", width="stretch"):
        st.session_state["ask_history"] = []

frame = query_engine.assistant_frame(df)
history = st.session_state.setdefault("ask_history", [])

ui.steps([
    ("You ask", "Any question about claims, steps, employees, costs or waiting times."),
    ("The AI writes a query", "It only sees the column names and six sample rows, never the full data."),
    ("The app runs it", "The query runs on the real log, so every number comes from the data."),
])

SHORT = {  # button label -> full question
    "Claims by User_A over $1,500": "Show me all claims handled by User_A whose total cost exceeded $1500",
    "Longest waiting times": "Which activities have the longest waiting times and what is their percentage over the total?",
    "Claims by User_42 over $500": "Show me all claims handled by User_42 that exceeded $500",
    "Cost per employee": "Total and average cost per user",
    "Case durations": "Distribution of case durations (hours)",
}
st.markdown("**Try one of these**")
picked = None
labels = list(SHORT)
for row in range(0, len(labels), 3):
    for col, label in zip(st.columns(3), labels[row:row + 3]):
        if col.button(label, width="stretch", key=f"chip_{label}", icon=":material/lightbulb:", help=SHORT[label]):
            picked = SHORT[label]

question = st.chat_input("Ask about the claims…") or picked


def answer(q: str):
    if cfg.api_key:
        return query_engine.ask(q, df, cfg)
    if q in query_engine.PRESETS:
        table, chart = query_engine.PRESETS[q](frame)
        return query_engine.QueryAnswer(q, table, chart, "Built-in answer (no AI key configured).",
                                        "# see bpm/query_engine.py, PRESETS")
    return query_engine.QueryAnswer(q, None, None, "", "", error=(
        "The AI is off because no API key is configured. The suggested questions have built-in answers; "
        "add a key (README → API keys) to ask anything else."))


if question:
    with st.spinner("Working on it…"):
        history.append(answer(question))

for ans in history:
    with st.chat_message("user", avatar=":material/person:"):
        st.write(ans.question)
    with st.chat_message("assistant", avatar=":material/insights:"):
        if ans.error:
            st.warning(ans.error)
        else:
            if ans.explanation:
                st.write(ans.explanation)
            if ans.table is not None and ans.table.empty:
                st.info("No matching records. The data has no rows that satisfy this question.")
            else:
                fig = query_engine.make_chart(ans.table, ans.chart)
                if fig is not None:
                    for trace in fig.data:  # keep each activity in its site-wide colour
                        if trace.type == "pie" and set(trace.labels) <= set(ui.ACTIVITY_COLORS):
                            trace.marker.colors = [ui.ACTIVITY_COLORS[label] for label in trace.labels]
                    st.plotly_chart(ui.style_fig(fig, 340), width="stretch", key=f"fig_{id(ans)}")
                st.dataframe(ans.table, hide_index=True, width="stretch")
        if ans.code:
            with st.expander("Show the query"):
                st.code(ans.code, language="python")
        ui.usage_caption(ans.llm)

if not history:
    ui.callout("Good to know: the log has five employees (User_A to User_E) and no single step costs more than "
               "$500. A question about “User_42” should therefore return an empty table. That is a handy way to "
               "check that an assistant does not make things up.", "info")
ui.footer()
