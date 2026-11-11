"""Look and feel of the ClaimFlow website, plus the cached data shared by all pages.

Every page calls ``page_setup()`` first, then builds itself out of the small
components below (hero header, KPI cards, callouts, step cards, ...), so the
whole site shares one visual language. Charts go through ``style_fig()``.
"""
from __future__ import annotations

import html
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import llm_client
from .data_loader import ACTIVITY_ORDER, load_log

os.environ.setdefault("TQDM_DISABLE", "1")

APP_NAME = "ClaimFlow Insights"

# Categorical palette (validated for colour-vision deficiency), fixed order.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ACTIVITY_COLORS = dict(zip(ACTIVITY_ORDER, PALETTE))
SEQUENTIAL = ["#eaf2fc", "#b9d3f3", "#7fb0e8", "#2a78d6", "#174d93"]
STATUS = {"ok": "#1baf7a", "warning": "#eda100", "critical": "#e34948", "info": "#2a78d6"}
INK, INK_2, MUTED, GRID = "#0f172a", "#475569", "#94a3b8", "#e8edf3"
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PALETTE

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }
h1, h2, h3 { letter-spacing: -0.02em; color: #0f172a; }
[data-testid="stSidebar"] { background: #0f1b2d; }
[data-testid="stSidebar"] * { color: #dbe4f0 !important; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: rgba(42,120,214,.28); border-radius: 8px; }
[data-testid="stSidebarNav"] span { font-weight: 500; }

.cf-hero {
  background: linear-gradient(120deg, #0f1b2d 0%, #16365f 55%, #2a78d6 100%);
  border-radius: 18px; padding: 34px 38px; color: #fff; margin-bottom: 22px;
  box-shadow: 0 10px 30px rgba(15,27,45,.18); position: relative; overflow: hidden;
}
.cf-hero:after { content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
  border-radius: 50%; background: rgba(255,255,255,.06); }
.cf-eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: 12px; font-weight: 700;
  color: #9cc3f0; margin-bottom: 8px; }
.cf-hero h1 { color: #fff !important; font-size: 34px; font-weight: 800; margin: 0 0 8px 0; padding: 0; }
.cf-hero p { color: #d6e4f5; font-size: 16px; max-width: 760px; margin: 0; line-height: 1.55; }
.cf-badges { margin-top: 16px; }
.cf-badge { display: inline-block; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22);
  color: #fff; padding: 4px 11px; border-radius: 999px; font-size: 12px; margin: 0 6px 6px 0; font-weight: 500; }

.cf-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin: 4px 0 22px 0; }
.cf-kpi { background: #fff; border: 1px solid #e3e9f1; border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.cf-kpi .label { font-size: 12px; text-transform: uppercase; letter-spacing: .08em; color: #64748b; font-weight: 600; }
.cf-kpi .value { font-size: 28px; font-weight: 800; color: #0f172a; margin-top: 4px; line-height: 1.15; }
.cf-kpi .note { font-size: 12.5px; color: #64748b; margin-top: 4px; }
.cf-kpi.accent { border-top: 4px solid #2a78d6; }
.cf-kpi.alert { border-top: 4px solid #e34948; }
.cf-kpi.good { border-top: 4px solid #1baf7a; }

.cf-section { margin: 30px 0 10px 0; }
.cf-section h2 { font-size: 22px; font-weight: 750; margin: 0; padding: 0; }
.cf-section p { color: #64748b; margin: 4px 0 0 0; font-size: 14.5px; }

.cf-callout { border-radius: 12px; padding: 14px 18px; margin: 10px 0 14px 0; font-size: 14.5px;
  line-height: 1.55; border: 1px solid; }
.cf-callout b { color: inherit; }
.cf-callout.info { background: #eef5fd; border-color: #cfe1f7; color: #16365f; }
.cf-callout.good { background: #ecf9f3; border-color: #c4ecd9; color: #0d5a3d; }
.cf-callout.warning { background: #fff7e6; border-color: #f6dfa8; color: #6b4a00; }
.cf-callout.critical { background: #fdeeee; border-color: #f5c9c9; color: #7a1f1f; }

.cf-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 8px 0 16px 0; }
.cf-card { background: #fff; border: 1px solid #e3e9f1; border-radius: 14px; padding: 18px 20px; height: 100%; }
.cf-card .icon { font-size: 22px; }
.cf-card h4 { margin: 8px 0 6px 0; font-size: 16px; font-weight: 700; color: #0f172a; }
.cf-card p { margin: 0; color: #475569; font-size: 14px; line-height: 1.5; }
.cf-card .meta { margin-top: 10px; font-size: 12px; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.cf-card .count { float: right; font-size: 22px; font-weight: 800; color: #e34948; }

.cf-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 8px 0 18px 0; }
.cf-step { background: #f8fafc; border: 1px solid #e3e9f1; border-radius: 12px; padding: 14px 16px; }
.cf-step .num { display: inline-flex; width: 26px; height: 26px; border-radius: 50%; background: #2a78d6; color: #fff;
  align-items: center; justify-content: center; font-weight: 700; font-size: 13px; }
.cf-step h5 { margin: 8px 0 4px 0; font-size: 14.5px; font-weight: 700; color: #0f172a; }
.cf-step p { margin: 0; font-size: 13.5px; color: #475569; line-height: 1.45; }

.cf-flow { display: flex; align-items: stretch; gap: 0; overflow-x: auto; padding: 6px 2px 14px 2px; }
.cf-node { flex: 1 1 0; min-width: 120px; background: #fff; border: 1px solid #e3e9f1; border-radius: 14px; padding: 14px 14px;
  border-top: 4px solid var(--c); box-shadow: 0 1px 2px rgba(15,23,42,.05); }
.cf-node .name { font-weight: 700; color: #0f172a; font-size: 14.5px; }
.cf-node .sub { font-size: 12.5px; color: #64748b; margin-top: 6px; line-height: 1.5; }
.cf-arrow { display: flex; flex-direction: column; justify-content: center; align-items: center; min-width: 64px; padding: 0 4px;
  color: #64748b; font-size: 12px; text-align: center; }
.cf-arrow .line { font-size: 20px; color: #94a3b8; line-height: 1; }

.cf-story { background: #fff; border-left: 4px solid #2a78d6; border-radius: 10px; padding: 18px 22px;
  font-size: 15.5px; line-height: 1.65; color: #1e293b; box-shadow: 0 1px 3px rgba(15,23,42,.06); }
.cf-pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
.cf-pill.ok { background: #ecf9f3; color: #0d5a3d; }
.cf-pill.bad { background: #fdeeee; color: #7a1f1f; }
.cf-pill.neutral { background: #eef2f7; color: #334155; }

.cf-footer { margin-top: 48px; padding-top: 18px; border-top: 1px solid #e3e9f1; color: #94a3b8; font-size: 12.5px; }
div[data-testid="stTabs"] button p { font-weight: 600; }
</style>
"""


def page_setup():
    """Call at the top of every page."""
    st.markdown(CSS, unsafe_allow_html=True)


def _e(text) -> str:
    return html.escape(str(text))


def _rich(text: str) -> str:
    """Escape text but keep <b>..</b> for emphasis."""
    return _e(text).replace("&lt;b&gt;", "<b>").replace("&lt;/b&gt;", "</b>")


def hero(title: str, subtitle: str, eyebrow: str = "", badges: list[str] | None = None):
    badge_html = "".join(f'<span class="cf-badge">{_e(b)}</span>' for b in (badges or []))
    st.markdown(
        f'<div class="cf-hero"><div class="cf-eyebrow">{_e(eyebrow)}</div><h1>{_e(title)}</h1>'
        f'<p>{_e(subtitle)}</p><div class="cf-badges">{badge_html}</div></div>',
        unsafe_allow_html=True,
    )


def kpis(items: list[tuple]):
    """items: (label, value, note[, style]) with style in accent/alert/good."""
    out = []
    for item in items:
        label, value, note, style = (list(item) + ["accent"])[:4]
        out.append(f'<div class="cf-kpi {style}"><div class="label">{_e(label)}</div>'
                   f'<div class="value">{_e(value)}</div><div class="note">{_e(note)}</div></div>')
    st.markdown(f'<div class="cf-kpis">{"".join(out)}</div>', unsafe_allow_html=True)


def section(title: str, caption: str = ""):
    cap = f"<p>{_e(caption)}</p>" if caption else ""
    st.markdown(f'<div class="cf-section"><h2>{_e(title)}</h2>{cap}</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info"):
    st.markdown(f'<div class="cf-callout {kind}">{_rich(text)}</div>', unsafe_allow_html=True)


def cards(items: list[dict]):
    """items: dict(icon, title, text, meta=None, count=None)."""
    out = []
    for c in items:
        count = f'<span class="count">{_e(c["count"])}</span>' if c.get("count") is not None else ""
        meta = f'<div class="meta">{_e(c["meta"])}</div>' if c.get("meta") else ""
        out.append(f'<div class="cf-card">{count}<div class="icon">{c.get("icon", "")}</div>'
                   f'<h4>{_e(c["title"])}</h4><p>{_rich(c["text"])}</p>{meta}</div>')
    st.markdown(f'<div class="cf-cards">{"".join(out)}</div>', unsafe_allow_html=True)


def steps(items: list[tuple[str, str]]):
    out = [f'<div class="cf-step"><span class="num">{i}</span><h5>{_e(t)}</h5><p>{_rich(d)}</p></div>'
           for i, (t, d) in enumerate(items, 1)]
    st.markdown(f'<div class="cf-steps">{"".join(out)}</div>', unsafe_allow_html=True)


def process_flow(nodes: list[dict], arrows: list[str]):
    """nodes: dict(name, lines=[...], color); arrows: labels between consecutive nodes."""
    parts = []
    for i, n in enumerate(nodes):
        sub = "<br>".join(_e(line) for line in n.get("lines", []))
        parts.append(f'<div class="cf-node" style="--c:{n.get("color", PALETTE[0])}">'
                     f'<div class="name">{_e(n["name"])}</div><div class="sub">{sub}</div></div>')
        if i < len(arrows):
            parts.append(f'<div class="cf-arrow"><span class="line">⟶</span>{_e(arrows[i])}</div>')
    st.markdown(f'<div class="cf-flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def story(text: str):
    st.markdown(f'<div class="cf-story">{_e(text)}</div>', unsafe_allow_html=True)


def pill(text: str, kind: str = "neutral") -> str:
    return f'<span class="cf-pill {kind}">{_e(text)}</span>'


def footer():
    st.markdown(
        f'<div class="cf-footer">{APP_NAME} · Course project for ΜΗΥΠ 521 – Advanced Topics in '
        'Software Engineering, 2026–2027 · Synthetic data, 100 insurance claims.</div>',
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    titled = bool(fig.layout.title.text)
    # Legend above the plot when there is no title, below it otherwise, so the two never collide.
    legend_pos = (dict(yanchor="top", y=-0.22, xanchor="left", x=0) if titled
                  else dict(yanchor="bottom", y=1.02, xanchor="left", x=0))
    fig.update_layout(
        template="plotly_white", height=height, font=dict(family="Inter, sans-serif", color=INK_2, size=13),
        margin=dict(l=10, r=10, t=48 if titled else 36, b=60 if titled and legend else 20),
        colorway=PALETTE, showlegend=legend,
        legend=dict(orientation="h", title=None, **legend_pos),
        hoverlabel=dict(font_family="Inter, sans-serif"), title_font=dict(size=15, color=INK),
        bargap=0.28,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_traces(selector=dict(type="bar"), marker_line_width=0)
    return fig


def fmt_minutes(m: float) -> str:
    if pd.isna(m):
        return "–"
    h, mm = divmod(int(round(m)), 60)
    return f"{h}h {mm:02d}m" if h else f"{mm} min"


# ---------------------------------------------------------------- data
@st.cache_data
def raw_log():
    return load_log()


@st.cache_data
def repaired_log(method: str = "statistical"):
    from . import repair_ml, repair_statistical

    fn = repair_statistical.repair if method == "statistical" else repair_ml.repair
    out = fn(raw_log())
    return out.drop(columns=["ts"]).rename(columns={"ts_repaired": "ts"})


def log_picker(key: str = "log_choice", container=None):
    where = container or st
    choice = where.segmented_control(
        "Event log", ["Repaired", "Original (with errors)"], default="Repaired", key=key,
        help="Original = the file as delivered. Repaired = after the statistical timestamp repair.")
    return raw_log() if choice == "Original (with errors)" else repaired_log("statistical")


def model_picker(key: str = "model_choice", label: str = "AI model", container=None):
    where = container or st
    models = llm_client.configured_models()
    choice = where.selectbox(label, list(models), key=key,
                             format_func=lambda n: f"{n} · {models[n].model}")
    cfg = models[choice]
    if not cfg.api_key:
        where.caption("⚠️ No API key for this model, so the AI is off. "
                      "Built-in answers still work (README → API keys).")
    return cfg


def usage_caption(res: llm_client.LLMResult | None):
    if res is None:
        return
    st.caption(f"{res.model} · {res.latency_s:.1f}s · {res.input_tokens} input + "
               f"{res.output_tokens} output tokens · ≈${res.cost_usd:.4f}")
