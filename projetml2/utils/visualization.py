"""Visual system: CSS, Plotly template, colours and reusable UI components."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ----------------------------------------------------------------- palette (validated, dark surface #141a24)
SURFACE = "#141a24"
PAGE = "#0b0f17"
INK = "#e6e9ef"
INK_2 = "#9aa4b2"
GRID = "#252d3a"
AXIS = "#3a4352"
BLUE, ORANGE, AQUA, YELLOW = "#338ced", "#e76624", "#00a888", "#d28e05"
GOOD, WARNING, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
ORIGINAL = "#7b8494"  # neutral grey = 'before'
CLEANED = BLUE  # emphasis = 'after'
VERSION_COLORS = {"original": ORIGINAL, "cleaned": CLEANED}
OUTCOME_COLORS = {"Approved": GOOD, "Rejected": CRITICAL, "Y": GOOD, "N": CRITICAL}
SEQUENTIAL = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
DIVERGING = [[0, "#dc3c3d"], [0.5, "#2a3140"], [1, "#338ced"]]


def model_color(key: str) -> str:
    from src.models import MODEL_SPECS

    return MODEL_SPECS[key].color


# ----------------------------------------------------------------- plotly template
def _register_template() -> None:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=13),
        title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
        colorway=[BLUE, ORANGE, AQUA, YELLOW],
        xaxis=dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=INK_2), title_font=dict(color=INK_2)),
        yaxis=dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=INK_2), title_font=dict(color=INK_2)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK_2), orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#1d2532", bordercolor=AXIS, font=dict(color=INK)),
        margin=dict(l=10, r=10, t=50, b=10),
        bargap=0.25,
        bargroupgap=0.08,
    )
    pio.templates["loanintel"] = t
    pio.templates.default = "loanintel"


_register_template()


def style_fig(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, template="loanintel")
    if title:
        fig.update_layout(title=title)
    fig.update_traces(selector=dict(type="bar"), marker_line_width=0)
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": False}, key=key)


# ----------------------------------------------------------------- CSS
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
.stApp {{ background: radial-gradient(1200px 600px at 85% -10%, rgba(51,140,237,0.10), transparent 60%), {PAGE}; }}
[data-testid="stSidebar"] {{ background: #0f141d; border-right: 1px solid {GRID}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1400px; }}
h1, h2, h3 {{ letter-spacing: -0.02em; }}
.li-hero {{ padding: 4px 0 18px 0; border-bottom: 1px solid {GRID}; margin-bottom: 22px; }}
.li-eyebrow {{ color: {BLUE}; font-weight: 600; font-size: 0.78rem; letter-spacing: .14em; text-transform: uppercase; }}
.li-title {{ font-size: 2.0rem; font-weight: 800; color: {INK}; margin: 4px 0 6px 0; line-height: 1.15; }}
.li-sub {{ color: {INK_2}; font-size: 1.0rem; max-width: 900px; }}
.li-card {{ min-width: 0; background: {SURFACE}; border: 1px solid {GRID}; border-radius: 14px; padding: 16px 18px; height: 100%; }}
.li-kpi-label {{ color: {INK_2}; font-size: clamp(.62rem, .75vw, .78rem); font-weight: 600; text-transform: uppercase; letter-spacing: .05em; }}
.li-kpi-value {{ color: {INK}; font-size: clamp(1.0rem, 1.7vw, 1.75rem); font-weight: 700; margin-top: 4px; line-height: 1.15; overflow-wrap: normal; word-break: keep-all; }}
.li-kpi-note {{ color: {INK_2}; font-size: .82rem; margin-top: 6px; }}
.li-accent {{ border-top: 3px solid var(--accent, {BLUE}); }}
.li-section {{ font-size: 1.15rem; font-weight: 700; color: {INK}; margin: 26px 0 4px 0; }}
.li-section-sub {{ color: {INK_2}; font-size: .92rem; margin-bottom: 12px; }}
.li-callout {{ border-left: 3px solid var(--accent, {BLUE}); background: rgba(51,140,237,0.06); padding: 12px 16px;
  border-radius: 0 10px 10px 0; color: {INK}; font-size: .93rem; margin: 8px 0 14px 0; }}
.li-callout b {{ color: {INK}; }}
.li-badge {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600;
  border: 1px solid {AXIS}; color: {INK_2}; margin-right: 6px; }}
.li-result {{ border-radius: 16px; padding: 22px 24px; border: 1px solid {GRID}; background: {SURFACE}; }}
.li-result-head {{ display: flex; align-items: center; gap: 14px; }}
.li-result-icon {{ width: 46px; height: 46px; border-radius: 12px; display: flex; align-items: center; justify-content: center;
  font-size: 1.5rem; font-weight: 800; color: #fff; }}
.li-result-title {{ font-size: 1.6rem; font-weight: 800; }}
.li-flow {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; }}
.li-flow-step {{ flex: 1 1 0; min-width: 120px; background: {SURFACE}; border: 1px solid {GRID}; border-radius: 12px; padding: 12px; position: relative; }}
.li-flow-num {{ color: {BLUE}; font-weight: 700; font-size: .75rem; }}
.li-flow-name {{ color: {INK}; font-weight: 600; font-size: .92rem; margin-top: 2px; }}
.li-flow-desc {{ color: {INK_2}; font-size: .78rem; margin-top: 4px; }}
.li-disclaimer {{ color: {INK_2}; font-size: .8rem; border: 1px dashed {AXIS}; border-radius: 10px; padding: 10px 14px; margin-top: 14px; }}
div[data-testid="stMetric"] {{ background: {SURFACE}; border: 1px solid {GRID}; border-radius: 14px; padding: 12px 16px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
.stTabs [data-baseweb="tab"] {{ background: {SURFACE}; border-radius: 10px 10px 0 0; padding: 8px 16px; }}
div[data-testid="stDataFrame"] {{ border: 1px solid {GRID}; border-radius: 12px; }}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{ border-radius: 10px; font-weight: 600; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------- components
def esc(s) -> str:
    return html.escape(str(s))


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="li-hero"><div class="li-eyebrow">{esc(eyebrow)}</div>'
        f'<div class="li-title">{esc(title)}</div><div class="li-sub">{esc(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    sub = f'<div class="li-section-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="li-section">{esc(title)}</div>{sub}', unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "", accent: str = BLUE) -> str:
    return (
        f'<div class="li-card li-accent" style="--accent:{accent}"><div class="li-kpi-label">{esc(label)}</div>'
        f'<div class="li-kpi-value">{esc(value)}</div><div class="li-kpi-note">{esc(note)}</div></div>'
    )


def kpi_row(items: list[tuple], cols: int | None = None) -> None:
    """items: (label, value, note[, accent])"""
    columns = st.columns(cols or len(items))
    for col, item in zip(columns, items):
        with col:
            st.markdown(kpi(*item), unsafe_allow_html=True)


def callout(text_html: str, accent: str = BLUE) -> None:
    """text_html must be trusted (built by the app, not user input)."""
    st.markdown(f'<div class="li-callout" style="--accent:{accent}">{text_html}</div>', unsafe_allow_html=True)


def workflow(steps: list[tuple[str, str]]) -> None:
    html_steps = "".join(
        f'<div class="li-flow-step"><div class="li-flow-num">STEP {i + 1:02d}</div>'
        f'<div class="li-flow-name">{esc(n)}</div><div class="li-flow-desc">{esc(d)}</div></div>'
        for i, (n, d) in enumerate(steps)
    )
    st.markdown(f'<div class="li-flow">{html_steps}</div>', unsafe_allow_html=True)


DISCLAIMER = (
    "LoanIntelligence is an educational decision-support system. Its outputs are statistical estimates learned from "
    "614 historical applications. They are not credit decisions and must be reviewed by a qualified human analyst "
    "before any action affecting an applicant."
)


def disclaimer() -> None:
    st.markdown(f'<div class="li-disclaimer">⚖️ {esc(DISCLAIMER)}</div>', unsafe_allow_html=True)


def result_card(outcome: str, score: float | None, score_label: str, model_name: str, extra_html: str = "") -> None:
    ok = outcome == "Approved"
    color = GOOD if ok else CRITICAL
    icon = "✓" if ok else "✕"
    score_html = ""
    if score is not None:
        score_html = (
            f'<div style="margin-top:14px;color:{INK_2};font-size:.85rem">{esc(score_label)}</div>'
            f'<div style="background:#222a37;border-radius:999px;height:10px;margin-top:6px;overflow:hidden">'
            f'<div style="width:{score * 100:.1f}%;height:100%;background:{color};border-radius:999px"></div></div>'
            f'<div style="display:flex;justify-content:space-between;color:{INK_2};font-size:.8rem;margin-top:4px">'
            f'<span>Approval {score * 100:.1f}%</span><span>Rejection {(1 - score) * 100:.1f}%</span></div>'
        )
    st.markdown(
        f'<div class="li-result" style="border-color:{color}55">'
        f'<div class="li-result-head"><div class="li-result-icon" style="background:{color}">{icon}</div>'
        f'<div><div style="color:{INK_2};font-size:.8rem;font-weight:600;letter-spacing:.08em">MODEL PREDICTION</div>'
        f'<div class="li-result-title" style="color:{color}">{esc(outcome)}</div></div></div>'
        f'{score_html}<div style="margin-top:12px;color:{INK_2};font-size:.85rem">Model: <b style="color:{INK}">{esc(model_name)}</b></div>'
        f"{extra_html}</div>",
        unsafe_allow_html=True,
    )
