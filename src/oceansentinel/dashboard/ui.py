"""Design system: colours, CSS, Plotly template, small reusable components."""

from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

NAVY_0, NAVY_1, NAVY_2 = "#06101f", "#0b1a2e", "#11253d"
LINE = "#1d3a5a"
TEXT, MUTED = "#dce8f5", "#8aa4bf"
CYAN, TEAL = "#22d3ee", "#2dd4bf"

# one colour per *semantic* category, used everywhere (charts, badges, timeline)
CAT = {
    "srkw_event": "#22d3ee",          # model-predicted SRKW activity
    "unfamiliar_segment": "#a78bfa",  # open-set rejection
    "anomaly_event": "#f59e0b",       # anomaly vs background
    "annotation": "#34d399",          # human-verified annotation
    "uncertain": "#64748b",
    "known_positive": "#22d3ee", "known_negative": "#334e6e", "low_confidence": "#f59e0b", "potentially_unfamiliar": "#a78bfa",
}
LABEL = {"srkw_event": "SRKW event (model)", "unfamiliar_segment": "Potentially unfamiliar", "anomaly_event": "Anomalous activity",
         "annotation": "Verified annotation", "known_positive": "known positive", "known_negative": "known negative",
         "low_confidence": "low confidence", "potentially_unfamiliar": "potentially unfamiliar"}

CSS = f"""
<style>
  .stApp {{ background: radial-gradient(1200px 600px at 10% -10%, #0f2a46 0%, {NAVY_0} 55%) fixed; }}
  section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY_1} 0%, {NAVY_0} 100%); border-right: 1px solid {LINE}; }}
  h1 {{ font-size: 1.55rem !important; font-weight: 650 !important; letter-spacing: .2px; }}
  h2 {{ font-size: 1.2rem !important; font-weight: 600 !important; }}
  h3 {{ font-size: 1.02rem !important; font-weight: 600 !important; color: {TEXT}; }}
  .block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px; }}
  .os-card {{ background: linear-gradient(160deg, {NAVY_2} 0%, {NAVY_1} 100%); border: 1px solid {LINE}; border-radius: 12px;
             padding: 14px 16px 12px 16px; height: 100%; }}
  .os-card .k {{ color: {MUTED}; font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; }}
  .os-card .v {{ color: {TEXT}; font-size: 1.55rem; font-weight: 650; line-height: 1.25; margin-top: 2px; }}
  .os-card .s {{ color: {MUTED}; font-size: .76rem; margin-top: 2px; }}
  .os-card.accent {{ border-color: {CYAN}55; box-shadow: 0 0 0 1px {CYAN}22 inset; }}
  .os-badge {{ display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: .72rem; border: 1px solid; margin-right: 4px; }}
  .os-note {{ border-left: 3px solid {TEAL}; background: {NAVY_1}; padding: 8px 12px; border-radius: 6px; color: {MUTED}; font-size: .84rem; }}
  .os-warn {{ border-left: 3px solid #f59e0b; background: {NAVY_1}; padding: 8px 12px; border-radius: 6px; color: {MUTED}; font-size: .84rem; }}
  .os-head {{ display:flex; align-items:baseline; gap:12px; margin-bottom: .3rem; }}
  .os-head .sub {{ color: {MUTED}; font-size: .86rem; }}
  div[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 10px; }}
  .os-brand {{ font-weight: 700; letter-spacing: .14em; color: {CYAN}; font-size: .95rem; }}
  .os-brand-sub {{ color: {MUTED}; font-size: .72rem; letter-spacing: .06em; }}
</style>
"""


def setup_page() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    tpl = go.layout.Template(pio.templates["plotly_dark"])
    tpl.layout.update(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(11,26,46,0.55)", font=dict(color=TEXT, size=12),
                      colorway=[CYAN, "#a78bfa", "#f59e0b", "#34d399", "#f472b6", "#60a5fa", TEAL],
                      xaxis=dict(gridcolor=LINE, zerolinecolor=LINE), yaxis=dict(gridcolor=LINE, zerolinecolor=LINE),
                      margin=dict(l=48, r=16, t=40, b=40), legend=dict(bgcolor="rgba(0,0,0,0)"))
    pio.templates["oceansentinel"] = tpl
    pio.templates.default = "oceansentinel"


def header(title: str, sub: str = "") -> None:
    st.markdown(f"<div class='os-head'><h1 style='margin:0'>{html.escape(title)}</h1><span class='sub'>{html.escape(sub)}</span></div>",
                unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "", accent: bool = False) -> None:
    size = "1.55rem" if len(value) <= 12 else "1.02rem"
    st.markdown(f"<div class='os-card {'accent' if accent else ''}'><div class='k'>{html.escape(label)}</div>"
                f"<div class='v' style='font-size:{size}'>{html.escape(value)}</div><div class='s'>{html.escape(sub)}</div></div>", unsafe_allow_html=True)


def cards(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        with c:
            card(*it)


def note(text: str, warn: bool = False) -> None:
    st.markdown(f"<div class='{'os-warn' if warn else 'os-note'}'>{text}</div>", unsafe_allow_html=True)


def badge(text: str, color: str) -> str:
    return f"<span class='os-badge' style='color:{color};border-color:{color}66'>{html.escape(text)}</span>"


def fmt_s(s: float | None) -> str:
    if s is None or s != s:
        return "-"
    s = float(s)
    m, sec = divmod(s, 60)
    h, m = divmod(int(m), 60)
    return f"{h:d}:{m:02d}:{sec:05.2f}" if h else f"{int(m):d}:{sec:05.2f}"


def fmt_num(x, nd: int = 3) -> str:
    try:
        return "-" if x is None or x != x else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def unavailable(msg: str) -> None:
    st.error(f"Not available: {msg}")


def local_only(msg: str) -> None:
    """A feature that needs the full local installation (not an error in the precomputed-results deployment)."""
    st.info(f"Not available in this installation: {msg}", icon=":material/computer:")


def missing(ex: Exception) -> None:
    """Audio that is simply not shipped (public demo) is informational; anything else is an error."""
    from oceansentinel.dashboard.state import AudioNotPublished
    (local_only if isinstance(ex, AudioNotPublished) else unavailable)(str(ex))
