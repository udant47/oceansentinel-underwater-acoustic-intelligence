"""OceanSentinel dashboard entry point.

    .venv\\Scripts\\python -m streamlit run src/oceansentinel/dashboard/app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="OceanSentinel", page_icon=":material/waves:", layout="wide", initial_sidebar_state="expanded")

from oceansentinel.dashboard import state as S  # noqa: E402
from oceansentinel.dashboard import ui  # noqa: E402
from oceansentinel.dashboard.views import (analytics, anomaly, events, overview, recordings, reports,  # noqa: E402
                                           timeline, xai)

ui.setup_page()

PAGES = {
    "overview": st.Page(overview.render, title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
    "recordings": st.Page(recordings.render, title="Recordings", icon=":material/library_music:", url_path="recordings"),
    "timeline": st.Page(timeline.render, title="Acoustic Timeline", icon=":material/timeline:", url_path="timeline"),
    "events": st.Page(events.render, title="Event Explorer", icon=":material/graphic_eq:", url_path="events"),
    "anomaly": st.Page(anomaly.render, title="Anomaly Detection", icon=":material/radar:", url_path="anomaly"),
    "xai": st.Page(xai.render, title="Explainable AI", icon=":material/psychology:", url_path="xai"),
    "analytics": st.Page(analytics.render, title="Analytics", icon=":material/insights:", url_path="analytics"),
    "reports": st.Page(reports.render, title="Reports", icon=":material/description:", url_path="reports"),
}
st.session_state["_pages"] = PAGES

with st.sidebar:
    st.markdown("<div class='os-brand'>OCEANSENTINEL</div><div class='os-brand-sub'>underwater acoustic intelligence</div>",
                unsafe_allow_html=True)
nav = st.navigation(list(PAGES.values()), position="sidebar")
with st.sidebar:
    st.divider()
    st.caption("Research prototype. Shows archived recordings and frozen model outputs (Phases 4B-8). Predictions are not verified "
               "observations. Orcasound data: CC BY-NC-SA.")
    if not S.bridge().available()[0]:
        st.info("Precomputed-results mode: uploads and on-demand explanations need the full local installation "
                "(TensorFlow + Perch). Only a small curated set of recordings has playable audio here.", icon=":material/cloud:")
nav.run()
