from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from oceansentinel.dashboard import state as S
from oceansentinel.dashboard import ui
from oceansentinel.dashboard.data import overview_stats


def render() -> None:
    ui.header("Overview", "held-out analysis of the OceanSentinel recordings (not live monitoring)")
    rec, win, ev = S.safe(S.recordings), S.safe(S.windows), S.safe(S.events)
    if rec is None or win is None or ev is None:
        return
    s = overview_stats(rec, win, ev)
    ui.cards([("Recordings", f"{s['recordings']}", f"{s['hours']:.2f} h of audio", True),
              ("Recordings scored", f"{s['recordings_with_predictions']}", f"{s['windows_scored']:,} windows (5 s, 1 s hop)"),
              ("SRKW events", f"{s['srkw_events']}", "model predictions, Phase 6"),
              ("Unfamiliar windows", f"{s['unfamiliar_windows']:,}", f"{s['unfamiliar_segments']} segments, Phase 5 policy"),
              ("Anomalous windows", f"{s['anomalous_windows']:,}", f"{s['anomaly_events']} events, Phase 7 kNN")])
    n_train = int((~rec["has_predictions"]).sum())
    ui.note(f"Only val, test and the two exploratory sets have held-out predictions. The {n_train} training recordings were used to fit the "
            "models and are not scored here. Counts are model outputs, not verified observations.")
    st.write("")
    c1, c2 = st.columns([1.35, 1])
    with c1:
        st.subheader("Detected activity per recording")
        g = ev.groupby(["recording_id", "event_type"]).size().reset_index(name="n")
        g["recording"] = g["recording_id"].map(lambda r: S.short(r, 38))
        fig = px.bar(g, x="recording", y="n", color="event_type", color_discrete_map=ui.CAT,
                     labels={"n": "events", "recording": "", "event_type": ""}, height=360)
        fig.for_each_trace(lambda t: t.update(name=ui.LABEL.get(t.name, t.name)))
        fig.update_xaxes(showticklabels=False, title="recordings (hover for id)")
        fig.update_layout(legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("Window states (model output)")
        st_counts = pd.Series(s["states"]).rename_axis("state").reset_index(name="windows")
        fig = px.pie(st_counts, names="state", values="windows", hole=0.55, color="state", color_discrete_map=ui.CAT, height=360)
        fig.update_traces(textinfo="percent", sort=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("Predictions, not ground truth. Annotations are shown separately on the Recordings and Timeline pages.")
    st.subheader("SRKW events (model predictions)")
    e = ev[ev["event_type"] == "srkw_event"].copy()
    e["recording"] = e["recording_id"].map(lambda r: S.short(r, 52))
    st.dataframe(e[["event_id", "split", "recording", "start_s", "end_s", "confidence", "p_srkw_mean", "unknown_state", "anomaly_score",
                    "ground_truth_label"]].sort_values(["split", "recording", "start_s"]),
                 hide_index=True, width="stretch", height=280,
                 column_config={"start_s": st.column_config.NumberColumn("start (s)", format="%.1f"),
                                "end_s": st.column_config.NumberColumn("end (s)", format="%.1f"),
                                "confidence": st.column_config.NumberColumn("event score", format="%.3f", help="mean p x share of positive windows; not a calibrated probability"),
                                "p_srkw_mean": st.column_config.NumberColumn("mean p(SRKW)", format="%.3f"),
                                "anomaly_score": st.column_config.NumberColumn("anomaly", format="%.1f"),
                                "ground_truth_label": "verified annotation overlap"})
    st.subheader("System")
    fz7 = S.json_file("p7_frozen")
    fz6 = S.json_file("p6_frozen")
    bok, bmsg = S.bridge().available()
    c1, c2, c3 = st.columns(3)
    with c1:
        ui.card("Classifier", "Perch 2.0 + logistic head", "frozen embedding, temperature T = 1.60 (Phase 4B/5)")
    with c2:
        ui.card("Events / anomaly", "Phase 6 + Phase 7 frozen", f"segmentation sha {fz6['sha256'][:8]}, anomaly sha {fz7['sha256'][:8]}")
    with c3:
        ui.card("Perch inference (uploads, XAI)", "available" if bok else "unavailable", bmsg)
    ui.note("Labelled audio comes from one hydrophone site (Orcasound Lab); cross-site generalisation has not been demonstrated. "
            "Orcasound data: CC BY-NC-SA (non-commercial). MBARI: CC BY.")
