from __future__ import annotations

import plotly.express as px
import streamlit as st

from oceansentinel.dashboard import state as S, ui


def render() -> None:
    ui.header("Analytics", "distributions of model outputs, quality control and measured performance")
    rec, w, ev, met = S.safe(S.recordings), S.safe(S.windows), S.safe(S.events), S.safe(S.metrics)
    if rec is None or w is None or ev is None:
        return
    t1, t2, t3 = st.tabs(["Model outputs", "Recording quality", "Measured performance"])
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            g = w.groupby(["source_dataset", "state"]).size().reset_index(name="windows")
            fig = px.bar(g, x="source_dataset", y="windows", color="state", color_discrete_map=ui.CAT, barmode="stack", height=340,
                         title="Window states by source (predictions)")
            st.plotly_chart(fig, width="stretch")
        with c2:
            fig = px.histogram(w, x="p_srkw", color="source_dataset", nbins=40, barmode="overlay", opacity=0.6, height=340,
                               title="p(SRKW) distribution (temperature-scaled score)")
            st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            g = ev.groupby(["split", "event_type"]).size().reset_index(name="events")
            fig = px.bar(g, x="split", y="events", color="event_type", color_discrete_map=ui.CAT, barmode="group", height=330, title="Events per split")
            st.plotly_chart(fig, width="stretch")
        with c2:
            d = ev.merge(rec[["recording_id", "recording_date"]], on="recording_id")
            g = d.groupby(["recording_date", "event_type"]).size().reset_index(name="events")
            fig = px.bar(g, x="recording_date", y="events", color="event_type", color_discrete_map=ui.CAT, height=330,
                         title="Events by recording date (dates of the source recordings)")
            fig.update_xaxes(type="category")
            st.plotly_chart(fig, width="stretch")
        ui.note("Dates come from the recording manifest. They describe when the archived recordings were made, not a monitoring period.")
    with t2:
        q = rec.dropna(subset=["qc_rms_dbfs"])
        c1, c2 = st.columns(2)
        with c1:
            fig = px.strip(q, x="source_dataset", y="qc_rms_dbfs", color="split", height=340, title="Recording RMS level (dBFS)",
                           hover_data=["recording_id"])
            st.plotly_chart(fig, width="stretch")
        with c2:
            fig = px.histogram(q, x="qc_status", color="source_dataset", height=340, title="QC status (Phase 2)")
            st.plotly_chart(fig, width="stretch")
        st.dataframe(q[["recording_id", "source_dataset", "qc_status", "qc_reasons", "qc_rms_dbfs", "qc_peak_dbfs", "qc_clip_ratio",
                        "qc_silence_ratio", "qc_dropout_frames"]], hide_index=True, width="stretch", height=260)
    with t3:
        if met is None or met.empty:
            ui.unavailable("no metric files found")
            return
        ui.note("Values are copied from the saved phase results. Validation and test are reported separately; test numbers were computed "
                "once per phase with frozen settings.")
        for (phase, task), g in met.groupby(["phase", "task"], sort=False):
            st.markdown(f"**{task}** (Phase {phase})")
            piv = g.pivot_table(index="metric", columns="split", values="value", aggfunc="first")
            piv = piv[[c for c in ("validation", "test", "val+test examples") if c in piv.columns]]
            st.dataframe(piv, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.3f") for c in piv.columns})
            notes = [n for n in g["note"] if n]
            if notes:
                st.caption("; ".join(sorted(set(notes))))
