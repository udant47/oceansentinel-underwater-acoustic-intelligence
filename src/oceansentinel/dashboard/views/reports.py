from __future__ import annotations

import time

import streamlit as st

from oceansentinel.dashboard import reports as RP, state as S, ui
from oceansentinel.dashboard.audio import log_mel
from oceansentinel.dashboard.data import EVENT_TYPES, filter_events


def render() -> None:
    ui.header("Reports", "event-level CSV and a concise PDF summary")
    rec, ev = S.safe(S.recordings), S.safe(S.events)
    if rec is None or ev is None:
        return
    r_pred = rec[rec["has_predictions"]]
    c1, c2 = st.columns([2.2, 1.4])
    sel = c1.multiselect("Recordings (empty = all with predictions)", r_pred["recording_id"].tolist(), format_func=lambda r: S.short(r, 60))
    types = c2.multiselect("Event types", list(EVENT_TYPES), default=["srkw_event"], format_func=lambda k: EVENT_TYPES[k])
    c1, c2, c3 = st.columns(3)
    minc = c1.slider("Min SRKW event score", 0.0, 1.0, 0.0, 0.05)
    t0 = c2.number_input("From time (s, recording-relative)", 0.0, value=0.0, step=10.0)
    t1 = c3.number_input("To time (s; 0 = end)", 0.0, value=0.0, step=10.0)
    f = filter_events(ev, recordings=sel or None, types=types, min_confidence=minc or None, t0=t0 or None, t1=t1 or None)
    st.caption(f"{len(f)} events selected")
    st.dataframe(f[["event_id", "recording_id", "event_type", "start_s", "end_s", "confidence", "anomaly_score", "unknown_state", "ground_truth_label"]],
                 hide_index=True, width="stretch", height=240)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv = RP.events_csv(f, rec)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("Download CSV", csv, file_name=f"oceansentinel_events_{stamp}.csv", mime="text/csv", type="primary",
                           disabled=len(f) == 0)
    with c2:
        if st.button("Build PDF report", disabled=len(f) == 0):
            with st.spinner("Rendering PDF..."):
                fz = S.json_file("p7_frozen")
                cfg = {"recordings": ", ".join(S.short(x, 40) for x in sel) if sel else "all with held-out predictions",
                       "event types": ", ".join(types), "min SRKW event score": minc, "time range (s)": f"{t0:g} - {t1 or 'end'}",
                       "classifier": "Perch 2.0 + Phase 4B logistic head, T = 1.60", "anomaly detector": "Phase 7 kNN k=20 (frozen)",
                       "anomaly_threshold": round(fz["threshold"], 2)}
                specs = []
                top = f[f["event_type"] == "srkw_event"].sort_values("confidence", ascending=False).head(3) if (f["event_type"] == "srkw_event").any() else f.head(3)
                for e in top.itertuples():
                    rr = S.rec_row(e.recording_id)
                    a, b = max(0.0, e.raw_start_s - 2), min(float(rr["duration_seconds"]), e.raw_end_s + 2, max(0.0, e.raw_start_s - 2) + 60)
                    try:
                        x, sr = S.segment(rr["file_path"], a, b, rr.get("channel_method", "first") or "first", e.recording_id)
                        Sx, t, c = log_mel(x, sr, fmax=min(sr / 2, 16000))
                        specs.append({"S": Sx, "t": t, "centres": c, "t0": a, "spans": [(e.start_s, e.end_s)],
                                      "title": f"{e.event_id} ({e.event_type}) in {S.short(e.recording_id, 50)}"})
                    except (FileNotFoundError, ValueError):
                        pass
                xai = []
                xe = S.xai_examples()
                hit = xe[xe["recording_id"].isin(f["recording_id"].unique()) & xe["has_local_mean_maps"]].head(2)
                for h in hit.itertuples():
                    A = S.xai_arrays(h.example_id)
                    xai.append({"spectrogram": A["spectrogram"], "occ": A["lm_occ_local_mean"], "title": f"{h.example_id} @ {h.start_s:.0f} s"})
                pdf = RP.events_pdf(f, rec, cfg, specs, xai)
                out = S.paths().exports / f"oceansentinel_report_{stamp}.pdf"
                out.write_bytes(pdf)
            st.session_state["pdf"] = (out.name, pdf)
        if st.session_state.get("pdf"):
            name, pdf = st.session_state["pdf"]
            st.download_button("Download PDF", pdf, file_name=name, mime="application/pdf")
            st.caption(f"Also saved to outputs/dashboard_exports/{name} ({len(pdf) / 1e3:.0f} kB)")
    ui.note("Exports contain model predictions and are labelled as such; annotations are reported only where verified event-level labels "
            "overlap an event.")
