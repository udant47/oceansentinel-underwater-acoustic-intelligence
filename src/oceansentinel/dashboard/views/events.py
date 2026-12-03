from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from oceansentinel.dashboard import charts, state as S, ui
from oceansentinel.dashboard.audio import log_mel, wav_bytes
from oceansentinel.dashboard.data import EVENT_TYPES


@st.cache_data(show_spinner=False)
def _event_explanations() -> pd.DataFrame | None:
    p = S.paths().xai_expl / "event_explanations.csv"
    return pd.read_csv(p) if p.exists() else None


def render() -> None:
    ui.header("Event Explorer", "one detected interval in detail")
    ev = S.safe(S.events)
    if ev is None:
        return
    c1, c2 = st.columns([1, 2.4])
    kind = c1.selectbox("Event type", list(EVENT_TYPES), format_func=lambda k: EVENT_TYPES[k],
                        index=list(EVENT_TYPES).index(ev.set_index("event_id").loc[st.session_state["event_id"], "event_type"])
                        if st.session_state.get("event_id") in set(ev["event_id"]) else 0)
    sub = ev[ev["event_type"] == kind]
    ids = sub["event_id"].tolist()
    cur = st.session_state.get("event_id")
    # default to the first event whose audio is present (only a curated subset is published in the cloud demo)
    first = next((k for k, rid in enumerate(sub["recording_id"]) if S.has_audio(rid)), 0)
    eid = c2.selectbox("Event", ids, index=ids.index(cur) if cur in ids else first,
                       format_func=lambda i: f"{i}  |  {S.short(sub.set_index('event_id').loc[i, 'recording_id'], 48)}  "
                                             f"@ {sub.set_index('event_id').loc[i, 'start_s']:.0f} s")
    st.session_state["event_id"] = eid
    e = ev.set_index("event_id").loc[eid]
    rid = e["recording_id"]
    st.session_state["recording"] = rid
    r = S.rec_row(rid)
    conf = "-" if pd.isna(e["confidence"]) else f"{e['confidence']:.3f}"
    ui.cards([("Class", e["predicted_class"], EVENT_TYPES[kind]), ("Interval", f"{e['start_s']:.1f}-{e['end_s']:.1f} s", f"duration {e['duration_s']:.1f} s; raw {e['raw_start_s']:.0f}-{e['raw_end_s']:.0f} s"),
              ("Event score", conf, "model score, not a probability of correctness" if kind == "srkw_event" else "n/a for this event type"),
              ("Unknown state", str(e["unknown_state"]), "Phase 5 open-set"), ("Anomaly", ui.fmt_num(e["anomaly_score"], 1), "mean kNN distance over the event's windows"),
              ("Annotation", e["ground_truth_label"] or "-", e["annotation_available"])])
    st.caption(f"Recording `{rid}` ({r['split']}, {r['source_dataset']}). {e['detection_method']}.")
    pad = st.slider("Context around the event (s)", 0.0, 10.0, 3.0, 0.5)
    a, b = max(0.0, float(e["raw_start_s"]) - pad), min(float(r["duration_seconds"]), float(e["raw_end_s"]) + pad)
    if b - a > 120:
        b = a + 120
        st.caption("Long event: showing the first 120 s.")
    try:
        x, sr = S.segment(r["file_path"], a, b, r.get("channel_method", "first") or "first", rid)
    except (FileNotFoundError, ValueError) as ex:
        ui.missing(ex)
        return
    st.audio(wav_bytes(x, sr), format="audio/wav")
    Sx, t, c = log_mel(x, sr, fmax=min(sr / 2, 16000))
    ann = S.annotations()
    aa = ann[(ann["recording_id"] == rid) & ann["start_s"].notna() & (ann["end_s"] > a) & (ann["start_s"] < b)]
    spans = [(max(a, s0), min(b, s1), ui.CAT["annotation"] if k.startswith("event") else ui.CAT["uncertain"], (l or o)[:12])
             for s0, s1, l, o, k in zip(aa["start_s"], aa["end_s"], aa["mapped_label"].fillna(""), aa["original_label"].fillna(""), aa["kind"])]
    col = ui.CAT[kind]
    fig = charts.spectrogram(Sx, t, c, a, "display log-mel spectrogram; dashed = refined event boundaries, dotted = raw window span", spans,
                             [(float(e["start_s"]), col, "start"), (float(e["end_s"]), col, "end")])
    for xv in (float(e["raw_start_s"]), float(e["raw_end_s"])):
        fig.add_vline(x=xv, line=dict(color=col, width=1, dash="dot"))
    st.plotly_chart(fig, width="stretch")
    w = S.windows()
    w = w[(w["recording_id"] == rid) & (w["end_s"] > a) & (w["start_s"] < b)].sort_values("start_s")
    if len(w):
        f2 = go.Figure()
        f2.add_trace(go.Bar(x=w["centre_s"], y=[1] * len(w), marker_color=[ui.CAT[s] for s in w["state"]], width=0.9, name="state",
                            customdata=np.stack([w["state"], w["p_srkw"], w["unfamiliarity"], w["anomaly_score"]], 1),
                            hovertemplate="centre %{x:.1f}s<br>%{customdata[0]}<br>p=%{customdata[1]:.3f} unf=%{customdata[2]:.3f} anom=%{customdata[3]:.1f}<extra></extra>"))
        f2.update_layout(height=120, showlegend=False, margin=dict(l=48, r=16, t=10, b=30), yaxis=dict(visible=False))
        f2.update_xaxes(title="window centres (5 s windows, 1 s hop): colour = Phase 5 state", range=[a, b])
        st.plotly_chart(f2, width="stretch")
    ex = _event_explanations()
    if kind == "srkw_event" and ex is not None:
        m = ex[(ex["recording_id"] == rid) & (np.isclose(ex["start_s"], e["start_s"])) & (np.isclose(ex["end_s"], e["end_s"]))]
        if len(m):
            m = m.iloc[0]
            st.markdown("**Why these boundaries (Phase 8 event explanation)**")
            st.dataframe(pd.DataFrame({"diagnosis vs annotation": [m["diagnosis"]], "start stopped by": [m["start_stopped_by"]],
                                       "end stopped by": [m["end_stopped_by"]], "positive windows": [m["n_positive"]],
                                       "low-confidence edge windows": [m["n_low_confidence_edges"]]}), hide_index=True, width="stretch")
    xe = S.safe(S.xai_examples)
    if xe is not None:
        inside = xe[(xe["recording_id"] == rid) & (xe["start_s"] >= a) & (xe["start_s"] + 5 <= b)]
        if len(inside):
            st.info(f"{len(inside)} Phase 8 explanation window(s) fall inside this view: {', '.join(inside['example_id'])}. "
                    "Open the Explainable AI page to see their attribution maps.")
    st.session_state["xai_target"] = {"recording_id": rid, "start_s": float(max(0.0, min(float(e["raw_start_s"]), r["duration_seconds"] - 5)))}
