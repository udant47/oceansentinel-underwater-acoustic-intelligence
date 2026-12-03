from __future__ import annotations

import streamlit as st

from oceansentinel.dashboard import charts, state as S, ui
from oceansentinel.dashboard.data import EVENT_TYPES, filter_events


def pick_recording(key: str) -> str | None:
    rec = S.recordings()
    rec = rec[rec["has_predictions"]].sort_values(["split", "source_dataset", "recording_id"])
    opts = rec["recording_id"].tolist()
    cur = st.session_state.get("recording")
    if cur not in opts:      # default: the validation recording with the most SRKW events
        ev = S.events()
        v = ev[(ev["event_type"] == "srkw_event") & (ev["split"] == "val")]["recording_id"].value_counts()
        cur = v.index[0] if len(v) else opts[0]
    idx = opts.index(cur)
    return st.selectbox("Recording (held-out predictions only)", opts, index=idx, key=key,
                        format_func=lambda r: f"[{rec.set_index('recording_id').loc[r, 'split']}] {S.short(r, 70)}")


def render() -> None:
    ui.header("Acoustic Timeline", "recording-relative time in seconds, not wall-clock time")
    if S.safe(S.windows) is None or S.safe(S.events) is None:
        return
    rid = pick_recording("tl_rec")
    st.session_state["recording"] = rid
    r = S.rec_row(rid)
    w = S.windows()
    w = w[w["recording_id"] == rid]
    ev = S.events()
    ev = ev[ev["recording_id"] == rid]
    ann = S.annotations()
    ann = ann[(ann["recording_id"] == rid) & ann["start_s"].notna()]
    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1.4])
    types = c1.multiselect("Show", list(EVENT_TYPES), default=list(EVENT_TYPES), format_func=lambda k: EVENT_TYPES[k])
    minc = c2.slider("Min SRKW event score", 0.0, 1.0, 0.0, 0.05, help="event score = mean p x share of positive windows; not a calibrated probability")
    mina = c3.number_input("Min anomaly score", 0.0, 200.0, 0.0, 1.0)
    show_ann = c4.toggle("Show verified annotations", value=True)
    dur = float(r["duration_seconds"])
    t0, t1 = st.slider("Time range (s)", 0.0, dur, (0.0, dur), step=1.0)
    evf = filter_events(ev, types=types, min_confidence=minc or None, min_anomaly=mina or None, t0=t0, t1=t1)
    wf = w[(w["end_s"] > t0) & (w["start_s"] < t1)]
    fz = S.json_file("p7_frozen")
    pol = S.json_file("p5")["final_test"]["frozen"]["policy"]
    fig = charts.timeline(wf, evf, ann if show_ann else None, pol["unfamiliar_threshold"], fz["threshold"])
    fig.update_xaxes(range=[t0, t1])
    st.plotly_chart(fig, width="stretch", key="tl_fig")
    ui.cards([("SRKW events", str((evf["event_type"] == "srkw_event").sum()), "in view, after filters"),
              ("Unfamiliar segments", str((evf["event_type"] == "unfamiliar_segment").sum()), f"threshold {pol['unfamiliar_threshold']:.3f}"),
              ("Anomaly events", str((evf["event_type"] == "anomaly_event").sum()), f"threshold {fz['threshold']:.2f}"),
              ("Verified annotations", str(len(ann[(ann['end_s'] > t0) & (ann['start_s'] < t1)])), "human labels in view")])
    st.markdown("**Events in view**: select one to open it in the Event Explorer")
    tab = evf[["event_id", "event_type", "predicted_class", "start_s", "end_s", "duration_s", "confidence", "anomaly_score", "unknown_state", "ground_truth_label"]]
    sel = st.dataframe(tab, hide_index=True, width="stretch", height=260, on_select="rerun", selection_mode="single-row",
                       column_config={"confidence": st.column_config.NumberColumn("event score", format="%.3f"),
                                      "anomaly_score": st.column_config.NumberColumn("anomaly", format="%.1f"),
                                      "start_s": st.column_config.NumberColumn("start (s)", format="%.1f"),
                                      "end_s": st.column_config.NumberColumn("end (s)", format="%.1f"),
                                      "duration_s": st.column_config.NumberColumn("duration (s)", format="%.1f")})
    if sel.selection.rows:
        st.session_state["event_id"] = tab.iloc[sel.selection.rows[0]]["event_id"]
        st.page_link(st.session_state["_pages"]["events"], label=f"Open {st.session_state['event_id']} in the Event Explorer", icon=":material/arrow_forward:")
    if r["split"] in ("unknown_eval", "unlabeled"):
        ui.note("Exploratory recording without event annotations: anomalies and unfamiliar segments are not species identifications.", warn=True)
