from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from oceansentinel.dashboard import charts, state as S, ui
from oceansentinel.dashboard.audio import log_mel, wav_bytes


@st.cache_resource(show_spinner="Loading the Phase 7 reference set (2,186 training windows)...")
def _detector():
    """The frozen Phase 7 detector rebuilt from its config (verified in Phase 8 to reproduce the saved scores)."""
    from oceansentinel.anomaly.baseline import condition_of, reference_mask
    from oceansentinel.anomaly.detectors import KNNAnomaly
    from oceansentinel.train.data import load_dev
    P = S.paths()
    fz = S.json_file("p7_frozen")
    d = load_dev(P.train_store, ("train",))
    m = reference_mask(d["meta"], fz["baseline"])
    det = KNNAnomaly(**{k: v for k, v in fz["detector"].items() if k != "family"}).fit(d["layers"]["embedding"][m])
    meta = pd.DataFrame({k: np.asarray(v)[m] for k, v in d["meta"].items() if k in ("window_id", "recording_id", "source_dataset", "label_status")})
    meta["condition"] = condition_of({"source_sample_rate": np.asarray(d["meta"]["source_sample_rate"])[m]})
    return det, meta


def _query_embedding(split: str, window_id: str) -> np.ndarray:
    import h5py
    p = S.paths().infer_store / f"{split}.h5"
    with h5py.File(p, "r") as f:
        ids = np.array([x.decode() for x in f["meta/window_id"][:]])
        i = int(np.where(ids == window_id)[0][0])
        return f["embeddings"][i:i + 1].astype(np.float32)          # one row only


@st.cache_data(show_spinner=False)
def _train_times() -> dict:
    import csv
    import gzip
    out = {}
    with gzip.open(S.paths().root / "data/processed/windows/train_5s.csv.gz", "rt", encoding="utf-8") as fh:
        for rr in csv.DictReader(fh):
            if rr["split"] == "train":
                out[rr["window_id"]] = float(rr["start_s"])
    return out


def render() -> None:
    ui.header("Anomaly Detection", "Phase 7: distance from the training background, not species identity")
    w, ev = S.safe(S.windows), S.safe(S.events)
    if w is None or ev is None:
        return
    fz = S.json_file("p7_frozen")
    ui.cards([("Method", "kNN, k = 20", "Euclidean on standardised Perch embeddings"), ("Baseline", "extended background", "2,186 training windows: Pod.Cast SRKW-free + humpback gaps"),
              ("Threshold", f"{fz['threshold']:.2f}", "97.5th pct of validation background scores"),
              ("Flagged windows", f"{int(w['anomaly_flag'].sum()):,}", f"of {len(w):,} scored"), ("Config", fz["sha256"][:12], "frozen before the test run")])
    ui.note("An anomaly means the window is far from every background reference window. It can come from an unfamiliar biological "
            "sound, vessel noise, recording artefacts, background conditions, a different hydrophone/recording chain, or model "
            "limitations. It is never evidence of a new species. On test, 12 % of background windows exceeded the validation threshold "
            "(Phase 7): the threshold does not transfer across recording days.", warn=True)
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.subheader("Score distribution by source")
        fig = px.violin(w.assign(source=w["source_dataset"].str.replace("orcasound_", "")), x="source", y="anomaly_score", color="source",
                        box=True, points=False, height=340)
        fig.add_hline(y=fz["threshold"], line=dict(color=ui.CAT["anomaly_event"], dash="dash"), annotation_text="threshold")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("Flag rate per recording")
        g = w.groupby(["recording_id", "source_dataset"])["anomaly_flag"].mean().reset_index(name="rate").sort_values("rate", ascending=False)
        g["recording"] = g["recording_id"].map(lambda r: S.short(r, 36))
        fig = px.bar(g, x="recording", y="rate", color="source_dataset", height=340, labels={"rate": "share of windows flagged"})
        fig.update_xaxes(showticklabels=False)
        fig.update_layout(legend=dict(orientation="h", y=-0.15, title=""))
        st.plotly_chart(fig, width="stretch")
    st.subheader("Anomaly ranking")
    level = st.radio("Rank", ["anomaly events", "windows"], horizontal=True)
    if level == "anomaly events":
        tab = ev[ev["event_type"] == "anomaly_event"].sort_values("anomaly_score_max", ascending=False)
        tab = tab[["event_id", "split", "recording_id", "start_s", "end_s", "anomaly_score", "anomaly_score_max", "unknown_state"]]
    else:
        tab = w[w["anomaly_flag"]].sort_values("anomaly_score", ascending=False).head(500)
        tab = tab[["window_id", "split", "recording_id", "start_s", "end_s", "anomaly_score", "state", "p_srkw"]]
    sel = st.dataframe(tab, hide_index=True, width="stretch", height=260, on_select="rerun", selection_mode="single-row",
                       column_config={"anomaly_score": st.column_config.NumberColumn("score", format="%.1f"),
                                      "anomaly_score_max": st.column_config.NumberColumn("max", format="%.1f")})
    if not sel.selection.rows:
        st.caption("Select a row to inspect it (audio, spectrogram and nearest reference windows).")
        return
    row = tab.iloc[sel.selection.rows[0]]
    rid, split = row["recording_id"], row["split"]
    if level == "anomaly events":
        ww = w[(w["recording_id"] == rid) & (w["start_s"] >= row["start_s"] - 2.5) & (w["end_s"] <= row["end_s"] + 2.5)]
        q = ww.sort_values("anomaly_score").iloc[-1]
    else:
        q = w[w["window_id"] == row["window_id"]].iloc[0]
    r = S.rec_row(rid)
    st.markdown(f"**Most anomalous window** `{q['window_id']}`: score {q['anomaly_score']:.2f} (threshold {fz['threshold']:.2f}); "
                f"classifier state {q['state']}, p(SRKW) {q['p_srkw']:.3f}")
    c1, c2 = st.columns([1, 1])
    with c1:
        try:
            x, sr = S.segment(r["file_path"], float(q["start_s"]), float(q["end_s"]), r.get("channel_method", "first") or "first", rid)
            st.audio(wav_bytes(x, sr), format="audio/wav")
            Sx, t, c = log_mel(x, sr, fmax=min(sr / 2, 16000))
            st.plotly_chart(charts.spectrogram(Sx, t, c, float(q["start_s"]), f"query: {S.short(rid, 40)}", height=280), width="stretch")
        except (FileNotFoundError, ValueError) as ex:
            ui.missing(ex)
    with st.spinner("Finding nearest reference windows..."):
        det, meta = _detector()
        from oceansentinel.xai.explain import knn_neighbours
        idx, dist = knn_neighbours(det, _query_embedding(split, q["window_id"]), 20)
    nb = meta.iloc[idx[0]].copy()
    nb.insert(0, "rank", np.arange(1, 21))
    nb.insert(1, "distance", dist[0])
    recs = S.recordings().set_index("recording_id")
    nb["day"] = nb["recording_id"].map(recs["recording_date"])
    nb["site"] = nb["recording_id"].map(recs["site_id"])
    st.caption(f"20th-neighbour distance = {dist[0, -1]:.2f} (equals the stored score {q['anomaly_score']:.2f} up to fp16 rounding). "
               f"Neighbours come from {nb['recording_id'].nunique()} recordings; the most common one supplies "
               f"{nb['recording_id'].value_counts().iloc[0]} of 20.")
    with c2:
        st.dataframe(nb[["rank", "distance", "recording_id", "source_dataset", "label_status", "condition", "day", "site"]],
                     hide_index=True, width="stretch", height=330,
                     column_config={"distance": st.column_config.NumberColumn(format="%.2f")})
    qcond = f"sr{int(r['sample_rate'])}"
    if qcond not in set(meta["condition"]):
        ui.note(f"This recording's chain ({qcond}) is absent from the baseline ({', '.join(sorted(set(meta['condition'])))}): "
                "a recording-condition difference alone can produce a high score.", warn=True)
    with st.expander("Listen to the nearest reference window"):
        n0 = nb.iloc[0]
        s0 = _train_times()[n0["window_id"]]
        rr = S.rec_row(n0["recording_id"])
        try:
            xn, srn = S.segment(rr["file_path"], s0, s0 + 5.0, rr.get("channel_method", "first") or "first", n0["recording_id"])
        except (FileNotFoundError, ValueError) as ex:
            ui.missing(ex)
            return
        st.audio(wav_bytes(xn, srn), format="audio/wav")
        Sn, tn, cn = log_mel(xn, srn, fmax=min(srn / 2, 16000))
        st.plotly_chart(charts.spectrogram(Sn, tn, cn, s0, f"neighbour 1: {S.short(n0['recording_id'], 40)} ({n0['label_status']})", height=260),
                        width="stretch")
