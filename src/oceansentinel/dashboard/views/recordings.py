from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from oceansentinel.dashboard import charts, state as S, ui
from oceansentinel.dashboard.audio import log_mel, validate_upload, wav_bytes


def _browser(rec: pd.DataFrame) -> str | None:
    c1, c2, c3, c4 = st.columns([2, 1.2, 1.2, 1.2])
    q = c1.text_input("Search recording id", "")
    src = c2.multiselect("Source", sorted(rec["source_dataset"].unique()))
    sp = c3.multiselect("Split / role", sorted(rec["split"].unique()))
    only = c4.selectbox("Predictions", ["all", "with held-out predictions", "training only"])
    df = rec
    if q:
        df = df[df["recording_id"].str.contains(q, case=False, regex=False)]
    if src:
        df = df[df["source_dataset"].isin(src)]
    if sp:
        df = df[df["split"].isin(sp)]
    if only != "all":
        df = df[df["has_predictions"] == (only == "with held-out predictions")]
    root = S.paths().root
    df = df.assign(audio=[(root / f).exists() for f in df["file_path"]])
    n_audio = int(df["audio"].sum())
    st.caption(f"{len(df)} of {len(rec)} recordings" + ("" if n_audio == len(df) else
               f"; audio present for {n_audio} (column 'audio'; the public demo ships a curated subset)"))
    ev = st.dataframe(df[["recording_id", "source_dataset", "split", "audio", "duration_min", "sample_rate", "channels", "site_id",
                          "recording_date", "n_verified_events", "n_recording_labels", "processing_status", "qc_status"]],
                      hide_index=True, width="stretch", height=300, on_select="rerun", selection_mode="single-row",
                      column_config={"duration_min": st.column_config.NumberColumn("duration (min)", format="%.2f"),
                                     "n_verified_events": "verified event annotations", "n_recording_labels": "recording-level labels"})
    if ev.selection.rows:
        return df.iloc[ev.selection.rows[0]]["recording_id"]
    return st.session_state.get("recording")


def _detail(rid: str) -> None:
    r = S.rec_row(rid)
    st.session_state["recording"] = rid
    st.subheader(rid)
    ui.cards([("Source", r["source_dataset"].replace("_", " "), r["license"]), ("Duration", ui.fmt_s(r["duration_seconds"]), f"{r['sample_rate']} Hz, {r['channels']} ch"),
              ("Role", r["split"], r["role"]), ("QC", str(r.get("qc_status", "-")), "no issues flagged" if pd.isna(r.get("qc_reasons")) or not str(r.get("qc_reasons")).strip() else str(r.get("qc_reasons"))),
              ("Level", f"{r.get('qc_rms_dbfs', float('nan')):.1f} dBFS", f"peak {r.get('qc_peak_dbfs', float('nan')):.1f} dBFS, channel rule {r.get('channel_method', '-')}")])
    dur = float(r["duration_seconds"])
    c1, c2 = st.columns([3, 1])
    span = c2.selectbox("Excerpt length", [10, 30, 60], index=1)
    start = c1.slider("Excerpt start (s, recording time)", 0.0, max(0.0, dur - 1), 0.0, step=1.0)
    end = min(dur, start + span)
    try:
        x, sr = S.segment(r["file_path"], start, end, r.get("channel_method", "first") or "first", rid)
    except (FileNotFoundError, ValueError) as ex:
        ui.missing(ex)
        return
    ann = S.annotations()
    a = ann[(ann["recording_id"] == rid) & ann["start_s"].notna() & (ann["end_s"] > start) & (ann["start_s"] < end)]
    st.audio(wav_bytes(x, sr), format="audio/wav")
    st.plotly_chart(charts.waveform(x, sr, start), width="stretch")
    Sx, t, c = log_mel(x, sr, fmax=min(sr / 2, 16000))
    spans = [(max(start, s0), min(end, s1), ui.CAT["annotation"] if k.startswith("event") else ui.CAT["uncertain"], (lab or o)[:14])
             for s0, s1, lab, o, k in zip(a["start_s"], a["end_s"], a["mapped_label"].fillna(""), a["original_label"].fillna(""), a["kind"])]
    st.plotly_chart(charts.spectrogram(Sx, t, c, start, "display log-mel spectrogram (128 mel, 60 Hz-Nyquist)", spans), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Annotations (all, this recording)**")
        aa = ann[ann["recording_id"] == rid][["original_label", "mapped_label", "start_s", "end_s", "confidence", "kind"]]
        st.dataframe(aa, hide_index=True, width="stretch", height=220) if len(aa) else st.caption("No annotations for this recording.")
    with c2:
        st.markdown("**Existing model outputs**")
        if not r["has_predictions"]:
            ui.note("Training recording: the deployed models were fitted on it, so no held-out predictions are shown.")
        else:
            w = S.windows()
            w = w[w["recording_id"] == rid]
            ev = S.events()
            ev = ev[ev["recording_id"] == rid]
            st.dataframe(pd.DataFrame({"windows": [len(w)], "known_positive": [(w["state"] == "known_positive").sum()],
                                       "unfamiliar": [(w["state"] == "potentially_unfamiliar").sum()], "anomalous": [int(w["anomaly_flag"].sum())],
                                       "SRKW events": [(ev["event_type"] == "srkw_event").sum()], "anomaly events": [(ev["event_type"] == "anomaly_event").sum()]}),
                         hide_index=True, width="stretch")
            st.caption("Open the Acoustic Timeline page for the full timeline of this recording.")


def _upload() -> None:
    P = S.paths()
    from oceansentinel.dashboard import services as SV
    ok, msg = S.bridge().available()
    st.markdown("Analyse a new recording with the **same frozen pipeline** (Perch embedding in the TensorFlow environment, then the "
                "Phase 4B head, Phase 5 policy, Phase 6 segmentation and Phase 7 anomaly detector). Files are stored under "
                f"`{P.uploads.relative_to(P.root).as_posix()}`, never in `data/`.")
    if not ok:
        ui.local_only(msg)
        return
    f = st.file_uploader("Audio file (WAV, FLAC, OGG, AIFF; 5 s to 3 h; at least 16 kHz)", type=["wav", "flac", "ogg", "aiff", "aif"])
    ch_rule = st.selectbox("Channel rule for multi-channel files", ["mean", "first", "energy_select"], help="Phase 2 used mean for stereo humpback files")
    if f is not None:
        data = f.getvalue()
        try:
            info = validate_upload(f.name, data)
        except ValueError as ex:
            st.error(f"Cannot analyse this file: {ex}")
            return
        st.success(f"Valid: {info['format']} {info['subtype']}, {info['sample_rate']} Hz, {info['channels']} ch, {info['duration_s']:.1f} s, {info['size_mb']:.1f} MB")
        if info["sample_rate"] != 32000:
            st.caption(f"Will be resampled {info['sample_rate']} Hz -> 32 kHz (Perch input), exactly as in Phase 3.")
        if st.button("Run analysis", type="primary"):
            path = SV.store_upload(P, f.name, data)
            out = path.parent / "embeddings.npz"
            with st.status("Running Perch in the TensorFlow environment...", expanded=True) as stt:
                try:
                    res = S.bridge().run("embed", path, out, channel_method=ch_rule)
                    st.write(f"{res['windows']} windows embedded in {res['seconds']} s")
                    with np.load(out) as z:
                        E, st0 = z["embeddings"], z["start_s"]
                    pipe = S.pipeline()
                    w = pipe.windows(E, st0, f"upload:{path.parent.name}")
                    ev = pipe.events(w)
                    w.to_csv(path.parent / "windows.csv", index=False)
                    ev.to_csv(path.parent / "events.csv", index=False)
                    stt.update(label="Analysis complete", state="complete")
                except Exception as ex:  # noqa: BLE001
                    stt.update(label="Analysis failed", state="error")
                    st.error(f"{type(ex).__name__}: {ex}")
                    return
            st.session_state["upload"] = path.parent.name
    ups = SV.list_uploads(P)
    if ups:
        st.markdown("**Analysed uploads**")
        names = [u.name for u in ups if (u / "windows.csv").exists()]
        if names:
            pick = st.selectbox("Upload", names, index=names.index(st.session_state["upload"]) if st.session_state.get("upload") in names else 0)
            d = P.uploads / pick
            meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
            w, ev = pd.read_csv(d / "windows.csv"), pd.read_csv(d / "events.csv")
            st.caption(f"{meta.get('original_name', pick)}: {len(w)} windows; predictions only (no annotations)")
            fz = S.json_file("p7_frozen")
            pol = S.json_file("p5")["final_test"]["frozen"]["policy"]
            st.plotly_chart(charts.timeline(w, ev, None, pol["unfamiliar_threshold"], fz["threshold"]), width="stretch")
            st.dataframe(ev, hide_index=True, width="stretch", height=220)
        if st.button("Delete all dashboard uploads", help="Removes outputs/dashboard_uploads only; project data is never touched"):
            n = SV.clear_uploads(P)
            st.session_state.pop("upload", None)
            st.success(f"Removed {n} upload folder(s).")


def render() -> None:
    ui.header("Recordings", "manifest, quality control, audio and annotations")
    rec = S.safe(S.recordings)
    if rec is None:
        return
    tab1, tab2 = st.tabs(["Browse recordings", "Analyse an uploaded file"])
    with tab1:
        rid = _browser(rec)
        if rid:
            _detail(rid)
        else:
            st.caption("Select a row to open a recording.")
    with tab2:
        _upload()
