from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from oceansentinel.dashboard import charts, state as S, ui

HZ = [100, 250, 500, 1000, 2000, 4000, 8000, 16000]


def _mel_idx(hz):
    m = lambda f: 2595 * np.log10(1 + np.asarray(f, float) / 700)  # noqa: E731
    return (m(hz) - m(60.0)) / (m(16000.0) - m(60.0)) * 127


def perch_spec_with_cells(spec: np.ndarray, M: np.ndarray | None, top: np.ndarray | None, title: str, n_bins: int = 128) -> go.Figure:
    """Perch's own 500 x 128 mel spectrogram output; optional top cells (time x band) outlined."""
    fig = go.Figure(go.Heatmap(z=spec.astype(np.float32).T, x=np.linspace(0, 5, spec.shape[0]), y=np.arange(spec.shape[1]), colorscale="Magma",
                               showscale=False, hovertemplate="t=%{x:.2f}s bin %{y}<extra></extra>"))
    if M is not None and top is not None:
        nt, nb = M.shape
        for k in top:
            i, j = divmod(int(k), nb)
            fig.add_shape(type="rect", x0=i * 5 / nt, x1=(i + 1) * 5 / nt, y0=j * n_bins / nb, y1=(j + 1) * n_bins / nb, line=dict(color="#22d3ee", width=2))
    fig.update_yaxes(tickvals=[_mel_idx(h) for h in HZ], ticktext=[f"{h/1000:g}k" if h >= 1000 else str(h) for h in HZ], title="Hz (Perch mel axis)")
    fig.update_xaxes(title="time in window (s)")
    fig.update_layout(title=title, height=300)
    return fig


def cam_map(cam: np.ndarray) -> go.Figure:
    v = float(np.abs(cam).max()) or 1.0
    edges = [60, 970, 2950, 7100, 16000]
    fig = go.Figure(go.Heatmap(z=cam.T, x=np.arange(16) * 5 / 16 + 5 / 32, y=np.arange(4), colorscale="RdBu_r", zmin=-v, zmax=v,
                               colorbar=dict(title="logit", thickness=10)))
    fig.update_yaxes(tickvals=np.arange(4), ticktext=[f"~{edges[j]}-{edges[j+1]} Hz" for j in range(4)], title="Perch spatial row")
    fig.update_xaxes(title="time in window (s)")
    fig.update_layout(title="Perch-CAM (exact logit decomposition; frequency rows are approximate)", height=300)
    return fig


def _saved_examples() -> None:
    xe = S.safe(S.xai_examples)
    if xe is None:
        return
    summ = S.json_file("p8")
    edges = summ["summary"]["freq_edges_hz"]
    c1, c2 = st.columns([1, 2])
    cats = sorted(xe["category"].unique())
    cat = c1.selectbox("Category (predefined in Phase 8)", cats, index=cats.index("hb_fp_call") if "hb_fp_call" in cats else 0)
    sub = xe[xe["category"] == cat]
    eid = c2.selectbox("Window", sub["example_id"], format_func=lambda i: f"{i} | {S.short(sub.set_index('example_id').loc[i, 'recording_id'], 40)} @ "
                                                                        f"{sub.set_index('example_id').loc[i, 'start_s']:.0f} s")
    e = sub.set_index("example_id").loc[eid]
    try:
        A = S.xai_arrays(eid)
    except Exception as ex:  # noqa: BLE001
        ui.unavailable(str(ex))
        return
    has_lm = "lm_occ_local_mean" in A
    M = A["lm_occ_local_mean"] if has_lm else None
    k = int(round(0.125 * M.size)) if M is not None else 0
    top = np.argsort(-M.ravel(), kind="stable")[:k] if M is not None else None
    ui.cards([("Recording", S.short(e["recording_id"], 30), f"{e['split']}, window {e['start_s']:.0f}-{e['start_s'] + 5:.0f} s"),
              ("p(SRKW)", f"{e['p_srkw']:.3f}", f"state {e['state']}"), ("Unfamiliarity", f"{e['unfamiliarity']:.3f}", "Phase 5 kNN-1 distance"),
              ("Anomaly", f"{e['anomaly_score']:.1f}", "Phase 7 kNN distance"),
              ("Deletion (top 16 of 128 cells)", f"{A['lm_del_occ_local_mean'][2]:.3f}" if has_lm else "-",
               f"random: {np.mean([A[f'lm_del_random{q}'][2] for q in range(3)]):.3f}" if has_lm else "local-mean result missing")])
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(perch_spec_with_cells(A["spectrogram"], M, top, "Perch input spectrogram; cyan = top 12.5 % local-mean occlusion cells"),
                        width="stretch")
    with c2:
        if has_lm:
            st.plotly_chart(charts.grid_map(M, edges, "Local-mean occlusion: logit drop when a cell is removed"), width="stretch")
        else:
            ui.unavailable("local-mean occlusion was not computed for this window")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(cam_map(A["cam"]), width="stretch")
    with c2:
        with st.expander("Superseded: noise-floor occlusion (kept for transparency)"):
            ui.note("The Phase 8 audit showed noise-floor masking creates SRKW-like evidence (background windows: median p 0.02 -> 0.48 "
                    "after masking 12.5 % of cells). Do not use this map for interpretation.", warn=True)
            st.plotly_chart(charts.grid_map(A["occ_noise_floor"], edges, "noise-floor occlusion (superseded)"), width="stretch")
    ui.note("Highlighted cells are where removing audio changes the model's SRKW score most. This shows model influence, not "
            "biological cause. Method: STFT occlusion, 16 time x 8 mel-band cells, local-mean fill, Perch 2.0 + Phase 4B head.")


def _on_demand() -> None:
    ok, msg = S.bridge().available()
    if not ok:
        ui.local_only(msg + ". The saved explanations above are unaffected.")
        return
    rec = S.recordings()
    rec = rec[rec["has_predictions"]]
    tgt = st.session_state.get("xai_target") or {"recording_id": rec["recording_id"].iloc[0], "start_s": 0.0}
    opts = rec["recording_id"].tolist()
    c1, c2 = st.columns([2.5, 1])
    rid = c1.selectbox("Recording", opts, index=opts.index(tgt["recording_id"]) if tgt["recording_id"] in opts else 0, key="xai_rec",
                       format_func=lambda r: S.short(r, 70))
    r = S.rec_row(rid)
    start = c2.number_input("Window start (s)", 0.0, max(0.0, float(r["duration_seconds"]) - 5.0),
                            float(tgt["start_s"]) if tgt["recording_id"] == rid else 0.0, 1.0)
    st.caption("128 masked copies are scored by Perch on CPU (about 16-27 s). Results are cached in outputs/dashboard_cache/xai.")
    if st.button("Compute explanation for this 5 s window", type="primary"):
        with st.spinner("Running local-mean occlusion in the TensorFlow environment..."):
            try:
                arr, meta = S.bridge().occlusion(S.paths().root / r["file_path"], float(start), r.get("channel_method", "first") or "first", rid)
            except Exception as ex:  # noqa: BLE001
                st.error(f"Explanation could not be generated: {ex}")
                return
        st.session_state["xai_result"] = (rid, float(start), arr, meta)
    res = st.session_state.get("xai_result")
    if res and res[0] == rid:
        _, s0, arr, meta = res
        ui.cards([("p(SRKW) of this window", f"{meta['p_srkw']:.3f}", f"logit {meta['logit']:.2f}"),
                  ("After deleting top 12.5 %", f"{meta['p_after_top_12.5pct']:.3f}", f"random cells: {np.mean(meta['p_after_random_12.5pct']):.3f}"),
                  ("Fill", meta["fill"], f"{meta['cells']} cells"), ("Compute time", f"{meta['seconds']} s", "cached afterwards")])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(perch_spec_with_cells(arr["spectrogram"], arr["occ"], arr["top_cells"], f"{S.short(rid, 34)} @ {s0:.0f} s"), width="stretch")
        with c2:
            st.plotly_chart(charts.grid_map(arr["occ"], meta["freq_edges_hz"], "Local-mean occlusion (on demand)"), width="stretch")
        if meta["p_srkw"] < 0.5:
            ui.note("The model scores this window below 0.5, so the map mostly shows counter-evidence and is harder to interpret.", warn=True)


def _evaluation() -> None:
    R = S.json_file("p8")
    au, sm = R.get("audit", {}), R.get("summary", {})
    lm = au.get("corrected_local_mean_deletion")
    if not lm:
        ui.unavailable("Phase 8 audit results not found")
        return
    ui.cards([("Windows", f"{lm['n_positive']}", f"from {lm['n_recordings']} recordings (p >= 0.5)", True),
              ("Median p after top 12.5 %", f"{lm['occ_local_mean_12.5pct_p_median']:.3f}", "local-mean occlusion order"),
              ("Median p after random 12.5 %", f"{lm['random_12.5pct_p_median']:.3f}", "same number of cells"),
              ("Mean paired drop", f"{lm['occ_local_mean_12.5pct_drop_vs_random']['mean']:.2f}",
               "95 % CI {:.2f}-{:.2f}, recording bootstrap".format(*lm["occ_local_mean_12.5pct_drop_vs_random"]["ci95"])),
              ("Perch-CAM order", f"{lm['cam_12.5pct_drop_vs_random']['mean']:.2f}", "paired drop (weaker)")])
    xe = S.xai_examples()
    pos = [e for e, p in zip(xe["example_id"], xe["p_srkw"]) if p >= 0.5]
    curves = {"occlusion (local mean)": [], "Perch-CAM": [], "random": []}
    for eid in pos:
        try:
            A = S.xai_arrays(eid)
        except Exception:  # noqa: BLE001
            continue
        if "lm_del_occ_local_mean" not in A:
            continue
        curves["occlusion (local mean)"].append(A["lm_del_occ_local_mean"])
        curves["Perch-CAM"].append(A["lm_del_cam"])
        curves["random"].append(np.mean([A[f"lm_del_random{q}"] for q in range(3)], 0))
    fig = go.Figure()
    xs = np.arange(5) / 16 * 100
    for (name, ys), col in zip(curves.items(), ["#22d3ee", "#a78bfa", "#8aa4bf"]):
        if ys:
            Y = np.stack(ys)
            fig.add_trace(go.Scatter(x=xs, y=np.median(Y, 0), name=f"{name} (median, n={len(Y)})", line=dict(color=col, width=2.5)))
    fig.update_layout(title="Deletion curves, local-mean fill (0-25 % of cells; the artefact-limited range)", height=340)
    fig.update_xaxes(title="% of cells removed")
    fig.update_yaxes(title="p(SRKW)", range=[0, 1])
    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.plotly_chart(fig, width="stretch")
    with c2:
        rnd, stab = sm.get("randomization", {}), sm.get("stability", {})
        st.markdown("**Sanity and robustness (measured in Phase 8)**")
        st.dataframe(pd.DataFrame([
            ("Head randomisation, occlusion map (Spearman)", rnd.get("occ_rank_corr_median"), "low = map depends on the model"),
            ("Head randomisation, CAM (Spearman)", rnd.get("cam_rank_corr_median"), "partly model-independent"),
            ("Stability, 30 dB white noise, occlusion", stab.get("stab_occ_noise_white_30"), "8 windows"),
            ("Stability, 30 dB white noise, CAM", stab.get("stab_cam_noise_white_30"), "8 windows"),
            ("Stability, +6 dB gain", stab.get("stab_occ_gain_6"), "trivially 1 (Perch normalises level)"),
            ("CAM completeness error (max)", sm.get("sanity", {}).get("max_cam_completeness_error"), "exact decomposition"),
            ("p reproduced vs Phase 6 (max |dp|)", sm.get("sanity", {}).get("max_abs_p_diff_vs_phase6"), "fp16 storage"),
        ], columns=["check", "value", "note"]), hide_index=True, width="stretch",
            column_config={"value": st.column_config.NumberColumn(format="%.3g")})
        ui.note("Insertion curves (noise-floor fill) pass through heavily masked, artefact-prone inputs and are not used as evidence "
                "(Phase 8 audit).", warn=True)
        with st.expander("Insertion curves (noise-floor fill; shown for completeness, not evidence)"):
            ins = {"occlusion": [], "Perch-CAM": [], "random": []}
            for eid in pos:
                try:
                    A = S.xai_arrays(eid)
                except Exception:  # noqa: BLE001
                    continue
                ins["occlusion"].append(A["ins_occlusion"])
                ins["Perch-CAM"].append(A["ins_cam"])
                ins["random"].append(np.mean([A[k] for k in A if k.startswith("ins_random") and k[10:].isdigit()], 0))
            f3 = go.Figure()
            for (name, ys), col in zip(ins.items(), ["#22d3ee", "#a78bfa", "#8aa4bf"]):
                if ys:
                    Y = np.stack(ys)
                    f3.add_trace(go.Scatter(x=np.linspace(0, 100, Y.shape[1]), y=np.median(Y, 0), name=f"{name} (n={len(Y)})", line=dict(color=col)))
            f3.update_layout(height=260, title="median p(SRKW) while restoring cells")
            f3.update_xaxes(title="% of cells restored")
            st.plotly_chart(f3, width="stretch")
    st.subheader("Frequency-band attribution profiles (test, local-mean occlusion)")
    bc = sm.get("by_category", {})
    edges = sm.get("freq_edges_hz", [])
    rows = []
    for cat in ("test:srkw_tp", "test:hb_fp_call", "test:hb_call_neg", "test:hb_call_unfamiliar", "test:background"):
        v = bc.get(cat, {}).get("lm_band_sum_delta_logit")
        if v:
            rows += [{"category": f"{cat.split(':')[1]} (n={bc[cat]['n']})", "band": f"{edges[j]/1000:.1f}-{edges[j+1]/1000:.1f}k", "logit drop": v[j], "j": j}
                     for j in range(len(v))]
    if rows:
        import plotly.express as px
        df = pd.DataFrame(rows)
        f2 = px.line(df, x="band", y="logit drop", color="category", markers=True, height=340)
        f2.add_hline(y=0, line=dict(color=ui.MUTED, width=1))
        f2.update_yaxes(title="median summed logit drop per band")
        st.plotly_chart(f2, width="stretch")
        st.caption("Positive = the band supports the SRKW score. SRKW calls and humpback false alarms both rely mainly on 2.9-4.5 kHz.")


def render() -> None:
    ui.header("Explainable AI", "Phase 8: what influenced the deployed Perch classifier")
    t1, t2, t3 = st.tabs(["Saved explanations (74 windows)", "Explain a window on demand", "Evaluation and sanity checks"])
    with t1:
        _saved_examples()
    with t2:
        _on_demand()
    with t3:
        _evaluation()
    st.caption("AST Integrated Gradients exist only for the AST challenger (Phase 8); Perch cannot be differentiated, so gradient methods are "
               "not offered for the deployed model.")
