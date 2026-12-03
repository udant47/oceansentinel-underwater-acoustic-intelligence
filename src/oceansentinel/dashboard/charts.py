"""Plotly figures shared by several pages (all inputs are real arrays; nothing is synthesised)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from oceansentinel.dashboard.ui import CAT, LABEL, LINE, MUTED


def spectrogram(S: np.ndarray, t: np.ndarray, centres_hz: np.ndarray, t0: float = 0.0, title: str = "",
                spans: list[tuple[float, float, str, str]] | None = None, lines: list[tuple[float, str, str]] | None = None,
                height: int = 330) -> go.Figure:
    """Log-mel heatmap on a mel-index axis with Hz tick labels. ``spans``: (start, end, colour, label) in
    recording time drawn as bars above the spectrogram; ``lines``: (time, colour, label) vertical lines."""
    y = np.arange(len(centres_hz))
    ticks_hz = [h for h in (100, 250, 500, 1000, 2000, 4000, 8000, 16000) if centres_hz[0] <= h <= centres_hz[-1]]
    tick_idx = [int(np.argmin(np.abs(centres_hz - h))) for h in ticks_hz]
    vmax = float(np.percentile(S, 99.5))
    fig = go.Figure(go.Heatmap(z=S, x=t + t0, y=y, colorscale="Magma", zmin=float(np.percentile(S, 5)), zmax=vmax, colorbar=dict(title="dB", thickness=10),
                               hovertemplate="t=%{x:.2f}s<br>mel bin %{y}<br>%{z:.1f} dB<extra></extra>"))
    top = len(y)
    for k, (a, b, col, lab) in enumerate(spans or []):
        fig.add_shape(type="rect", x0=a, x1=b, y0=top + 1 + 4 * (k % 3), y1=top + 4 + 4 * (k % 3), fillcolor=col, line_width=0, opacity=0.9)
        fig.add_annotation(x=(a + b) / 2, y=top + 2.5 + 4 * (k % 3), text=lab, showarrow=False, font=dict(size=9, color="#06101f"))
    for x, col, lab in lines or []:
        fig.add_vline(x=x, line=dict(color=col, width=1.5, dash="dash"), annotation_text=lab, annotation_font_size=9, annotation_font_color=col)
    fig.update_yaxes(tickvals=tick_idx, ticktext=[f"{h/1000:g}k" if h >= 1000 else str(h) for h in ticks_hz], title="Hz (mel scale)",
                     range=[-0.5, top + 14])
    fig.update_xaxes(title="time in recording (s)")
    fig.update_layout(title=title, height=height)
    return fig


def waveform(x: np.ndarray, sr: int, t0: float = 0.0, height: int = 150) -> go.Figure:
    n = len(x)
    step = max(1, n // 4000)                  # min/max decimation for display
    xs = x[: n - n % step].reshape(-1, step) if step > 1 else x[:, None]
    t = t0 + (np.arange(len(xs)) * step) / sr
    fig = go.Figure([go.Scatter(x=t, y=xs.max(1), line=dict(width=0.6, color="#22d3ee"), name="max", hoverinfo="skip"),
                     go.Scatter(x=t, y=xs.min(1), line=dict(width=0.6, color="#22d3ee"), fill="tonexty", name="min", hoverinfo="skip")])
    fig.update_layout(height=height, showlegend=False, margin=dict(l=48, r=16, t=10, b=30))
    fig.update_xaxes(title="time in recording (s)")
    fig.update_yaxes(title="amplitude")
    return fig


def timeline(w: pd.DataFrame, ev: pd.DataFrame, ann: pd.DataFrame | None, thr_unf: float, thr_anom: float, height: int = 560) -> go.Figure:
    """Window scores (top three rows) and interval tracks (bottom) on a shared recording-relative time axis."""
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.26, 0.2, 0.2, 0.34],
                        subplot_titles=("p(SRKW), temperature-scaled model score", "unfamiliarity (Phase 5 kNN-1 distance)",
                                        "anomaly score (Phase 7 kNN distance)", "intervals"))
    if len(w):
        w = w.sort_values("start_s")
        fig.add_trace(go.Scatter(x=w["centre_s"], y=w["p_srkw"], mode="lines", line=dict(color=CAT["srkw_event"], width=1.2), name="p(SRKW)",
                                 customdata=np.stack([w["state"], w["start_s"]], 1),
                                 hovertemplate="window %{customdata[1]:.0f}-%{x:.0f}+2.5 s<br>p=%{y:.3f}<br>%{customdata[0]}<extra></extra>"), 1, 1)
        fig.add_hline(y=0.5, line=dict(color=MUTED, dash="dot", width=1), row=1, col=1)
        fig.add_trace(go.Scatter(x=w["centre_s"], y=w["unfamiliarity"], mode="lines", line=dict(color=CAT["unfamiliar_segment"], width=1.1),
                                 name="unfamiliarity"), 2, 1)
        fig.add_hline(y=thr_unf, line=dict(color=CAT["unfamiliar_segment"], dash="dot", width=1), row=2, col=1)
        fig.add_trace(go.Scatter(x=w["centre_s"], y=w["anomaly_score"], mode="lines", line=dict(color=CAT["anomaly_event"], width=1.1),
                                 name="anomaly score"), 3, 1)
        fig.add_hline(y=thr_anom, line=dict(color=CAT["anomaly_event"], dash="dot", width=1), row=3, col=1)
    tracks = [("annotation", "verified annotations"), ("srkw_event", LABEL["srkw_event"]), ("unfamiliar_segment", LABEL["unfamiliar_segment"]),
              ("anomaly_event", LABEL["anomaly_event"])]
    ymap = {k: i for i, (k, _) in enumerate(tracks)}
    rows = []
    if ann is not None and len(ann):
        for r in ann.itertuples():
            rows.append(("annotation", r.start_s, r.end_s, f"{r.mapped_label or r.original_label} ({r.kind})", None))
    for r in ev.itertuples():
        rows.append((r.event_type, r.start_s, r.end_s, f"{r.event_id}<br>{r.predicted_class}<br>conf {r.confidence if r.confidence == r.confidence else '-'}"
                     f"<br>anomaly {r.anomaly_score:.1f}" if r.anomaly_score == r.anomaly_score else f"{r.event_id}<br>{r.predicted_class}", r.event_id))
    for k, lab in tracks:
        sel = [x for x in rows if x[0] == k]
        if not sel:
            continue
        xs, ys, txt, ids = [], [], [], []
        for _, a, b, t, eid in sel:
            xs += [a, b, None]
            ys += [ymap[k]] * 2 + [None]
            txt += [t, t, None]
            ids += [eid, eid, None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=CAT[k], width=12), name=lab, text=txt, customdata=ids,
                                 hovertemplate="%{text}<extra></extra>"), 4, 1)
    fig.update_yaxes(tickvals=list(ymap.values()), ticktext=[lab for _, lab in tracks], range=[-0.6, len(tracks) - 0.4], row=4, col=1)
    fig.update_yaxes(range=[-0.02, 1.02], row=1, col=1)
    fig.update_xaxes(title="time in recording (s)", row=4, col=1, rangeslider=dict(visible=True, thickness=0.04))
    fig.update_layout(height=height, showlegend=False, hovermode="closest", dragmode="zoom")
    for a in fig.layout.annotations:
        a.font.size = 11
        a.font.color = MUTED
    return fig


def grid_map(M: np.ndarray, freq_edges: list[float], title: str, cmap: str = "RdBu_r", height: int = 300, duration: float = 5.0) -> go.Figure:
    """Cell map (time x band) on an evenly spaced band axis labelled with Hz edges."""
    v = float(np.nanmax(np.abs(M))) or 1.0
    nb = M.shape[1]
    fig = go.Figure(go.Heatmap(z=M.T, x=np.linspace(0, duration, M.shape[0] + 1)[:-1] + duration / M.shape[0] / 2, y=np.arange(nb),
                               colorscale=cmap, zmin=-v, zmax=v, colorbar=dict(title="logit", thickness=10),
                               hovertemplate="t=%{x:.2f}s band %{y}<br>%{z:.3f}<extra></extra>"))
    fig.update_yaxes(tickvals=np.arange(nb) - 0.5 + 0.5, ticktext=[f"{freq_edges[j]/1000:.1f}-{freq_edges[j+1]/1000:.1f}k" for j in range(nb)],
                     title="band (Hz)")
    fig.update_xaxes(title="time in window (s)")
    fig.update_layout(title=title, height=height)
    return fig
