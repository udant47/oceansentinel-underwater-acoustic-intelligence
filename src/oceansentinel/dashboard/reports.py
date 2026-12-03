"""CSV and PDF exports (pure functions; matplotlib PdfPages, no extra dependencies)."""

from __future__ import annotations

import io
import platform
import time
from typing import Any

import numpy as np
import pandas as pd

CSV_COLUMNS = ["event_id", "recording_id", "source_dataset", "split", "start_time_seconds", "end_time_seconds", "duration_seconds",
               "event_type", "predicted_class", "confidence", "p_srkw_mean", "unknown_state", "anomaly_score", "detection_method",
               "ground_truth_label", "annotation_available", "recording_level_label"]

LIMITATIONS = [
    "All events are model predictions, not verified observations.",
    "Labelled audio comes from one hydrophone site (Orcasound Lab); cross-site generalisation has not been demonstrated.",
    "SRKW annotations cover two recording days; humpback test/val come from one day each.",
    "Event score = mean p(SRKW) x share of positive windows; it is not a calibrated probability of a correct detection.",
    "Anomaly = distance from the training background; it is not a species identification. Thresholds do not transfer across days.",
    "Sperm-whale recordings are unverified and MBARI recordings are unlabelled (exploratory only).",
    "Orcasound data are CC BY-NC-SA (non-commercial). MBARI data are CC BY.",
]


def events_csv(ev: pd.DataFrame, rec: pd.DataFrame) -> bytes:
    """Event-level CSV with the documented columns (only fields that exist in the source outputs)."""
    d = ev.merge(rec[["recording_id", "source_dataset"]], on="recording_id", how="left") if "source_dataset" not in ev.columns else ev.copy()
    d = d.rename(columns={"start_s": "start_time_seconds", "end_s": "end_time_seconds", "duration_s": "duration_seconds"})
    for c in CSV_COLUMNS:
        if c not in d.columns:
            d[c] = ""
    return d[CSV_COLUMNS].to_csv(index=False, float_format="%.4f").encode("utf-8")


def _text_page(pdf, title: str, lines: list[str], fs: int = 9) -> None:
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.95, title, fontsize=15, weight="bold", color="#0b1a2e")
    y = 0.91
    for ln in lines:
        for chunk in [ln[i:i + 105] for i in range(0, max(len(ln), 1), 105)] or [""]:
            fig.text(0.07, y, chunk, fontsize=fs, family="DejaVu Sans")
            y -= 0.018
            if y < 0.05:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                y = 0.95
    pdf.savefig(fig)
    plt.close(fig)


def events_pdf(ev: pd.DataFrame, rec: pd.DataFrame, config: dict[str, Any], spectrograms: list[dict] | None = None,
               xai: list[dict] | None = None, max_rows: int = 40) -> bytes:
    """Concise PDF: identification, configuration, recordings, events, class distribution, anomaly summary,
    up to 3 spectrograms and 2 explanation panels, limitations, software."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buf = io.BytesIO()
    recs = rec[rec["recording_id"].isin(ev["recording_id"].unique())] if len(ev) else rec.iloc[:0]
    with PdfPages(buf) as pdf:
        lines = ["OceanSentinel: underwater acoustic intelligence (research prototype)",
                 f"Generated {time.strftime('%Y-%m-%d %H:%M')} by the OceanSentinel dashboard.", "",
                 "ANALYSIS CONFIGURATION"] + [f"  {k}: {v}" for k, v in config.items()] + ["", f"RECORDINGS ({len(recs)})"]
        for r in recs.itertuples():
            rid = r.recording_id if len(r.recording_id) <= 60 else "..." + r.recording_id[-57:]
            lines.append(f"  {rid} | {r.split} | {r.duration_seconds:.0f} s | {r.sample_rate} Hz | {r.recording_date}")
        lines += ["", "SUMMARY (model predictions)"]
        for k, n in ev["event_type"].value_counts().items() if len(ev) else []:
            lines.append(f"  {k}: {n}")
        if len(ev) and ev["anomaly_score"].notna().any():
            a = ev["anomaly_score"].dropna()
            lines.append(f"  anomaly score over events: median {a.median():.1f}, max {a.max():.1f}")
        lines += ["", "LIMITATIONS"] + [f"  - {x}" for x in LIMITATIONS]
        lines += ["", "SOFTWARE", f"  Python {platform.python_version()} on {platform.system()} {platform.release()}",
                  "  Perch 2.0 (CPU SavedModel) embeddings; Phase 4B logistic head (T = 1.60); Phase 5 open-set policy; "
                  "Phase 6 segmentation; Phase 7 kNN anomaly detector (all frozen)."]
        _text_page(pdf, "OceanSentinel analysis report", lines)
        # events table
        t = ev.head(max_rows)
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        ax.set_title(f"Detected events (model predictions): first {len(t)} of {len(ev)}", fontsize=12, loc="left")
        if len(t):
            cells = [[r.event_id, r.recording_id[-28:], r.event_type, f"{r.start_s:.1f}", f"{r.end_s:.1f}",
                      "-" if pd.isna(r.confidence) else f"{r.confidence:.3f}", "-" if pd.isna(r.anomaly_score) else f"{r.anomaly_score:.1f}",
                      str(r.unknown_state), str(getattr(r, "ground_truth_label", ""))[:24]] for r in t.itertuples()]
            tb = ax.table(cellText=cells, colLabels=["event", "recording", "type", "start s", "end s", "score", "anomaly", "unknown", "annotation"],
                          loc="upper left", cellLoc="left")
            tb.auto_set_font_size(False)
            tb.set_fontsize(6.5)
            tb.scale(1, 1.15)
        else:
            ax.text(0.02, 0.9, "No events match the selected filters.", fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)
        # distributions
        if len(ev):
            fig, ax = plt.subplots(1, 2, figsize=(11.69, 4.5))
            ev["event_type"].value_counts().plot.bar(ax=ax[0], color=["#22d3ee", "#a78bfa", "#f59e0b"][: ev["event_type"].nunique()])
            ax[0].set_title("Event types (predictions)")
            a = ev["anomaly_score"].dropna()
            if len(a):
                ax[1].hist(a, bins=30, color="#f59e0b")
                if "anomaly_threshold" in config:
                    ax[1].axvline(float(config["anomaly_threshold"]), color="k", ls="--")
            ax[1].set_title("Anomaly score of events")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        for sp in (spectrograms or [])[:3]:
            fig, ax = plt.subplots(figsize=(11.69, 4.2))
            S, t_, c = sp["S"], sp["t"], sp["centres"]
            ax.imshow(S, origin="lower", aspect="auto", extent=[t_[0] + sp["t0"], t_[-1] + sp["t0"], 0, len(c)], cmap="magma",
                      vmin=np.percentile(S, 5), vmax=np.percentile(S, 99.5))
            for a_, b_ in sp.get("spans", []):
                ax.axvspan(a_, b_, ymin=0.96, ymax=1.0, color="#22d3ee")
            ticks = [h for h in (250, 500, 1000, 2000, 4000, 8000) if c[0] <= h <= c[-1]]
            ax.set_yticks([int(np.argmin(np.abs(c - h))) for h in ticks], [str(h) for h in ticks])
            ax.set_ylabel("Hz (mel)")
            ax.set_xlabel("time in recording (s)")
            ax.set_title(sp["title"], fontsize=10)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        for xp in (xai or [])[:2]:
            fig, ax = plt.subplots(1, 2, figsize=(11.69, 4.2))
            ax[0].imshow(xp["spectrogram"].astype(np.float32).T, origin="lower", aspect="auto", extent=[0, 5, 0, 128], cmap="magma")
            ax[0].set_title(f"{xp['title']} (Perch input spectrogram)", fontsize=9)
            M = xp["occ"]
            v = float(np.abs(M).max()) or 1.0
            ax[1].imshow(M.T, origin="lower", aspect="auto", extent=[0, 5, 0, M.shape[1]], cmap="RdBu_r", vmin=-v, vmax=v)
            ax[1].set_title("local-mean occlusion: logit drop per cell (model influence, not biological cause)", fontsize=9)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        d = pdf.infodict()
        d["Title"] = "OceanSentinel analysis report"
        d["Subject"] = "Model predictions (not verified observations)"
    return buf.getvalue()
