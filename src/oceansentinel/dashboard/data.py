"""Adapters from the saved Phase 1-8 artefacts to tidy DataFrames (pure functions, no Streamlit).

Nothing here recomputes a model output: window predictions come from Phase 6, anomaly scores from Phase 7,
explanations from Phase 8. Each loader validates the columns it needs and raises ``DataUnavailable`` with a
readable message when an artefact is missing, so pages can show the problem instead of crashing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from oceansentinel.dashboard.paths import Paths

SPLITS_WITH_PREDICTIONS = ("val", "test", "unknown_eval", "unlabeled")
EVENT_TYPES = {
    "srkw_event": "SRKW event (model prediction)",
    "unfamiliar_segment": "Potentially unfamiliar (open-set)",
    "anomaly_event": "Anomalous activity (vs background)",
}
SPLIT_ROLE = {"train": "training (no held-out predictions)", "val": "validation", "test": "test (held out)",
              "unknown_eval": "exploratory: sperm whale, unverified", "unlabeled": "exploratory: MBARI, unlabelled"}


class DataUnavailable(RuntimeError):
    """A required artefact is missing or malformed; the message is shown to the user."""


def require_file(path: Path, what: str) -> Path:
    if not Path(path).exists():
        raise DataUnavailable(f"{what} not found: {Path(path).as_posix()}")
    return Path(path)


def require_columns(df: pd.DataFrame, cols: Iterable[str], what: str) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise DataUnavailable(f"{what}: missing columns {missing}")
    return df


def read_json(path: Path, what: str) -> dict[str, Any]:
    try:
        return json.loads(require_file(path, what).read_text(encoding="utf-8"))
    except json.JSONDecodeError as ex:
        raise DataUnavailable(f"{what} is not valid JSON: {ex}") from ex


# ----------------------------------------------------------------------------- recordings and annotations

def load_annotations(P: Paths) -> pd.DataFrame:
    a = pd.read_csv(require_file(P.annotations, "annotation manifest"), dtype={"exclusion_reason": str})
    require_columns(a, ["recording_id", "mapped_label", "original_label", "start_s", "end_s", "confidence", "exclusion_reason"], "annotations")
    a["exclusion_reason"] = a["exclusion_reason"].fillna("")
    a["kind"] = np.select(
        [a["start_s"].isna(), a["exclusion_reason"] != ""],
        ["recording-level label (weak, no timestamps)", "uncertain / excluded"],
        default="event annotation (human verified)")
    return a


def load_recordings(P: Paths) -> pd.DataFrame:
    r = pd.read_csv(require_file(P.recordings, "recording manifest"))
    require_columns(r, ["recording_id", "source_dataset", "split", "duration_seconds", "sample_rate", "channels",
                        "site_id", "recording_date", "license", "file_path", "annotation_scope"], "recordings")
    if P.preprocessed.exists():
        q = pd.read_csv(P.preprocessed)
        keep = ["recording_id", "channel_method", "qc_status", "qc_reasons", "qc_rms_dbfs", "qc_peak_dbfs", "qc_clip_ratio",
                "qc_silence_ratio", "qc_dropout_frames", "qc_dyn_range_p95_p10_db"]
        r = r.merge(q[[c for c in keep if c in q.columns]], on="recording_id", how="left")
    a = load_annotations(P)
    cnt = a.groupby(["recording_id", "kind"]).size().unstack(fill_value=0)
    cnt.columns = [{"event annotation (human verified)": "n_verified_events", "uncertain / excluded": "n_uncertain",
                    "recording-level label (weak, no timestamps)": "n_recording_labels"}[c] for c in cnt.columns]
    r = r.merge(cnt, left_on="recording_id", right_index=True, how="left")
    for c in ("n_verified_events", "n_uncertain", "n_recording_labels"):
        r[c] = r.get(c, 0)
        r[c] = r[c].fillna(0).astype(int)
    r["duration_min"] = r["duration_seconds"] / 60
    r["role"] = r["split"].map(SPLIT_ROLE).fillna(r["split"])
    r["has_predictions"] = r["split"].isin(SPLITS_WITH_PREDICTIONS)
    r["processing_status"] = np.where(r["has_predictions"], "held-out predictions available", "training recording: not scored")
    return r


# ----------------------------------------------------------------------------- window predictions + anomaly scores

def _store_window_ids(path: Path) -> np.ndarray:
    import h5py
    with h5py.File(path, "r") as f:
        return np.array([x.decode() if isinstance(x, bytes) else x for x in f["meta/window_id"][:]], dtype=object)


def load_windows(P: Paths, splits: Iterable[str] = SPLITS_WITH_PREDICTIONS) -> pd.DataFrame:
    """Phase 6 window predictions joined with Phase 7 window anomaly scores (aligned by inference-store order)."""
    thr = read_json(P.p7_frozen, "Phase 7 frozen anomaly config")["threshold"]
    out = []
    for s in splits:
        w = pd.read_csv(require_file(P.window_predictions / f"{s}.csv.gz", f"Phase 6 window predictions ({s})"))
        require_columns(w, ["recording_id", "window_id", "start_s", "end_s", "p_srkw", "unfamiliarity", "state"], f"window predictions {s}")
        sc = np.load(require_file(P.anomaly_scores / f"perch_infer_{s}.npy", f"Phase 7 window scores ({s})"))
        ids = _store_window_ids(require_file(P.infer_store / f"{s}.h5", f"inference embeddings ({s})"))
        if len(ids) != len(sc):
            raise DataUnavailable(f"Phase 7 scores ({len(sc)}) and inference store ({len(ids)}) differ for {s}")
        w = w.merge(pd.DataFrame({"window_id": ids, "anomaly_score": sc.astype(float)}), on="window_id", how="left", validate="one_to_one")
        out.append(w)
    w = pd.concat(out, ignore_index=True)
    w["anomaly_flag"] = w["anomaly_score"] >= thr
    w["centre_s"] = w["start_s"] + 2.5
    return w


# ----------------------------------------------------------------------------- events

def _anomaly_in(windows: pd.DataFrame, rid: str, a: float, b: float) -> float:
    m = windows[(windows["recording_id"] == rid) & (windows["start_s"] >= a - 1e-6) & (windows["end_s"] <= b + 1e-6)]
    return float(m["anomaly_score"].mean()) if len(m) else np.nan


def load_events(P: Paths, windows: pd.DataFrame | None = None, annotations: pd.DataFrame | None = None) -> pd.DataFrame:
    """One table for the three event kinds. Times are recording-relative seconds (refined boundaries)."""
    rows = []
    for s in SPLITS_WITH_PREDICTIONS:
        e = pd.read_csv(require_file(P.events / f"{s}_events.csv.gz", f"Phase 6 events ({s})"))
        require_columns(e, ["recording_id", "start_s", "end_s", "raw_start_s", "raw_end_s", "event_confidence", "p_mean", "unf_max",
                            "overlaps_unfamiliar"], f"events {s}")
        for i, r in e.iterrows():
            rows.append({"event_id": f"{s}-srkw-{i:04d}", "split": s, "recording_id": r["recording_id"], "event_type": "srkw_event",
                         "predicted_class": "SRKW call activity (model)", "start_s": r["start_s"], "end_s": r["end_s"],
                         "raw_start_s": r["raw_start_s"], "raw_end_s": r["raw_end_s"], "confidence": r["event_confidence"],
                         "p_srkw_mean": r["p_mean"], "unknown_state": "overlaps unfamiliar" if bool(r["overlaps_unfamiliar"]) else "known",
                         "detection_method": "Perch + Phase 4B head + Phase 5 policy + Phase 6 segmentation"})
        g = pd.read_csv(require_file(P.events / f"{s}_unfamiliar_segments.csv.gz", f"Phase 6 unfamiliar segments ({s})"))
        for i, r in g.iterrows():
            rows.append({"event_id": f"{s}-unf-{i:04d}", "split": s, "recording_id": r["recording_id"], "event_type": "unfamiliar_segment",
                         "predicted_class": "potentially unfamiliar", "start_s": r["start_s"], "end_s": r["end_s"],
                         "raw_start_s": r["start_s"], "raw_end_s": r["end_s"], "confidence": np.nan, "p_srkw_mean": np.nan,
                         "unknown_state": "potentially unfamiliar", "unfamiliarity_max": r["unf_max"],
                         "detection_method": "Phase 5 kNN-1 cosine distance >= threshold"})
    for f in ("anomaly_events_dev.csv", "anomaly_events_test.csv"):
        a = pd.read_csv(require_file(P.anomaly_events / f, f"Phase 7 anomaly events ({f})"))
        require_columns(a, ["event_id", "recording_id", "split", "start_s", "end_s", "raw_start_s", "raw_end_s", "score_mean", "score_max"], f)
        for _, r in a.iterrows():
            rows.append({"event_id": r["event_id"], "split": r["split"], "recording_id": r["recording_id"], "event_type": "anomaly_event",
                         "predicted_class": "anomalous activity", "start_s": r["start_s"], "end_s": r["end_s"], "raw_start_s": r["raw_start_s"],
                         "raw_end_s": r["raw_end_s"], "confidence": np.nan, "p_srkw_mean": np.nan,
                         "unknown_state": "overlaps unfamiliar" if bool(r["overlaps_unfamiliar_segment"]) else "-",
                         "anomaly_score": r["score_mean"], "anomaly_score_max": r["score_max"],
                         "detection_method": "Phase 7 kNN (k=20, Euclidean, standardised Perch, extended background)"})
    ev = pd.DataFrame(rows)
    ev["duration_s"] = ev["end_s"] - ev["start_s"]
    if windows is not None:
        miss = ev["event_type"] != "anomaly_event"
        ev.loc[miss, "anomaly_score"] = [_anomaly_in(windows, r.recording_id, r.raw_start_s, r.raw_end_s) for r in ev[miss].itertuples()]
    if annotations is not None:
        ev = attach_ground_truth(ev, annotations)
    return ev.sort_values(["recording_id", "start_s", "event_type"]).reset_index(drop=True)


def attach_ground_truth(ev: pd.DataFrame, ann: pd.DataFrame) -> pd.DataFrame:
    """Annotated labels overlapping each event (verified event annotations only; weak labels listed separately)."""
    verified = ann[ann["kind"] == "event annotation (human verified)"]
    by = {rid: g for rid, g in verified.groupby("recording_id")}
    weak = ann[ann["kind"].str.startswith("recording-level")].groupby("recording_id")["mapped_label"].apply(lambda s: ", ".join(sorted(set(s))))
    gt, avail = [], []
    for r in ev.itertuples():
        g = by.get(r.recording_id)
        if g is None or not len(g):
            gt.append("")
            avail.append("none" if r.recording_id not in weak.index else "recording-level only")
            continue
        o = g[(g["start_s"] < r.end_s) & (g["end_s"] > r.start_s)]
        gt.append(", ".join(sorted(set(o["mapped_label"]))) if len(o) else "no overlapping annotation")
        avail.append("event-level (verified)")
    ev = ev.copy()
    ev["ground_truth_label"] = gt
    ev["annotation_available"] = avail
    ev["recording_level_label"] = ev["recording_id"].map(weak).fillna("")
    return ev


def filter_events(ev: pd.DataFrame, recordings: Iterable[str] | None = None, types: Iterable[str] | None = None,
                  min_confidence: float | None = None, min_anomaly: float | None = None,
                  t0: float | None = None, t1: float | None = None) -> pd.DataFrame:
    """Pure filter. A confidence filter only constrains SRKW events (other kinds carry no confidence);
    the anomaly filter drops rows whose anomaly score is missing or below the value."""
    m = pd.Series(True, index=ev.index)
    if recordings is not None:
        m &= ev["recording_id"].isin(list(recordings))
    if types is not None:
        m &= ev["event_type"].isin(list(types))
    if min_confidence is not None:
        m &= (ev["event_type"] != "srkw_event") | (ev["confidence"].fillna(-1) >= min_confidence)
    if min_anomaly is not None:
        m &= ev["anomaly_score"].fillna(-np.inf) >= min_anomaly
    if t0 is not None:
        m &= ev["end_s"] > t0
    if t1 is not None:
        m &= ev["start_s"] < t1
    return ev[m]


# ----------------------------------------------------------------------------- metrics (existing measurements only)

@dataclass
class MetricRow:
    phase: str
    task: str
    split: str
    metric: str
    value: float
    note: str = ""


def load_metrics(P: Paths) -> pd.DataFrame:
    rows: list[MetricRow] = []
    try:
        b = read_json(P.p4b, "Phase 4B results")["final_val"]["perch"]["phase4b_selected"]["val"]
        for k in ("pr_auc", "roc_auc", "macro_f1", "precision", "recall", "fpr", "ece", "brier"):
            rows.append(MetricRow("4B", "SRKW window classification (Perch head)", "validation", k, b[k]))
    except DataUnavailable:
        pass
    try:
        t = read_json(P.p5, "Phase 5 results")["final_test"]
        for k in ("pr_auc", "roc_auc", "macro_f1", "precision", "recall", "fpr", "ece"):
            rows.append(MetricRow("5", "SRKW window classification (Perch head)", "test", k, t["known_classification_all"][k]))
        for k in ("auroc", "aupr_unknown", "fpr_at_95tpr", "unknown_recall", "known_acceptance"):
            rows.append(MetricRow("5", "Open-set: humpback calls vs known (original chain)", "test", k, t["openset_original_chain"][k]))
    except DataUnavailable:
        pass
    try:
        r6 = read_json(P.p6, "Phase 6 results")
        for split, src in (("validation", r6["grid"]["chosen"]), ("test", r6["final_test"])):
            for thr in ("0.1", "0.3", "0.5"):
                b = src["bouts"][thr]
                for k in ("precision", "recall", "f1"):
                    rows.append(MetricRow("6", f"SRKW event detection, bouts, IoU {thr}", split, k, b[k]))
            b = src["bouts"]["0.3"]
            for k in ("fp_per_hour", "mean_iou", "onset_abs_error_median_s", "offset_abs_error_median_s"):
                rows.append(MetricRow("6", "SRKW event detection, bouts, IoU 0.3", split, k, b[k]))
    except (DataUnavailable, KeyError):
        pass
    try:
        r7 = read_json(P.p7, "Phase 7 results")
        s = r7["grid"]["selected"]
        for k in ("auroc_srkw", "auroc_hb_within", "primary"):
            rows.append(MetricRow("7", "Anomaly (Perch kNN, extended background)", "validation", k, s[k]))
        t = r7["final_test"]["perch"]
        for k in ("auroc_srkw", "auroc_hb_within", "primary"):
            rows.append(MetricRow("7", "Anomaly (Perch kNN, extended background)", "test", k, t[k]))
        rows.append(MetricRow("7", "Anomaly (Perch kNN, extended background)", "test", "background_fpr_at_threshold",
                              t["at_frozen_threshold"]["fpr"], "target 0.025 on validation"))
    except (DataUnavailable, KeyError):
        pass
    try:
        au = read_json(P.p8, "Phase 8 results")["audit"]["corrected_local_mean_deletion"]
        rows.append(MetricRow("8", "XAI deletion faithfulness (local-mean occlusion, top 12.5 %)", "val+test examples",
                              "median_p_after", au["occ_local_mean_12.5pct_p_median"], f"{au['n_positive']} windows / {au['n_recordings']} recordings"))
        rows.append(MetricRow("8", "XAI deletion faithfulness (local-mean occlusion, top 12.5 %)", "val+test examples",
                              "median_p_after_random", au["random_12.5pct_p_median"]))
        rows.append(MetricRow("8", "XAI deletion faithfulness (local-mean occlusion, top 12.5 %)", "val+test examples",
                              "mean_drop_vs_random", au["occ_local_mean_12.5pct_drop_vs_random"]["mean"],
                              "95 % CI {:.2f}-{:.2f} (recording bootstrap)".format(*au["occ_local_mean_12.5pct_drop_vs_random"]["ci95"])))
    except (DataUnavailable, KeyError):
        pass
    return pd.DataFrame([r.__dict__ for r in rows])


# ----------------------------------------------------------------------------- Phase 8 explanations

def load_xai_examples(P: Paths) -> pd.DataFrame:
    ex = json.loads(require_file(P.xai_examples, "Phase 8 example list").read_text(encoding="utf-8"))
    df = pd.DataFrame(ex)
    require_columns(df, ["example_id", "recording_id", "start_s", "category", "split", "p_srkw", "unfamiliarity", "anomaly_score", "state"], "Phase 8 examples")
    df["has_noise_floor_maps"] = [(P.xai_attr / f"{e}.npz").exists() for e in df["example_id"]]
    df["has_local_mean_maps"] = [(P.xai_attr_lm / f"{e}.npz").exists() for e in df["example_id"]]
    return df


def load_xai_arrays(P: Paths, example_id: str) -> dict[str, np.ndarray]:
    out = {}
    f = require_file(P.xai_attr / f"{example_id}.npz", f"Phase 8 attribution for {example_id}")
    with np.load(f) as z:
        out.update({k: z[k] for k in z.files})
    lm = P.xai_attr_lm / f"{example_id}.npz"
    if lm.exists():
        with np.load(lm) as z:
            out.update({f"lm_{k}": z[k] for k in z.files})
    return out


def overview_stats(rec: pd.DataFrame, win: pd.DataFrame, ev: pd.DataFrame) -> dict[str, Any]:
    return {"recordings": int(len(rec)), "hours": float(rec["duration_seconds"].sum() / 3600),
            "recordings_with_predictions": int(win["recording_id"].nunique()), "windows_scored": int(len(win)),
            "srkw_events": int((ev["event_type"] == "srkw_event").sum()),
            "unfamiliar_segments": int((ev["event_type"] == "unfamiliar_segment").sum()),
            "anomaly_events": int((ev["event_type"] == "anomaly_event").sum()),
            "unfamiliar_windows": int((win["state"] == "potentially_unfamiliar").sum()),
            "anomalous_windows": int(win["anomaly_flag"].sum()),
            "states": win["state"].value_counts().to_dict()}
