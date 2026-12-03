"""Window manifests with annotation alignment, label status and uncertainty propagation.

Label assignment per window (documented in docs/preprocessing/PHASE2.md):

* ``positive``: overlaps a usable event of a supervised class by >= min(``min_event_overlap_s``,
  event duration). Overlap seconds, event coverage and window coverage are recorded, so partial
  overlaps can be re-thresholded later without regenerating windows.
* ``partial``: overlaps a usable event, but less than the threshold (ambiguous; not a negative).
* ``uncertain``: overlaps an uncertain/excluded annotation and has no positive label.
* ``negative``: no overlap with any annotation, in a recording whose ``annotation_scope`` is listed as
  exhaustive (Pod.Cast states that unlabelled time is negative). Elsewhere such windows are
  ``unannotated`` (e.g. gaps between humpback selections: exhaustiveness not stated by the source).
* ``weak``: recording-level label (vessel passages); ``bag_id`` = recording for multiple-instance learning.
* ``unknown_holdout`` / ``unlabeled``: sperm-whale and MBARI windows; never supervised.

Every window carries its parent's ``split`` and ``group_id`` unchanged.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from oceansentinel.data.manifest import Annotation, Recording
from oceansentinel.data.taxonomy import Taxonomy
from oceansentinel.data.windows import window_starts

WINDOW_COLUMNS = [
    "window_id", "recording_id", "source_dataset", "file_path", "window_config", "backbones", "start_s", "end_s",
    "duration_s", "padded_s", "source_sample_rate", "channel_method", "preprocess_version", "split", "group_id",
    "label_status", "labels", "original_labels", "max_overlap_s", "event_coverage", "window_coverage",
    "n_events", "annotation_confidence", "uncertain", "bag_id", "qc_status", "qc_reasons", "rms_dbfs",
    "peak_dbfs", "clip_ratio", "silence_ratio",
]


def window_rows(rec: Recording, anns: Iterable[Annotation], cfg_name: str, wcfg: Mapping[str, Any],
                taxonomy: Taxonomy, *, min_overlap_s: float, exhaustive_scopes: set[str], channel_method: str,
                version: str, qc_fn=None) -> list[dict[str, Any]]:
    """Rows for every window of ``rec`` under window config ``wcfg`` (``window_s``, ``hop_s``)."""
    if rec.duration_seconds is None or rec.duration_seconds <= 0:
        return []
    win, hop = float(wcfg["window_s"]), float(wcfg["hop_s"])
    anns = list(anns)
    usable = [a for a in anns if a.mapped_label and not a.exclusion_reason]
    events = [a for a in usable if a.start_s is not None and taxonomy.role(a.mapped_label) == "supervised"]
    doubtful = [a for a in anns if (a.exclusion_reason or a.confidence == "human_uncertain")
                and a.start_s is not None and a.end_s is not None and a.end_s > a.start_s]
    rec_level = [a for a in usable if a.start_s is None]
    roles = {taxonomy.role(a.mapped_label) for a in rec_level}
    rows = []
    for i, s in enumerate(window_starts(rec.duration_seconds, win, hop)):
        e = min(s + win, rec.duration_seconds)
        labels, origs, confs = set(), set(), set()
        max_ov, ev_cov, n_ev, partial = 0.0, 0.0, 0, False
        for a in events:
            ov = min(e, a.end_s) - max(s, a.start_s)  # type: ignore[operator, type-var]
            if ov <= 0:
                continue
            dur = a.end_s - a.start_s  # type: ignore[operator]
            n_ev += 1
            max_ov = max(max_ov, ov)
            ev_cov = max(ev_cov, ov / dur if dur > 0 else 1.0)
            if ov >= min(min_overlap_s, dur) - 1e-9:
                labels.add(a.mapped_label)
                origs.add(a.original_label)
                confs.add(a.confidence)
            else:
                partial = True
        unsure = any(min(e, a.end_s) - max(s, a.start_s) > 0 for a in doubtful)  # type: ignore[operator, type-var]
        if labels:
            status = "positive"
        elif partial:
            status = "partial"
        elif unsure:
            status = "uncertain"
        elif "unknown_holdout" in roles:
            status = "unknown_holdout"
        elif "unlabeled" in roles:
            status = "unlabeled"
        elif "supervised" in roles:
            status = "weak"
        elif rec.annotation_scope in exhaustive_scopes:
            status = "negative"
        else:
            status = "unannotated"
        if status in ("weak", "unknown_holdout", "unlabeled"):
            labels = {a.mapped_label for a in rec_level}  # type: ignore[misc]
            origs = {a.original_label for a in rec_level}
            confs = {a.confidence for a in rec_level}
        row = {
            "window_id": f"{rec.recording_id}@{cfg_name}#{i:05d}", "recording_id": rec.recording_id,
            "source_dataset": rec.source_dataset, "file_path": rec.file_path, "window_config": cfg_name,
            "backbones": "|".join(wcfg.get("backbones", [])), "start_s": round(s, 4), "end_s": round(e, 4),
            "duration_s": round(e - s, 4), "padded_s": round(max(0.0, win - (e - s)), 4),
            "source_sample_rate": rec.sample_rate, "channel_method": channel_method, "preprocess_version": version,
            "split": rec.split, "group_id": rec.group_id, "label_status": status,
            "labels": "|".join(sorted(labels)), "original_labels": "|".join(sorted(origs)),
            "max_overlap_s": round(max_ov, 4), "event_coverage": round(ev_cov, 4),
            "window_coverage": round(max_ov / (e - s), 4) if e > s else 0.0, "n_events": n_ev,
            "annotation_confidence": "|".join(sorted(confs)), "uncertain": unsure,
            "bag_id": rec.recording_id if status == "weak" else "",
        }
        if qc_fn is not None:
            q = qc_fn(s, e)
            row.update(qc_status=q["qc_status"], qc_reasons=q["qc_reasons"], rms_dbfs=q.get("rms_dbfs"),
                       peak_dbfs=q.get("peak_dbfs"), clip_ratio=q.get("clip_ratio"),
                       silence_ratio=q.get("silence_ratio"))
            if unsure and q["qc_status"] == "valid":
                row["qc_status"] = "uncertain"
        rows.append(row)
    return rows
