"""Task-specific training eligibility (label policy lp1.0, see docs/training/LABEL_POLICY.md).

The same window can be eligible for one task and not another. Rules live in ``configs/training.yaml``
and in this single module; training code only consumes the resulting statuses.

Statuses: ``positive``, ``negative``, ``partial_positive``, ``weak``, ``uncertain``, ``unannotated``,
``excluded``, ``not_applicable``, ``unknown_eval``, ``unlabeled_exploratory``.
Only ``positive``/``negative`` are used for ordinary supervised training; class labels for multi-class
tasks are returned separately.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

TRAINABLE = ("positive", "negative")


def _common(status: str, split: str) -> str | None:
    if split == "unknown_eval" or status == "unknown_holdout":
        return "unknown_eval"
    if split == "unlabeled" or status == "unlabeled":
        return "unlabeled_exploratory"
    return None


def window_status(row: Mapping[str, Any], task: str, tcfg: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(status, class_label)`` for one window row (Phase 2 manifest / HDF5 meta fields)."""
    status, split = str(row["label_status"]), str(row["split"])
    labels = [x for x in str(row["labels"]).split("|") if x]
    uncertain = str(row["uncertain"]) in ("True", "true", "1") or row["uncertain"] is True
    src = str(row["source_dataset"])
    c = _common(status, split)
    if c:
        return c, ""
    if tcfg.get("supported") is False:
        return "excluded", ""
    if src not in tcfg.get("sources", [src]):
        return "not_applicable", ""
    if task == "srkw_detection":
        pos = tcfg["positive_label"]
        # A confirmed call stays positive even if the window also touches an uncertain ('?') region;
        # the uncertainty flag only blocks use as a NEGATIVE (lp1.0, rule P2).
        if status == "positive" and pos in labels:
            return "positive", pos
        if uncertain and tcfg.get("exclude_uncertain_flag", True):
            return "uncertain", ""
        if status == "partial":
            return ("partial_positive", pos) if tcfg.get("partial_policy") != "exclude" else ("partial_positive", "")
        if status == "negative":
            return "negative", "no_" + pos
        if status == "uncertain":
            return "uncertain", ""
        return "unannotated", ""
    if task == "call_species":
        if status == "positive" and len(labels) == 1 and labels[0] in tcfg["classes"] and not (
                uncertain and tcfg.get("exclude_uncertain_flag", True)):
            # species task: an overlapping uncertain annotation (e.g. humpback 'Whistle', unknown source)
            # could be the other species, so such windows are excluded here.
            return "positive", labels[0]
        if uncertain and tcfg.get("exclude_uncertain_flag", True):
            return "uncertain", ""
        if status == "positive":
            return "excluded", ""          # multi-label window
        if status == "partial":
            return "partial_positive", ""
        if status == "uncertain":
            return "uncertain", ""
        if status == "negative":
            return "not_applicable", ""    # an SRKW-negative is not a call of either species
        return "unannotated", ""
    if task == "vessel_recording":
        return ("weak", "") if status == "weak" else ("not_applicable", "")
    raise KeyError(task)


def window_statuses(meta: Mapping[str, np.ndarray], task: str, tcfg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    n = len(meta["window_id"])
    st = np.empty(n, dtype=object)
    lab = np.empty(n, dtype=object)
    for i in range(n):
        st[i], lab[i] = window_status({k: meta[k][i] for k in ("label_status", "split", "labels", "uncertain",
                                                               "source_dataset")}, task, tcfg)
    return st, lab


def recording_table(meta: Mapping[str, np.ndarray], tcfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Recording-level eligibility for ``vessel_recording`` (bags of windows)."""
    out = []
    rec = meta["recording_id"]
    for r in np.unique(rec):
        sel = np.where(rec == r)[0]
        statuses = set(meta["label_status"][sel])
        split = meta["split"][sel[0]]
        src = meta["source_dataset"][sel[0]]
        if split in ("unknown_eval", "unlabeled"):
            status, label = ("unknown_eval" if split == "unknown_eval" else "unlabeled_exploratory"), ""
        elif "weak" in statuses:
            status, label = "positive", "vessel"           # recording-level (bag) positive, no window labels
        elif src in tcfg["negative_sources"]:
            status, label = "negative", "other"            # weak negative: vessel absence not verified
        else:
            status, label = "excluded", ""
        out.append({"recording_id": str(r), "split": str(split), "group_id": str(meta["group_id"][sel[0]]),
                    "source_dataset": str(src), "status": status, "label": label, "n_windows": int(len(sel)),
                    "negative_reliability": "weak (vessel absence unverified)" if label == "other" else ""})
    return out
