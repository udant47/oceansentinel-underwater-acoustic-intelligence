"""Ground-truth events, one-to-one IoU matching and event-level metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

Interval = tuple[float, float]


def iou(a: Interval, b: Interval) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def merge_into_bouts(calls: Sequence[Interval], gap_s: float) -> list[Interval]:
    """Merge annotated calls whose silent gap is < ``gap_s`` (overlapping calls always merge)."""
    out: list[list[float]] = []
    for s, e in sorted(calls):
        if out and s - out[-1][1] < gap_s:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def match(pred: Sequence[Interval], gt: Sequence[Interval], threshold: float) -> list[tuple[int, int, float]]:
    """Optimal one-to-one assignment maximising total IoU; pairs below ``threshold`` are discarded."""
    if not pred or not gt:
        return []
    M = np.array([[iou(p, g) for g in gt] for p in pred])
    r, c = linear_sum_assignment(-M)
    return [(int(i), int(j), float(M[i, j])) for i, j in zip(r, c) if M[i, j] >= threshold and M[i, j] > 0]


def evaluate(pred_by_rec: Mapping[str, list[Interval]], gt_by_rec: Mapping[str, list[Interval]],
             hours_by_rec: Mapping[str, float], threshold: float,
             ignore_by_rec: Mapping[str, list[Interval]] | None = None, ignore_frac: float = 0.5) -> dict[str, Any]:
    """Micro and macro event metrics over the recordings in ``hours_by_rec`` (the evaluated, annotated set)."""
    ignore_by_rec = ignore_by_rec or {}
    tp = fp = fn = ignored = 0
    onset, offset, ious, dur_err = [], [], [], []
    per_rec = {}
    for rid in hours_by_rec:
        pred = list(pred_by_rec.get(rid, []))
        gt = list(gt_by_rec.get(rid, []))
        m = match(pred, gt, threshold)
        mp = {i for i, _, _ in m}
        unmatched = [k for k in range(len(pred)) if k not in mp]
        ign = [k for k in unmatched if _covered(pred[k], ignore_by_rec.get(rid, [])) >= ignore_frac]
        r_tp, r_fp, r_fn = len(m), len(unmatched) - len(ign), len(gt) - len(m)
        tp, fp, fn, ignored = tp + r_tp, fp + r_fp, fn + r_fn, ignored + len(ign)
        for i, j, v in m:
            onset.append(pred[i][0] - gt[j][0])
            offset.append(pred[i][1] - gt[j][1])
            dur_err.append((pred[i][1] - pred[i][0]) - (gt[j][1] - gt[j][0]))
            ious.append(v)
        p_ = r_tp / (r_tp + r_fp) if r_tp + r_fp else None
        rr = r_tp / (r_tp + r_fn) if r_tp + r_fn else None
        per_rec[rid] = {"tp": r_tp, "fp": r_fp, "fn": r_fn, "ignored": len(ign), "precision": p_, "recall": rr,
                        "f1": (2 * p_ * rr / (p_ + rr)) if p_ and rr else (0.0 if (p_ is not None and rr is not None) else None)}
    hours = float(sum(hours_by_rec.values()))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1s = [v["f1"] for v in per_rec.values() if v["f1"] is not None]
    abs_on, abs_off = np.abs(onset), np.abs(offset)
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "ignored_on_uncertain": ignored,
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "macro_f1_recordings": float(np.mean(f1s)) if f1s else None, "recordings_in_macro": len(f1s),
            "fp_per_hour": fp / hours if hours else None, "hours": hours,
            "onset_error_mean_s": float(np.mean(onset)) if onset else None,
            "onset_abs_error_median_s": float(np.median(abs_on)) if onset else None,
            "offset_error_mean_s": float(np.mean(offset)) if offset else None,
            "offset_abs_error_median_s": float(np.median(abs_off)) if offset else None,
            "mean_iou": float(np.mean(ious)) if ious else None,
            "duration_error_mean_s": float(np.mean(dur_err)) if dur_err else None,
            "per_recording": per_rec, "_onset": onset, "_offset": offset, "_iou": ious}


def _covered(iv: Interval, regions: Iterable[Interval]) -> float:
    d = iv[1] - iv[0]
    if d <= 0:
        return 0.0
    cov = sum(max(0.0, min(iv[1], b) - max(iv[0], a)) for a, b in regions)
    return min(1.0, cov / d)


def group_rollup(per_rec: Mapping[str, Mapping[str, Any]], group_of: Mapping[str, str]) -> dict[str, dict[str, int]]:
    g: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for rid, v in per_rec.items():
        for k in ("tp", "fp", "fn"):
            g[group_of[rid]][k] += v[k]
    return dict(g)
