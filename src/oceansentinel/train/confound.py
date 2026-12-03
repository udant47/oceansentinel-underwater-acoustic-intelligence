"""Recording/day confound diagnostics (never used as classifier features in deployed models)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def recording_centered(X: np.ndarray, recording: np.ndarray) -> np.ndarray:
    """Subtract each recording's mean embedding (computed from all of that recording's windows, no labels).
    Removes the per-recording offset that makes recordings identifiable."""
    out = X.astype(np.float64).copy()
    for r in np.unique(recording):
        sel = recording == r
        out[sel] -= out[sel].mean(0)
    return out.astype(np.float32)


def metadata_features(rows: list[Mapping[str, Any]]) -> tuple[np.ndarray, list[str]]:
    """One-hot day + archive + channel method + source rate: recording-chain metadata only."""
    keys = ["day", "archive", "channel_method", "source_sample_rate"]
    vocab = {k: sorted({str(r[k]) for r in rows}) for k in keys}
    names = [f"{k}={v}" for k in keys for v in vocab[k]]
    X = np.zeros((len(rows), len(names)), np.float32)
    for i, r in enumerate(rows):
        for k in keys:
            X[i, names.index(f"{k}={r[k]}")] = 1.0
    return X, names


def score_variance_by_recording(scores: np.ndarray, y: np.ndarray, recording: np.ndarray) -> dict[str, float]:
    """Within each class: share of OOF-score variance explained by recording identity (eta squared)."""
    out = {}
    for c in (0, 1):
        sel = (y == c) & np.isfinite(scores)
        s, r = scores[sel], recording[sel]
        if sel.sum() < 3:
            continue
        tot = ((s - s.mean()) ** 2).sum()
        between = sum((r == g).sum() * (s[r == g].mean() - s.mean()) ** 2 for g in np.unique(r))
        out[f"class_{c}_eta2"] = round(float(between / tot), 4) if tot > 0 else 0.0
        out[f"class_{c}_recordings"] = int(len(np.unique(r)))
    return out


def label_prevalence_by(y: np.ndarray, key: np.ndarray) -> dict[str, Any]:
    return {str(k): {"windows": int((key == k).sum()), "positive_rate": round(float(y[key == k].mean()), 3)}
            for k in np.unique(key)}
