"""Baseline (reference distribution) construction for anomaly detection.

Only *training-split* windows can enter a baseline (``TestSetAccessError`` / ``ValueError`` otherwise).
Every rule is explicit and documented in docs/anomaly/PROTOCOL.md:

* ``podcast_background``: Pod.Cast windows with status ``negative`` and no uncertain flag. These are
  verified only as *SRKW-call-free* (Pod.Cast states unlabelled time is SRKW-negative); they may contain
  other sounds (vessels, other biology, artefacts). Recording chain: 20 kHz, 2017/2019.
* ``extended_background``: podcast_background + humpback-recording ``unannotated`` windows (gaps between
  Raven selections, no uncertain flag). The gaps are NOT verified as call-free (annotation not stated to be
  exhaustive); they add the 44.1 kHz humpback recording chain to the baseline.
* ``site_all``: every training window of the labelled site that is usable at all (positive, negative,
  unannotated, weak), i.e. the site's acoustic "typical content" including SRKW calls, humpback calls and
  vessel passages. Partial / uncertain windows are excluded.

Robust variant: drop the ``trim_frac`` most isolated reference windows by leave-one-out kNN distance
(rule fixed before validation scoring; never chosen per method).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from oceansentinel.train.data import TestSetAccessError

BASELINES = ("podcast_background", "extended_background", "site_all")


def _bool(a) -> np.ndarray:
    a = np.asarray(a)
    return a.astype(bool) if a.dtype != object else np.array([str(x) == "True" for x in a])


def reference_mask(meta: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """Boolean mask of rows eligible for baseline ``name``. Raises if any non-train row is present."""
    split = np.asarray(meta["split"], dtype=object)
    if np.any(split == "test"):
        raise TestSetAccessError("test windows must never be offered for baseline construction")
    src, st = np.asarray(meta["source_dataset"], object), np.asarray(meta["label_status"], object)
    unc = _bool(meta["uncertain"])
    train = split == "train"
    pod_bg = (src == "orcasound_podcast") & (st == "negative") & ~unc
    if name == "podcast_background":
        m = pod_bg
    elif name == "extended_background":
        m = pod_bg | ((src == "orcasound_humpback") & (st == "unannotated") & ~unc)
    elif name == "site_all":
        m = np.isin(st, ["positive", "negative", "unannotated", "weak"]) & ~unc & np.isin(
            src, ["orcasound_podcast", "orcasound_humpback", "orcasound_vessels"])
    else:
        raise KeyError(f"unknown baseline {name!r}; choose from {BASELINES}")
    return m & train


def condition_of(meta: Mapping[str, np.ndarray]) -> np.ndarray:
    """Recording-condition key = source sample rate (recording chain): 20 kHz Pod.Cast, 44.1 kHz humpback /
    vessel / one sperm file, 16 kHz MBARI, 250 kHz Lime Kiln sperm file."""
    return np.array([f"sr{int(float(x))}" for x in meta["source_sample_rate"]], dtype=object)


def robust_trim(X: np.ndarray, frac: float, k: int = 5) -> np.ndarray:
    """Keep-mask removing the ``frac`` reference rows with the largest leave-one-out k-NN cosine distance."""
    from oceansentinel.anomaly.detectors import KNNAnomaly

    if not 0 <= frac < 0.5:
        raise ValueError("trim fraction must be in [0, 0.5)")
    if frac == 0:
        return np.ones(len(X), bool)
    s = KNNAnomaly(k=k, metric="cosine", agg="mean").fit(X).score(X, exclude_self=True)
    return s <= np.quantile(s, 1 - frac)


def composition(meta: Mapping[str, np.ndarray], mask: np.ndarray, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Who is in a baseline: windows per source / status / recording / group / day."""
    from collections import Counter

    m = {k: np.asarray(v)[mask] for k, v in meta.items() if hasattr(v, "__len__") and len(v) == len(mask)}
    out = {"windows": int(mask.sum()), "recordings": len(set(m["recording_id"])), "groups": len(set(m["group_id"])),
           "by_source_status": {f"{a}:{b}": c for (a, b), c in Counter(zip(m["source_dataset"], m["label_status"])).items()},
           "by_condition": dict(Counter(condition_of(m)))}
    if extra:
        out.update(extra)
    return out
