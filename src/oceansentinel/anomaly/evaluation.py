"""Anomaly metrics and threshold policies. Only labelled, verified evaluation sets get precision / recall;
exploratory data (MBARI, sperm whale, unannotated gaps) only gets descriptive statistics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc(s_normal: np.ndarray, s_anom: np.ndarray) -> float | None:
    if len(s_normal) == 0 or len(s_anom) == 0:
        return None
    y = np.r_[np.zeros(len(s_normal)), np.ones(len(s_anom))]
    return float(roc_auc_score(y, np.r_[s_normal, s_anom]))


def binary_metrics(s_normal: np.ndarray, s_anom: np.ndarray, threshold: float | None = None,
                   top_k: Sequence[int] = (10, 50)) -> dict[str, Any]:
    """Anomaly = positive class. Threshold-free: AUROC, AUPRC (prevalence-dependent: reported with the
    prevalence), precision@k. At ``threshold`` (score >= thr flagged): precision, recall (= detection rate),
    F1, FPR."""
    s_normal, s_anom = np.asarray(s_normal, float), np.asarray(s_anom, float)
    out: dict[str, Any] = {"n_normal": len(s_normal), "n_anomalous": len(s_anom)}
    if len(s_normal) and len(s_anom):
        y = np.r_[np.zeros(len(s_normal)), np.ones(len(s_anom))]
        s = np.r_[s_normal, s_anom]
        out["auroc"] = float(roc_auc_score(y, s))
        out["auprc"] = float(average_precision_score(y, s))
        out["prevalence"] = float(y.mean())
        order = np.argsort(-s, kind="stable")
        for k in top_k:
            if k <= len(s):
                out[f"precision_at_{k}"] = float(y[order[:k]].mean())
    if threshold is not None:
        tp, fp = int((s_anom >= threshold).sum()), int((s_normal >= threshold).sum())
        fn = len(s_anom) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / len(s_anom) if len(s_anom) else 0.0
        out.update(threshold=float(threshold), tp=tp, fp=fp, fn=fn, precision=p, recall=r, detection_rate=r,
                   f1=2 * p * r / (p + r) if p + r else 0.0,
                   fpr=fp / len(s_normal) if len(s_normal) else None)
    return out


def group_bootstrap_auroc(s_normal, g_normal, s_anom, g_anom, n: int = 1000, seed: int = 0) -> dict[str, Any]:
    """95 % interval of AUROC resampling recording groups (normal and anomalous groups resampled jointly
    from the union of groups). Replicates lacking either class are skipped and counted."""
    s_normal, s_anom = np.asarray(s_normal, float), np.asarray(s_anom, float)
    g_normal, g_anom = np.asarray(g_normal, object), np.asarray(g_anom, object)
    groups = np.array(sorted(set(g_normal) | set(g_anom)), dtype=object)
    rng = np.random.default_rng(seed)
    idx_n = {g: np.where(g_normal == g)[0] for g in groups}
    idx_a = {g: np.where(g_anom == g)[0] for g in groups}
    vals, skipped = [], 0
    for _ in range(n):
        pick = rng.choice(groups, len(groups), replace=True)
        a = np.concatenate([s_normal[idx_n[g]] for g in pick])
        b = np.concatenate([s_anom[idx_a[g]] for g in pick])
        if len(a) == 0 or len(b) == 0:
            skipped += 1
            continue
        vals.append(auroc(a, b))
    if not vals:
        return {"ci95": None, "replicates": 0, "skipped": skipped, "groups": len(groups)}
    return {"ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "std": float(np.std(vals)),
            "replicates": len(vals), "skipped": skipped, "groups": len(groups)}


# ----------------------------------------------------------------------------- thresholds

def percentile_threshold(scores: np.ndarray, q: float) -> float:
    """Score at percentile ``q`` (e.g. 97.5) of a *normal* reference score set."""
    scores = np.asarray(scores, float)
    if scores.size == 0 or not 0 < q < 100:
        raise ValueError("need scores and 0 < q < 100")
    return float(np.percentile(scores, q))


def robust_threshold(scores: np.ndarray, z: float = 3.0) -> float:
    """median + z * 1.4826 * MAD of normal scores (robust to a few unlabelled events in the normal set)."""
    s = np.asarray(scores, float)
    med = np.median(s)
    return float(med + z * 1.4826 * np.median(np.abs(s - med)))


def threshold_by_group(scores: np.ndarray, groups: np.ndarray, q: float) -> dict[str, Any]:
    """Per-group percentile thresholds and the FPR each group would see at the pooled threshold."""
    scores, groups = np.asarray(scores, float), np.asarray(groups, object)
    pooled = percentile_threshold(scores, q)
    per = {}
    for g in sorted(set(groups)):
        s = scores[groups == g]
        per[str(g)] = {"n": int(len(s)), "threshold": float(np.percentile(s, q)), "fpr_at_pooled": float((s >= pooled).mean())}
    th = [v["threshold"] for v in per.values()]
    return {"pooled": pooled, "per_group": per, "range": [float(min(th)), float(max(th))],
            "fpr_at_pooled_range": [min(v["fpr_at_pooled"] for v in per.values()), max(v["fpr_at_pooled"] for v in per.values())]}


def describe(scores: np.ndarray, threshold: float | None = None) -> dict[str, Any]:
    """Descriptive statistics for unlabelled / exploratory score sets (no accuracy claims)."""
    s = np.asarray(scores, float)
    if s.size == 0:
        return {"n": 0}
    out = {"n": int(s.size), "mean": float(s.mean()), "median": float(np.median(s)),
           "p05": float(np.percentile(s, 5)), "p95": float(np.percentile(s, 95)), "max": float(s.max())}
    if threshold is not None:
        out["flagged"] = int((s >= threshold).sum())
        out["flagged_rate"] = float((s >= threshold).mean())
    return out


def macro(values: Mapping[str, float | None]) -> float | None:
    v = [x for x in values.values() if x is not None]
    return float(np.mean(v)) if v else None
