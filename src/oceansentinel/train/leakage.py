"""Recording/session identity leakage analysis on development data (train + val only)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oceansentinel.train.baselines import best_threshold, grouped_folds


def similarity_by_relation(X: np.ndarray, rec: np.ndarray, grp: np.ndarray, day: np.ndarray, mask: np.ndarray,
                           max_n: int = 2500, seed: int = 0) -> dict[str, Any]:
    """Mean cosine similarity (standardised embeddings) of window pairs by how they are related."""
    idx = np.where(mask)[0]
    rng = np.random.default_rng(seed)
    if len(idx) > max_n:
        idx = rng.choice(idx, max_n, replace=False)
    Z = X[idx]
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    S = Z @ Z.T
    r, g, d = rec[idx], grp[idx], day[idx]
    same_r = r[:, None] == r[None, :]
    same_g = g[:, None] == g[None, :]
    same_d = d[:, None] == d[None, :]
    off = ~np.eye(len(idx), dtype=bool)
    rel = {"same_recording": same_r & off, "same_group_other_recording": same_g & ~same_r,
           "other_group_same_day": ~same_g & same_d, "other_day": ~same_d}
    return {k: {"mean_cosine": round(float(S[m].mean()), 4), "pairs": int(m.sum())} if m.any() else
            {"mean_cosine": None, "pairs": 0} for k, m in rel.items()} | {"windows": int(len(idx))}


def recording_identity_probe(X: np.ndarray, rec: np.ndarray, seed: int = 0) -> dict[str, Any]:
    """How well can a linear probe tell *which recording* a window comes from (random window split)?"""
    keep = np.isin(rec, [r for r in np.unique(rec) if (rec == r).sum() >= 10])
    Xk, rk = X[keep], rec[keep]
    rng = np.random.default_rng(seed)
    te = np.zeros(len(rk), bool)
    for r in np.unique(rk):
        ii = np.where(rk == r)[0]
        te[rng.choice(ii, size=max(1, len(ii) // 5), replace=False)] = True
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(Xk[~te], rk[~te])
    acc = float((m.predict(Xk[te]) == rk[te]).mean())
    return {"recordings": int(len(np.unique(rk))), "windows": int(len(rk)), "accuracy": round(acc, 4),
            "chance": round(1 / len(np.unique(rk)), 4)}


def random_vs_grouped(X: np.ndarray, y_bin: np.ndarray, groups: np.ndarray, k: int = 5, seed: int = 0,
                      C: float = 0.1) -> dict[str, Any]:
    """Same model, same data: window-random CV vs recording-group CV (the leakage gap)."""
    def run(folds):
        oof = np.full(len(y_bin), np.nan)
        for tr, te in folds:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
            oof[te] = m.fit(X[tr], y_bin[tr]).predict_proba(X[te])[:, 1]
        t, _ = best_threshold(y_bin, oof)
        return {"pr_auc": round(float(average_precision_score(y_bin, oof)), 4),
                "macro_f1": round(float(f1_score(y_bin, oof >= t, average="macro")), 4)}

    rnd = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y_bin))
    grp = grouped_folds(y_bin, groups, k, seed)
    a, b = run(rnd), run(grp)
    return {"random_window_cv": a, "grouped_cv": b,
            "inflation_pr_auc": round(a["pr_auc"] - b["pr_auc"], 4),
            "inflation_macro_f1": round(a["macro_f1"] - b["macro_f1"], 4)}
