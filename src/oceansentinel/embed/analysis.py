"""Representation-quality analysis of frozen embeddings (train + val only; test never read).

Label policy (docs/PHASE3_REPORT.md):
* Window tasks use only ``positive`` windows with exactly one label and Pod.Cast ``negative`` windows
  (Pod.Cast states unlabelled time is negative). ``partial``, ``uncertain``, ``unannotated`` (humpback
  gaps), ``weak`` (vessels), unknown-holdout and unlabelled windows are excluded, as is any window
  with the ``uncertain`` flag.
* Vessels are compared only at recording level: window embeddings are mean-pooled per recording.
* Evaluation is group-aware: GroupKFold over Phase 1 recording groups on train+val, plus the fixed
  train->val split. 95 % intervals come from a bootstrap over groups of the out-of-fold predictions.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, silhouette_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

from oceansentinel.embed.store import EmbeddingStore

DEV = ("train", "val")


def load(emb_dir: Path, splits=DEV) -> dict[str, Any]:
    """Concatenate per-split stores. Returns layers (float32) and metadata arrays."""
    layers: dict[str, list[np.ndarray]] = defaultdict(list)
    meta: dict[str, list[np.ndarray]] = defaultdict(list)
    attrs = {}
    for s in splits:
        p = emb_dir / f"{s}.h5"
        if not p.exists():
            continue
        with EmbeddingStore(p, "r") as st:
            b = st.read()
            attrs = b.attrs
            layers[b.attrs["primary_layer"]].append(b.embeddings.astype(np.float32))
            for k, v in (b.layers or {}).items():
                layers[k].append(v.astype(np.float32))
            meta["recording_id"].append(b.recording_id)
            for k, v in (b.meta or {}).items():
                meta[k].append(v)
    return {"layers": {k: np.concatenate(v) for k, v in layers.items()},
            "meta": {k: np.concatenate(v) for k, v in meta.items()}, "attrs": attrs}


def window_task(d: dict[str, Any], podcast_only: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indices, labels and groups for the window-level call task."""
    m = d["meta"]
    status, labels, unc, src = m["label_status"], m["labels"], m["uncertain"].astype(bool), m["source_dataset"]
    y = np.full(len(status), "", dtype=object)
    pos = (status == "positive") & np.array(["|" not in str(x) for x in labels]) & ~unc
    y[pos] = labels[pos]
    neg = (status == "negative") & ~unc & (src == "orcasound_podcast")
    y[neg] = "srkw_negative"
    keep = y != ""
    if podcast_only:
        keep &= src == "orcasound_podcast"
    idx = np.where(keep)[0]
    return idx, y[idx].astype(str), m["group_id"][idx].astype(str)


def recording_task(d: dict[str, Any], layer: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Mean-pooled recording embeddings: vessel (weak, recording-level) vs other supervised recordings."""
    m = d["meta"]
    X = d["layers"][layer]
    rec = m["recording_id"]
    out_x, out_y, out_g, ids = [], [], [], []
    for r in np.unique(rec):
        sel = rec == r
        status = set(m["label_status"][sel])
        if "weak" in status:
            y = "vessel"
        elif status & {"positive", "negative"}:
            y = "non_vessel"
        else:
            continue
        out_x.append(X[sel].mean(0))
        out_y.append(y)
        out_g.append(m["group_id"][sel][0])
        ids.append(str(r))
    return np.array(out_x), np.array(out_y), np.array(out_g), ids


def _probe(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def _ece(prob: np.ndarray, y_idx: np.ndarray, bins: int = 10) -> float:
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        s = (conf > a) & (conf <= b)
        if s.any():
            e += s.mean() * abs((pred[s] == y_idx[s]).mean() - conf[s].mean())
    return float(e)


def metrics(y: np.ndarray, prob: np.ndarray, classes: list[str]) -> dict[str, Any]:
    pred = np.array(classes)[prob.argmax(1)]
    yi = np.array([classes.index(c) for c in y])
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    out: dict[str, Any] = {
        "macro_f1": float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                          "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(classes)},
        "confusion": confusion_matrix(y, pred, labels=classes).tolist(),
        "ece": round(_ece(prob, yi), 4),
        "brier": round(float(np.mean(np.sum((prob - np.eye(len(classes))[yi]) ** 2, axis=1))), 4),
    }
    yb = label_binarize(y, classes=classes)
    if len(classes) == 2:
        yb = np.hstack([1 - yb, yb])
    out["pr_auc"] = {c: round(float(average_precision_score(yb[:, i], prob[:, i])), 4)
                     for i, c in enumerate(classes) if yb[:, i].any()}
    return out


def group_bootstrap(y, prob, groups, classes, n: int = 1000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    by = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        idx = np.concatenate([by[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        pred = np.array(classes)[prob[idx].argmax(1)]
        vals.append(f1_score(y[idx], pred, labels=classes, average="macro", zero_division=0))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def evaluate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, splits: np.ndarray,
             Cs=(0.01, 0.1, 1.0), folds: int = 5, seed: int = 0) -> dict[str, Any]:
    classes = sorted(set(y))
    k = min(folds, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=k)
    best = None
    per_c = {}
    for C in Cs:
        oof = np.zeros((len(y), len(classes)))
        fold_f1 = []
        for tr, te in gkf.split(X, y, groups):
            if len(set(y[tr])) < len(classes):
                continue    # a fold lacking a class cannot train a full probe
            mdl = _probe(C).fit(X[tr], y[tr])
            pr = mdl.predict_proba(X[te])
            oof[te] = pr
            fold_f1.append(f1_score(y[te], np.array(mdl.classes_)[pr.argmax(1)], labels=classes, average="macro",
                                    zero_division=0))
        per_c[C] = {"fold_macro_f1_mean": float(np.mean(fold_f1)) if fold_f1 else float("nan"),
                    "fold_macro_f1_std": float(np.std(fold_f1)) if fold_f1 else float("nan"),
                    "folds_used": len(fold_f1)}
        if best is None or per_c[C]["fold_macro_f1_mean"] > per_c[best[0]]["fold_macro_f1_mean"]:
            best = (C, oof.copy())
    C, oof = best  # type: ignore[misc]
    covered = oof.sum(1) > 0
    res: dict[str, Any] = {"classes": classes, "n": int(len(y)), "groups": int(len(np.unique(groups))),
                           "C_grid": per_c, "C_selected": C}
    res["group_cv"] = metrics(y[covered], oof[covered], classes)
    res["group_cv"]["macro_f1_95ci"] = group_bootstrap(y[covered], oof[covered], groups[covered], classes)
    tr, va = splits == "train", splits == "val"
    if len(set(y[tr])) == len(classes) and va.any():
        mdl = _probe(C).fit(X[tr], y[tr])
        pv = np.zeros((va.sum(), len(classes)))
        pv[:, [classes.index(c) for c in mdl.classes_]] = mdl.predict_proba(X[va])
        res["train_to_val"] = metrics(y[va], pv, classes)
        res["train_to_val"]["val_groups"] = int(len(np.unique(groups[va])))
    return res


def separability(X: np.ndarray, y: np.ndarray, seed: int = 0, max_n: int = 4000) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(max_n, len(y)), replace=False)
    Xs, ys = X[idx], y[idx]
    Z = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-6)
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    classes = sorted(set(ys))
    cent = {c: Zn[ys == c].mean(0) for c in classes}
    within = {c: float(np.mean(Zn[ys == c] @ Zn[ys == c].T)) for c in classes}
    between = {f"{a}|{b}": float(np.mean(Zn[ys == a] @ Zn[ys == b].T)) for i, a in enumerate(classes)
               for b in classes[i + 1:]}
    cdist = {f"{a}|{b}": round(float(1 - cent[a] @ cent[b] / (np.linalg.norm(cent[a]) * np.linalg.norm(cent[b]))), 4)
             for i, a in enumerate(classes) for b in classes[i + 1:]}
    return {"silhouette_cosine": round(float(silhouette_score(Z, ys, metric="cosine")), 4),
            "mean_within_class_cosine": {k: round(v, 4) for k, v in within.items()},
            "mean_between_class_cosine": {k: round(v, 4) for k, v in between.items()},
            "centroid_cosine_distance": cdist, "n": int(len(ys))}


def projections(X: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    pca = PCA(n_components=50, random_state=seed).fit(Z)
    P = pca.transform(Z)
    out = {"pca": P[:, :2], "pca_var": pca.explained_variance_ratio_[:2]}
    try:
        import umap

        out["umap"] = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(P)
    except Exception as exc:  # documented as "not practical" if it fails
        out["umap_error"] = repr(exc)
    return out
