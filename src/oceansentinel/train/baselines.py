"""Frozen-embedding baselines: classifiers, grouped CV, thresholds, metrics and group bootstrap.

All fitting uses development data only. Grouped folds come from ``StratifiedGroupKFold`` over Phase 1
recording groups, so correlated windows of one recording/session never straddle train and held-out
folds. Uncertainty is a bootstrap over *groups* (never over individual windows).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight


# ----------------------------------------------------------------------------- models

class TorchMLP:
    """Small MLP (1 hidden layer) with dropout, weight decay, class-weighted loss and early stopping on a
    *group-held-out* inner validation split (never a random window split)."""

    def __init__(self, hidden: int = 64, dropout: float = 0.3, weight_decay: float = 1e-3, lr: float = 1e-3,
                 max_epochs: int = 200, patience: int = 15, batch_size: int = 128, class_weight: str = "balanced",
                 seed: int = 0) -> None:
        self.p = dict(hidden=hidden, dropout=dropout, weight_decay=weight_decay, lr=lr, max_epochs=max_epochs,
                      patience=patience, batch_size=batch_size, class_weight=class_weight, seed=seed)
        self.history: list[float] = []
        self.best_epoch = -1

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> "TorchMLP":
        import torch
        import torch.nn as nn

        p = self.p
        torch.manual_seed(p["seed"])
        rng = np.random.default_rng(p["seed"])
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X).astype(np.float32)
        # inner early-stopping split by group (~20 % of groups, at least one)
        if groups is not None and len(np.unique(groups)) >= 3:
            ug = np.unique(groups)
            hold = rng.choice(ug, size=max(1, len(ug) // 5), replace=False)
            va = np.isin(groups, hold)
            if len(np.unique(yi[~va])) < len(self.classes_) or len(np.unique(yi[va])) < 2:
                va = np.zeros(len(y), bool)
        else:
            va = np.zeros(len(y), bool)
        w = compute_class_weight("balanced", classes=np.arange(len(self.classes_)), y=yi[~va]) \
            if p["class_weight"] == "balanced" else np.ones(len(self.classes_))
        self.net = nn.Sequential(nn.Linear(Z.shape[1], p["hidden"]), nn.ReLU(), nn.Dropout(p["dropout"]),
                                 nn.Linear(p["hidden"], len(self.classes_)))
        opt = torch.optim.AdamW(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
        Xt, yt = torch.from_numpy(Z[~va]), torch.from_numpy(yi[~va])
        Xv, yv = torch.from_numpy(Z[va]), torch.from_numpy(yi[va])
        best, best_state, bad = np.inf, None, 0
        for epoch in range(p["max_epochs"]):
            self.net.train()
            perm = torch.from_numpy(rng.permutation(len(Xt)))
            for b in range(0, len(Xt), p["batch_size"]):
                idx = perm[b:b + p["batch_size"]]
                opt.zero_grad()
                loss_fn(self.net(Xt[idx]), yt[idx]).backward()
                opt.step()
            if va.any():
                self.net.eval()
                with torch.no_grad():
                    v = float(loss_fn(self.net(Xv), yv))
                self.history.append(v)
                if v < best - 1e-4:
                    best, bad, self.best_epoch = v, 0, epoch
                    best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= p["patience"]:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        else:
            self.best_epoch = epoch
        self.epochs_run = epoch + 1
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.net(torch.from_numpy(self.scaler.transform(X).astype(np.float32))), 1).numpy()


class SVMScore:
    """Linear SVM; ``predict_proba`` returns a logistic squashing of the decision value (a ranking score,
    NOT a calibrated probability: calibration metrics are reported as not applicable)."""

    def __init__(self, C: float, class_weight: str | None) -> None:
        self.m = make_pipeline(StandardScaler(), LinearSVC(C=C, class_weight=class_weight, max_iter=20000))

    def fit(self, X, y, groups=None):
        self.m.fit(X, y)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        d = self.m.decision_function(X)
        if d.ndim == 1:
            s = 1 / (1 + np.exp(-d))
            return np.stack([1 - s, s], 1)
        e = np.exp(d - d.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


class LogReg:
    def __init__(self, C: float, class_weight: str | None) -> None:
        self.m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=class_weight, max_iter=5000))

    def fit(self, X, y, groups=None):
        self.m.fit(X, y)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


def model_grid(models_cfg: dict[str, Any], which: tuple[str, ...]) -> list[tuple[str, dict, Callable[[], Any]]]:
    out = []
    if "logreg" in which:
        for C in models_cfg["logreg"]["C"]:
            for cw in models_cfg["logreg"]["class_weight"]:
                w = None if cw == "none" else cw
                out.append(("logreg", {"C": C, "class_weight": cw}, lambda C=C, w=w: LogReg(C, w)))
    if "linear_svm" in which:
        for C in models_cfg["linear_svm"]["C"]:
            for cw in models_cfg["linear_svm"]["class_weight"]:
                out.append(("linear_svm", {"C": C, "class_weight": cw}, lambda C=C, cw=cw: SVMScore(C, cw)))
    if "mlp" in which:
        mc = models_cfg["mlp"]
        for h in mc["hidden"]:
            for wd in mc["weight_decay"]:
                out.append(("mlp", {"hidden": h, "weight_decay": wd, "dropout": mc["dropout"]},
                            lambda h=h, wd=wd: TorchMLP(h, mc["dropout"], wd, mc["lr"], mc["max_epochs"],
                                                         mc["patience"], mc["batch_size"])))
    return out


# ----------------------------------------------------------------------------- folds, metrics, thresholds

def grouped_folds(y: np.ndarray, groups: np.ndarray, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    k = min(k, len(np.unique(groups)))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(y)), y, groups))
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te]), "group leakage in folds"
    return folds


def fold_composition(y, groups, folds) -> list[dict[str, Any]]:
    return [{"heldout_groups": int(len(np.unique(groups[te]))), "heldout_windows": int(len(te)),
             "heldout_classes": {str(c): int((y[te] == c).sum()) for c in np.unique(y)},
             "heldout_groups_by_class": {str(c): int(len(np.unique(groups[te][y[te] == c]))) for c in np.unique(y)}}
            for _, te in folds]


def oof_predict(factory, X, y, groups, folds) -> np.ndarray:
    classes = np.unique(y)
    oof = np.full((len(y), len(classes)), np.nan)
    for tr, te in folds:
        if len(np.unique(y[tr])) < len(classes):
            continue
        m = factory().fit(X[tr], y[tr], groups[tr])
        oof[te] = m.predict_proba(X[te])
    return oof


def best_threshold(y_bin: np.ndarray, score: np.ndarray, grid: int = 101, lo: float = 0.05,
                   hi: float = 0.95) -> tuple[float, float]:
    """Threshold maximising positive-class F1 within [lo, hi] (ties -> closest to 0.5). The range excludes
    extreme thresholds that would chase over-confident out-of-fold scores."""
    best = (-1.0, 0.5)
    for t in np.linspace(lo, hi, grid):
        f = f1_score(y_bin, score >= t, zero_division=0)
        if f > best[0] + 1e-12 or (abs(f - best[0]) <= 1e-12 and abs(t - 0.5) < abs(best[1] - 0.5)):
            best = (f, float(t))
    return best[1], best[0]


def ece(prob_pos: np.ndarray, y_bin: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        s = (prob_pos > a) & (prob_pos <= b) if a > 0 else (prob_pos >= a) & (prob_pos <= b)
        if s.any():
            e += s.mean() * abs(y_bin[s].mean() - prob_pos[s].mean())
    return float(e)


def binary_metrics(y_bin: np.ndarray, score: np.ndarray, threshold: float, calibrated: bool = True) -> dict[str, Any]:
    pred = score >= threshold
    p, r, f, s = precision_recall_fscore_support(y_bin, pred, labels=[0, 1], zero_division=0)
    out = {"threshold": round(float(threshold), 3),
           "macro_f1": float(f1_score(y_bin, pred, average="macro", labels=[0, 1], zero_division=0)),
           "balanced_accuracy": float(balanced_accuracy_score(y_bin, pred)),
           "per_class": {"neg": {"precision": float(p[0]), "recall": float(r[0]), "support": int(s[0])},
                         "pos": {"precision": float(p[1]), "recall": float(r[1]), "support": int(s[1])}},
           "confusion": confusion_matrix(y_bin, pred, labels=[0, 1]).tolist()}
    if len(np.unique(y_bin)) == 2:
        out["pr_auc"] = float(average_precision_score(y_bin, score))
        out["roc_auc"] = float(roc_auc_score(y_bin, score))
    if calibrated:
        out["ece"] = round(ece(score, y_bin), 4)
        out["brier"] = round(float(brier_score_loss(y_bin, score)), 4)
    return out


def group_bootstrap(fn: Callable[[np.ndarray], float], groups: np.ndarray, n: int = 2000, seed: int = 7,
                    strata: np.ndarray | None = None) -> dict[str, Any]:
    """Percentile CI of ``fn(row_indices)`` resampling whole groups (stratified by ``strata`` per group)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rows = {g: np.where(groups == g)[0] for g in ug}
    if strata is not None:
        gs = {g: strata[rows[g][0]] for g in ug}
        pools = [np.array([g for g in ug if gs[g] == s]) for s in sorted(set(gs.values()))]
    else:
        pools = [ug]
    vals = []
    for _ in range(n):
        pick = np.concatenate([rng.choice(pl, size=len(pl), replace=True) for pl in pools if len(pl)])
        idx = np.concatenate([rows[g] for g in pick])
        try:
            vals.append(fn(idx))
        except ValueError:
            continue
    vals = np.array([v for v in vals if np.isfinite(v)])
    if len(vals) < n * 0.5:
        return {"ci95": None, "reason": "too few valid bootstrap replicates", "groups": int(len(ug))}
    return {"ci95": [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
            "std": round(float(vals.std()), 4), "groups": int(len(ug)), "replicates": int(len(vals))}


@dataclass
class TaskData:
    X: np.ndarray
    y: np.ndarray            # class labels (str)
    groups: np.ndarray
    split: np.ndarray
    ids: np.ndarray          # window or recording ids


def safe_ap(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision; raises ValueError when a resample lacks a class (so the bootstrap skips it)."""
    if len(np.unique(y)) < 2:
        raise ValueError("single class")
    return float(average_precision_score(y, s))


def safe_f1(y: np.ndarray, pred: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        raise ValueError("single class")
    return float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0))


MODEL_ORDER = {"logreg": 0, "linear_svm": 1, "mlp": 2}   # simplest first, used to break near-ties
SELECTION_TOLERANCE = 0.005                                # CV PR-AUC within this of the best = a tie


def run_binary_task(td: TaskData, pos_label: str, grid, cv_cfg: dict, boot_cfg: dict,
                    thr_grid: int = 101, default: tuple | None = None) -> dict[str, Any]:
    """Grouped CV on train for selection + threshold; refit on all train; evaluate once on val.

    Selection: highest grouped-CV PR-AUC; among candidates within ``SELECTION_TOLERANCE`` of the best the
    simplest model family wins (logreg < linear SVM < MLP). If no grouped fold contains both classes (a
    class lives in a single recording group), CV-based selection is impossible: the pre-registered
    ``default`` model with threshold 0.5 is used and the result is flagged ``cv_possible = False``.
    """
    tr, va = td.split == "train", td.split == "val"
    ytr = (td.y[tr] == pos_label).astype(int)
    gtr = td.groups[tr]
    folds = grouped_folds(ytr, gtr, cv_cfg["folds"], cv_cfg["seed"])
    res: dict[str, Any] = {"train_windows": int(tr.sum()), "train_groups": int(len(np.unique(gtr))),
                           "val_windows": int(va.sum()), "val_groups": int(len(np.unique(td.groups[va]))),
                           "class_counts_train": {str(c): int((td.y[tr] == c).sum()) for c in np.unique(td.y[tr])},
                           "class_counts_val": {str(c): int((td.y[va] == c).sum()) for c in np.unique(td.y[va])},
                           "train_groups_by_class": {str(c): int(len(np.unique(gtr[ytr == k])))
                                                     for k, c in ((0, "neg"), (1, "pos"))},
                           "fold_composition": fold_composition(ytr, gtr, folds), "candidates": []}
    scored = []
    for name, params, factory in grid:
        t0 = time.perf_counter()
        oof = oof_predict(factory, td.X[tr], ytr, gtr, folds)
        ok = ~np.isnan(oof[:, 0])
        cand: dict[str, Any] = {"model": name, "params": params}
        if ok.sum() == 0 or len(np.unique(ytr[ok])) < 2:
            cand.update(cv=None, reason="no grouped fold could be scored (a class occurs in too few groups)")
            res["candidates"].append(cand)
            continue
        score = oof[ok, 1]
        thr, _ = best_threshold(ytr[ok], score, thr_grid)
        fold_f1, fold_thr = [], []
        for _, te in folds:
            sel = np.isin(np.arange(len(ytr)), te) & ok
            if sel.sum() and len(np.unique(ytr[sel])) == 2:
                fold_f1.append(f1_score(ytr[sel], oof[sel, 1] >= thr, average="macro", zero_division=0))
                fold_thr.append(best_threshold(ytr[sel], oof[sel, 1], thr_grid)[0])
        m = binary_metrics(ytr[ok], score, thr, name != "linear_svm")
        cand.update(cv=m, cv_fold_macro_f1=[round(float(x), 4) for x in fold_f1], cv_fold_best_thresholds=fold_thr,
                    scored_folds=len(fold_f1), fit_s=round(time.perf_counter() - t0, 2))
        res["candidates"].append(cand)
        scored.append((m.get("pr_auc", m["macro_f1"]), name, params, factory, thr, oof, ok))
    if scored:
        top = max(x[0] for x in scored)
        near = sorted([x for x in scored if x[0] >= top - SELECTION_TOLERANCE], key=lambda x: (MODEL_ORDER[x[1]], -x[0]))
        _, name, params, factory, thr, oof, ok = near[0]
        res["selected"] = {"model": name, "params": params, "threshold": thr, "cv_possible": True,
                           "criterion": f"grouped-CV PR-AUC on train; ties within {SELECTION_TOLERANCE} -> simplest "
                                        "model; threshold = max-F1 on out-of-fold scores within [0.05, 0.95]"}
        yok, sok, gok = ytr[ok], oof[ok, 1], gtr[ok]
        res["selected_cv_ci"] = {
            "macro_f1": group_bootstrap(lambda i: safe_f1(yok[i], sok[i] >= thr), gok, boot_cfg["n"], boot_cfg["seed"]),
            "pr_auc": group_bootstrap(lambda i: safe_ap(yok[i], sok[i]), gok, boot_cfg["n"], boot_cfg["seed"])}
        res["_cv_scores"] = (yok, sok, gok)
    else:
        if default is None:
            raise ValueError("no CV-scorable candidate and no default model")
        name, params, factory = default
        thr = 0.5
        res["selected"] = {"model": name, "params": params, "threshold": thr, "cv_possible": False,
                           "criterion": "pre-registered default (grouped CV impossible); threshold fixed at 0.5"}
    if va.any():
        final = factory().fit(td.X[tr], ytr, gtr)
        yv = (td.y[va] == pos_label).astype(int)
        sv = final.predict_proba(td.X[va])[:, 1]
        gv = td.groups[va]
        res["val"] = binary_metrics(yv, sv, thr, name != "linear_svm")
        res["val"]["at_0.5"] = binary_metrics(yv, sv, 0.5, False)["macro_f1"]
        res["val_groups_by_class"] = {str(c): int(len(np.unique(gv[yv == c]))) for c in (0, 1)}
        min_groups = min(res["val_groups_by_class"].values())
        if min_groups < 2:
            why = f"a class has {min_groups} val group(s): a group-level interval is not estimable"
            res["val_ci"] = {"macro_f1": {"ci95": None, "reason": why}, "pr_auc": {"ci95": None, "reason": why}}
        else:
            res["val_ci"] = {"macro_f1": group_bootstrap(lambda i: safe_f1(yv[i], sv[i] >= thr), gv, boot_cfg["n"],
                                                         boot_cfg["seed"]),
                             "pr_auc": group_bootstrap(lambda i: safe_ap(yv[i], sv[i]), gv, boot_cfg["n"],
                                                       boot_cfg["seed"])}
        res["_val_scores"] = (yv, sv, gv, td.ids[va])
        res["_final_model"] = final
    return res
