"""Phase 4B experiment harness: configurable classifiers, repeated grouped CV with optional weighted
partial windows, threshold analysis and post-hoc calibration. Development data only.

Partial windows (if enabled) are added to *training folds only*, with a sample weight derived from stored
overlap metadata; every score is computed on the unchanged confirmed examples, so variants are compared on
identical evaluation sets.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVC

from oceansentinel.train.baselines import best_threshold, ece, grouped_folds
from oceansentinel.train.eligibility import window_statuses


# ----------------------------------------------------------------------------- data

@dataclass
class SrkwData:
    X: np.ndarray
    y: np.ndarray                 # 1 = SRKW call, 0 = verified negative; partial rows have y = 1
    groups: np.ndarray
    split: np.ndarray
    ids: np.ndarray
    recording: np.ndarray
    day: np.ndarray
    partial: np.ndarray           # True for partial windows (never evaluated)
    coverage: np.ndarray
    overlap: np.ndarray
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def subset(self, mask: np.ndarray) -> "SrkwData":
        return SrkwData(self.X[mask], self.y[mask], self.groups[mask], self.split[mask], self.ids[mask],
                        self.recording[mask], self.day[mask], self.partial[mask], self.coverage[mask],
                        self.overlap[mask], {k: v[mask] for k, v in self.extra.items()})


def srkw_data(d: Mapping[str, Any], layer: str, tcfg: Mapping[str, Any], days: Mapping[str, str],
              X: np.ndarray | None = None) -> SrkwData:
    m = d["meta"]
    st, _ = window_statuses(m, "srkw_detection", tcfg)
    conf = np.isin(st, ["positive", "negative"])
    part = (st == "partial_positive") & ~m["uncertain"].astype(bool)
    keep = conf | part
    Xall = d["layers"][layer] if X is None else X
    y = (st == "positive") | part
    return SrkwData(Xall[keep], y[keep].astype(int), m["group_id"][keep].astype(str), m["split"][keep].astype(str),
                    m["window_id"][keep].astype(str), m["recording_id"][keep].astype(str),
                    np.array([days[r] for r in m["recording_id"][keep]], dtype=object), part[keep],
                    m["event_coverage"][keep].astype(float), m["max_overlap_s"][keep].astype(float))


def partial_weights(dd: SrkwData, policy: str) -> np.ndarray:
    """Sample weights: 1 for confirmed rows; partial rows per policy (0 = excluded)."""
    w = np.ones(len(dd.y))
    if policy == "exclude":
        w[dd.partial] = 0.0
    elif policy == "coverage":
        w[dd.partial] = 0.5 * np.clip(dd.coverage[dd.partial], 0, 1)
    elif policy == "overlap":
        w[dd.partial] = 0.5 * np.clip(dd.overlap[dd.partial] / 0.5, 0, 1)
    else:
        raise ValueError(policy)
    return w


# ----------------------------------------------------------------------------- models

def _scaler(kind: str):
    return {"standard": StandardScaler(), "robust": RobustScaler(), "none": None}[kind]


class Model:
    """One configurable binary classifier. ``spec`` keys: family, scaler, penalty, C, l1_ratio,
    class_weight, hidden, layers, dropout, weight_decay. ``predict_proba`` returns P(class 1);
    ``probabilistic`` says whether that is a probability (ridge/SVM-without-Platt are scores)."""

    def __init__(self, spec: Mapping[str, Any], seed: int = 0) -> None:
        self.spec, self.seed = dict(spec), seed
        self.probabilistic = spec.get("family", "logreg") not in ("ridge",)

    def fit(self, X, y, groups=None, sample_weight=None) -> "Model":
        s = self.spec
        fam = s.get("family", "logreg")
        keep = np.ones(len(y), bool) if sample_weight is None else sample_weight > 0
        X, y = X[keep], y[keep]
        sw = None if sample_weight is None else sample_weight[keep]
        groups = None if groups is None else groups[keep]
        self.sc = _scaler(s.get("scaler", "standard"))
        Z = self.sc.fit_transform(X) if self.sc is not None else X
        cw = None if s.get("class_weight", "balanced") == "none" else "balanced"
        if fam == "logreg":
            # scikit-learn >= 1.8 deprecates ``penalty``; the penalty is expressed through ``l1_ratio``
            # (0 = L2, 1 = L1). Passing penalty='l1' alone silently meant L2 here, so it is never passed.
            pen = s.get("penalty", "l2")
            l1r = {"l2": 0.0, "l1": 1.0, "elasticnet": float(s.get("l1_ratio", 0.5))}[pen]
            solver = "lbfgs" if l1r == 0.0 else ("liblinear" if l1r == 1.0 else "saga")
            self.m = LogisticRegression(C=s.get("C", 1.0), l1_ratio=l1r, solver=solver, class_weight=cw,
                                        max_iter=5000, random_state=self.seed)
            self.m.fit(Z, y, sample_weight=sw)
        elif fam == "linear_svm_platt":
            base = LinearSVC(C=s.get("C", 0.01), class_weight=cw, max_iter=20000)
            # inner grouped, class-stratified split for Platt scaling; only splits whose training part has
            # both classes are kept (SRKW positives live in very few groups)
            cv = 3
            if groups is not None:
                npos = len(np.unique(groups[y == 1]))
                if npos >= 2:
                    inner = [(a, b) for a, b in grouped_folds(y, groups, min(3, npos), 0)
                             if len(np.unique(y[a])) == 2 and len(np.unique(y[b])) == 2]
                    if inner:
                        cv = inner
            self.m = CalibratedClassifierCV(base, method="sigmoid", cv=cv)
            self.m.fit(Z, y, sample_weight=sw)
        elif fam == "ridge":
            self.m = RidgeClassifier(alpha=s.get("alpha", 1.0), class_weight=cw)
            self.m.fit(Z, y, sample_weight=sw)
        elif fam == "lda_shrinkage":
            self.m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            self.m.fit(Z, y)
        elif fam == "mlp":
            self.m = _MLP(s, self.seed).fit(Z, y, groups, sw, cw)
        else:
            raise KeyError(fam)
        return self

    def predict_proba(self, X) -> np.ndarray:
        Z = self.sc.transform(X) if self.sc is not None else X
        if isinstance(self.m, RidgeClassifier):
            return 1 / (1 + np.exp(-self.m.decision_function(Z)))
        return self.m.predict_proba(Z)[:, 1]

    def logit(self, X) -> np.ndarray:
        p = np.clip(self.predict_proba(X), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


class _MLP:
    def __init__(self, s, seed):
        self.s, self.seed = s, seed

    def fit(self, Z, y, groups, sw, cw):
        import torch
        import torch.nn as nn

        s = self.s
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        va = np.zeros(len(y), bool)
        if groups is not None and len(np.unique(groups)) >= 3:
            ug = np.unique(groups)
            hold = rng.choice(ug, size=max(1, len(ug) // 5), replace=False)
            va = np.isin(groups, hold)
            if len(np.unique(y[~va])) < 2 or len(np.unique(y[va])) < 2:
                va[:] = False
        w = np.ones(len(y)) if sw is None else sw.astype(float)
        if cw == "balanced":
            for c in (0, 1):
                n_c = w[~va][y[~va] == c].sum()
                w[y == c] *= (w[~va].sum() / (2 * n_c)) if n_c else 1.0
        layers, h, d = [], int(s.get("hidden", 64)), float(s.get("dropout", 0.3))
        inp = Z.shape[1]
        for _ in range(int(s.get("layers", 1))):
            layers += [nn.Linear(inp, h), nn.ReLU(), nn.Dropout(d)]
            inp = h
        self.net = nn.Sequential(*layers, nn.Linear(inp, 1))
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(s.get("lr", 1e-3)),
                                weight_decay=float(s.get("weight_decay", 1e-3)))
        Xt = torch.from_numpy(Z[~va].astype(np.float32))
        yt = torch.from_numpy(y[~va].astype(np.float32))
        wt = torch.from_numpy(w[~va].astype(np.float32))
        Xv = torch.from_numpy(Z[va].astype(np.float32))
        yv = torch.from_numpy(y[va].astype(np.float32))
        wv = torch.from_numpy(w[va].astype(np.float32))
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        best, state, bad = np.inf, None, 0
        for epoch in range(int(s.get("max_epochs", 200))):
            self.net.train()
            perm = torch.from_numpy(rng.permutation(len(Xt)))
            for b in range(0, len(Xt), 128):
                i = perm[b:b + 128]
                opt.zero_grad()
                (lossf(self.net(Xt[i]).squeeze(1), yt[i]) * wt[i]).mean().backward()
                opt.step()
            if va.any():
                self.net.eval()
                with torch.no_grad():
                    v = float((lossf(self.net(Xv).squeeze(1), yv) * wv).mean())
                if v < best - 1e-4:
                    best, bad, state = v, 0, {k: t.clone() for k, t in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= int(s.get("patience", 15)):
                        break
        if state is not None:
            self.net.load_state_dict(state)
        self.epochs = epoch + 1
        return self

    def predict_proba(self, Z):
        import torch

        self.net.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.from_numpy(Z.astype(np.float32))).squeeze(1)).numpy()
        return np.stack([1 - p, p], 1)


# ----------------------------------------------------------------------------- evaluation

def point_metrics(y, s, thr, probabilistic=True) -> dict[str, float]:
    pred = s >= thr
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    out = {"threshold": round(float(thr), 3), "pr_auc": float(average_precision_score(y, s)),
           "roc_auc": float(roc_auc_score(y, s)), "macro_f1": float(f1_score(y, pred, average="macro")),
           "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred)),
           "specificity": tn / max(tn + fp, 1), "fpr": fp / max(tn + fp, 1),
           "balanced_accuracy": 0.5 * (float(recall_score(y, pred)) + tn / max(tn + fp, 1))}
    if probabilistic:
        out["brier"] = float(brier_score_loss(y, s))
        out["ece"] = ece(s, y)
    return out


def cv_eval(dd: SrkwData, spec: Mapping[str, Any], fold_seeds, k: int = 5, partial: str = "exclude",
            keep_oof: bool = False) -> dict[str, Any]:
    """Repeated grouped CV on the rows of ``dd`` (train only). Scores only confirmed rows."""
    conf = ~dd.partial
    w_all = partial_weights(dd, partial)
    per_seed, fold_ap, fold_thr, oofs = [], [], [], {}
    t0 = time.perf_counter()
    for seed in fold_seeds:
        # folds are defined on confirmed rows; partial rows follow their group
        folds = grouped_folds(dd.y[conf], dd.groups[conf], k, seed)
        conf_idx = np.where(conf)[0]
        oof = np.full(len(dd.y), np.nan)
        for tr_c, te_c in folds:
            te_groups = set(dd.groups[conf_idx[te_c]])
            train_rows = ~np.isin(dd.groups, list(te_groups))
            te = conf_idx[te_c]
            ytr = dd.y[train_rows]
            if len(np.unique(ytr[~dd.partial[train_rows]])) < 2:
                continue
            m = Model(spec).fit(dd.X[train_rows], ytr, dd.groups[train_rows], w_all[train_rows])
            oof[te] = m.predict_proba(dd.X[te])
            if len(np.unique(dd.y[te])) == 2:
                fold_ap.append(float(average_precision_score(dd.y[te], oof[te])))
                fold_thr.append(best_threshold(dd.y[te], oof[te])[0])
        ok = conf & ~np.isnan(oof)
        per_seed.append(float(average_precision_score(dd.y[ok], oof[ok])))
        oofs[seed] = oof
    first = oofs[fold_seeds[0]]
    ok = conf & ~np.isnan(first)
    prob = Model(spec).probabilistic
    thr_opt, _ = best_threshold(dd.y[ok], first[ok])
    res = {"spec": dict(spec), "partial": partial, "pr_auc_mean": float(np.mean(per_seed)),
           "pr_auc_per_seed": [round(x, 4) for x in per_seed], "pr_auc_fold_sd": float(np.std(fold_ap)),
           "scored_folds": len(fold_ap), "fold_opt_thresholds": [round(t, 3) for t in fold_thr],
           "at_0.5": point_metrics(dd.y[ok], first[ok], 0.5, prob),
           "at_oof_opt": point_metrics(dd.y[ok], first[ok], thr_opt, prob),
           "seconds": round(time.perf_counter() - t0, 1)}
    if keep_oof:
        res["_oof"] = first
    return res


def adopt(candidate: Mapping[str, Any], reference: Mapping[str, Any], margin: float) -> dict[str, Any]:
    d = np.array(candidate["pr_auc_per_seed"]) - np.array(reference["pr_auc_per_seed"])
    need = max(margin, float(d.std()))
    return {"delta_mean": round(float(d.mean()), 4), "delta_sd": round(float(d.std()), 4),
            "required": round(need, 4), "adopt": bool(d.mean() > need)}


# ----------------------------------------------------------------------------- calibration

def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    def nll(t):
        p = np.clip(1 / (1 + np.exp(-logits / t)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


class Calibrator:
    def __init__(self, method: str) -> None:
        self.method = method

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        if self.method == "temperature":
            self.t = fit_temperature(lg, y)
        elif self.method == "platt":
            self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg[:, None], y)
        elif self.method == "isotonic":
            self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        elif self.method != "none":
            raise ValueError(self.method)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        if self.method == "temperature":
            return 1 / (1 + np.exp(-lg / self.t))
        if self.method == "platt":
            return self.lr.predict_proba(lg[:, None])[:, 1]
        if self.method == "isotonic":
            return self.iso.transform(p)
        return p


def cross_fit_calibration(oof: np.ndarray, y: np.ndarray, groups: np.ndarray, method: str, seed: int = 0) -> np.ndarray:
    """Calibrate OOF scores with a calibrator fitted on other groups (no in-sample calibration)."""
    out = np.full(len(y), np.nan)
    for tr, te in grouped_folds(y, groups, 5, seed):
        if len(np.unique(y[tr])) < 2:
            continue
        out[te] = Calibrator(method).fit(oof[tr], y[tr]).transform(oof[te])
    return out


def threshold_policies(y: np.ndarray, s: np.ndarray, target_recall: float, target_precision: float) -> dict[str, float]:
    from sklearn.metrics import precision_recall_curve

    p, r, t = precision_recall_curve(y, s)
    t = np.append(t, 1.0)
    rec_ok = np.where(r >= target_recall)[0]
    prec_ok = np.where(p >= target_precision)[0]
    return {"fixed_0.5": 0.5, "oof_max_f1": best_threshold(y, s)[0],
            f"recall>={target_recall}": float(t[rec_ok[-1]]) if len(rec_ok) else 0.0,
            f"precision>={target_precision}": float(t[prec_ok[0]]) if len(prec_ok) else 1.0}
