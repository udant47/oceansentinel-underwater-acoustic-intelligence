"""Unknown-detection scores. Higher score = more unfamiliar. All reference statistics are fitted on the
training windows passed to ``fit`` only."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf, OAS, EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------------- classifier-based scores

def max_probability_score(p_pos: np.ndarray) -> np.ndarray:
    """1 - max(p, 1-p): uncertainty of the binary detector (0 = fully confident, 0.5 = undecided).
    For a binary model this measures *ambiguity between the two known classes*, not unfamiliarity."""
    p = np.asarray(p_pos, dtype=float)
    return 1.0 - np.maximum(p, 1.0 - p)


def energy_binary_score(logit: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Energy E = -T log(exp(0/T) + exp(z/T)) for the two-logit form (0, z) of a binary logistic model,
    returned as -E so that higher = more unfamiliar is NOT guaranteed: -E = T softplus(z/T) is a monotone
    function of z, i.e. it ranks samples by 'SRKW-ness' only. Kept to demonstrate that limitation."""
    z = np.asarray(logit, dtype=float) / temperature
    return -temperature * np.logaddexp(0.0, z)    # = E; lower energy for confident positives


# ----------------------------------------------------------------------------- embedding-distance scores

class Mahalanobis:
    """Class-conditional Gaussian with a shared, shrinkage-regularised covariance in a PCA space.
    Score = minimum squared Mahalanobis distance to the class means (Lee et al., 2018, without
    input pre-processing). With ~1.5 k training windows in 1,536 dimensions the full covariance is singular,
    so PCA (fitted on train) + Ledoit-Wolf/OAS shrinkage is required."""

    def __init__(self, pca_dims: int | None = 128, covariance: str = "ledoit_wolf", seed: int = 0) -> None:
        self.pca_dims, self.covariance, self.seed = pca_dims, covariance, seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Mahalanobis":
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.pca = None
        if self.pca_dims:
            self.pca = PCA(n_components=min(self.pca_dims, Z.shape[0] - 1, Z.shape[1]), random_state=self.seed).fit(Z)
            Z = self.pca.transform(Z)
        self.classes_ = np.unique(y)
        self.means_ = np.stack([Z[y == c].mean(0) for c in self.classes_])
        R = np.concatenate([Z[y == c] - self.means_[i] for i, c in enumerate(self.classes_)])
        est = {"ledoit_wolf": LedoitWolf(assume_centered=True), "oas": OAS(assume_centered=True),
               "empirical": EmpiricalCovariance(assume_centered=True)}[self.covariance].fit(R)
        self.shrinkage_ = float(getattr(est, "shrinkage_", 0.0))
        self.precision_ = est.precision_
        self.condition_number_ = float(np.linalg.cond(est.covariance_))
        return self

    def _z(self, X):
        Z = self.sc.transform(X)
        return self.pca.transform(Z) if self.pca is not None else Z

    def distances(self, X: np.ndarray) -> np.ndarray:
        Z = self._z(X)
        out = np.empty((len(Z), len(self.classes_)))
        for i, m in enumerate(self.means_):
            d = Z - m
            out[:, i] = np.einsum("ij,jk,ik->i", d, self.precision_, d)
        return out

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.distances(X).min(1)


class KNNDistance:
    """Distance to the k-th nearest training embedding (Sun et al., 2022). Cosine distance on standardised,
    L2-normalised embeddings."""

    def __init__(self, k: int = 10, metric: str = "cosine") -> None:
        self.k, self.metric = k, metric

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "KNNDistance":
        self.sc = StandardScaler().fit(X)
        self.ref = self._prep(X)
        return self

    def _prep(self, X):
        Z = self.sc.transform(X).astype(np.float32)
        if self.metric == "cosine":
            Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
        return Z

    def score(self, X: np.ndarray, exclude_self: bool = False, chunk: int = 2048) -> np.ndarray:
        Q = self._prep(X)
        k = self.k + (1 if exclude_self else 0)
        if k > len(self.ref):
            raise ValueError("k larger than the reference set")
        out = np.empty(len(Q))
        for a in range(0, len(Q), chunk):
            q = Q[a:a + chunk]
            if self.metric == "cosine":
                d = 1.0 - q @ self.ref.T
            else:
                d = np.sqrt(np.maximum(((q ** 2).sum(1)[:, None] - 2 * q @ self.ref.T + (self.ref ** 2).sum(1)[None]), 0))
            out[a:a + chunk] = np.partition(d, k - 1, axis=1)[:, k - 1]
        return out


# ----------------------------------------------------------------------------- metrics

def openset_metrics(score_known: np.ndarray, score_unknown: np.ndarray, threshold: float | None = None) -> dict[str, Any]:
    """Unknown = positive class. AUROC, AUPR, FPR@95%TPR (fraction of known samples flagged when 95 % of
    unknowns are caught) and, at ``threshold``, unknown recall / known acceptance / unknown precision."""
    y = np.r_[np.zeros(len(score_known)), np.ones(len(score_unknown))]
    s = np.r_[score_known, score_unknown]
    out: dict[str, Any] = {"n_known": int(len(score_known)), "n_unknown": int(len(score_unknown))}
    if len(score_known) and len(score_unknown):
        out["auroc"] = float(roc_auc_score(y, s))
        out["aupr_unknown"] = float(average_precision_score(y, s))
        t95 = np.percentile(score_unknown, 5)          # catches 95 % of unknowns
        out["fpr_at_95tpr"] = float((score_known >= t95).mean())
    if threshold is not None:
        flagged_k = score_known >= threshold
        flagged_u = score_unknown >= threshold
        out.update(threshold=float(threshold), unknown_recall=float(flagged_u.mean()) if len(flagged_u) else None,
                   known_acceptance=float(1 - flagged_k.mean()) if len(flagged_k) else None,
                   known_false_rejection=float(flagged_k.mean()) if len(flagged_k) else None,
                   unknown_precision=float(flagged_u.sum() / max(flagged_u.sum() + flagged_k.sum(), 1)))
    return out
