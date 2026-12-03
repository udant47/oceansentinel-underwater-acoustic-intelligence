"""Class-agnostic anomaly detectors on frozen embeddings. Higher score = more unusual relative to the
reference (baseline) distribution passed to ``fit``. Nothing here knows about species: an anomaly score
measures distance from a reference distribution, not biological identity.

Reuses the Phase 5 implementations (``openset.scores.KNNDistance`` preprocessing and
``openset.scores.Mahalanobis``) instead of re-implementing them.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from oceansentinel.openset.scores import KNNDistance, Mahalanobis


def check_embeddings(X: Any, dim: int | None = None, name: str = "X") -> np.ndarray:
    """Validate an embedding matrix: 2-D, non-empty, finite, expected width. Returns float32."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"{name}: expected a 2-D (n, d) array, got shape {X.shape}")
    if X.shape[0] == 0:
        raise ValueError(f"{name}: empty embedding matrix")
    if dim is not None and X.shape[1] != dim:
        raise ValueError(f"{name}: expected {dim} dimensions, got {X.shape[1]}")
    X = X.astype(np.float32, copy=False)
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: {int((~np.isfinite(X)).any(1).sum())} rows contain NaN/inf")
    return X


class AnomalyDetector:
    """Common interface: ``fit(X_ref)`` then ``score(X)``; ``score(X_ref, exclude_self=True)`` gives
    leave-one-out-style reference scores where the method supports it."""

    family = "base"

    def fit(self, X: np.ndarray) -> "AnomalyDetector":
        raise NotImplementedError

    def score(self, X: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        raise NotImplementedError

    def _check_fitted(self, X):
        if not hasattr(self, "dim_"):
            raise RuntimeError(f"{type(self).__name__} is not fitted")
        return check_embeddings(X, self.dim_)

    def params(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if not k.endswith("_") and not k.startswith("_")
                and isinstance(v, (int, float, str, bool, type(None), tuple))}


class KNNAnomaly(AnomalyDetector, KNNDistance):
    """k-nearest-neighbour distance to the reference set. ``agg``: distance to the k-th neighbour ('kth'),
    or the mean / median of the k nearest distances. ``standardize`` applies a train-fitted StandardScaler
    first; cosine distance L2-normalises after that (Phase 5 preprocessing)."""

    family = "knn"

    def __init__(self, k: int = 10, metric: str = "cosine", agg: str = "kth", standardize: bool = True) -> None:
        if metric not in ("cosine", "euclidean") or agg not in ("kth", "mean", "median") or k < 1:
            raise ValueError("invalid kNN configuration")
        KNNDistance.__init__(self, k, metric)
        self.agg, self.standardize = agg, standardize

    def fit(self, X: np.ndarray, y=None) -> "KNNAnomaly":
        X = check_embeddings(X)
        if self.k > len(X) - 1:
            raise ValueError("k must be smaller than the reference set")
        self.dim_ = X.shape[1]
        self.sc = StandardScaler(with_mean=self.standardize, with_std=self.standardize).fit(X)
        self.ref = self._prep(X)
        return self

    def _dist(self, q: np.ndarray) -> np.ndarray:
        if self.metric == "cosine":
            return 1.0 - q @ self.ref.T
        return np.sqrt(np.maximum((q ** 2).sum(1)[:, None] - 2 * q @ self.ref.T + (self.ref ** 2).sum(1)[None], 0))

    def neighbours(self, X: np.ndarray, k: int, exclude_self: bool = False, chunk: int = 2048) -> np.ndarray:
        """Indices of the k nearest reference rows (sorted), optionally skipping the query itself."""
        Q = self._prep(self._check_fitted(X))
        kk = k + int(exclude_self)
        out = np.empty((len(Q), k), dtype=int)
        for a in range(0, len(Q), chunk):
            d = self._dist(Q[a:a + chunk])
            idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
            idx = np.take_along_axis(idx, np.argsort(np.take_along_axis(d, idx, 1), 1), 1)
            out[a:a + chunk] = idx[:, int(exclude_self):]
        return out

    def score(self, X: np.ndarray, exclude_self: bool = False, chunk: int = 2048) -> np.ndarray:
        Q = self._prep(self._check_fitted(X))
        kk = self.k + int(exclude_self)
        out = np.empty(len(Q))
        for a in range(0, len(Q), chunk):
            d = np.sort(np.partition(self._dist(Q[a:a + chunk]), kk - 1, axis=1)[:, :kk], axis=1)
            d = d[:, int(exclude_self):]
            out[a:a + chunk] = {"kth": d[:, -1], "mean": d.mean(1), "median": np.median(d, 1)}[self.agg]
        return out


class IsolationForestAnomaly(AnomalyDetector):
    """Isolation Forest (score = -score_samples). ``contamination`` only moves sklearn's own decision
    threshold; scores (and therefore AUROC) are independent of it, and thresholds are set on validation."""

    family = "iforest"

    def __init__(self, n_estimators: int = 200, max_samples: int | str = "auto", pca_dims: int | None = None,
                 standardize: bool = True, contamination: float | str = "auto", seed: int = 0) -> None:
        self.n_estimators, self.max_samples, self.pca_dims = n_estimators, max_samples, pca_dims
        self.standardize, self.contamination, self.seed = standardize, contamination, seed

    def _z(self, X):
        Z = self.sc.transform(X) if self.sc is not None else X
        return self.pca.transform(Z) if self.pca is not None else Z

    def fit(self, X: np.ndarray, y=None) -> "IsolationForestAnomaly":
        X = check_embeddings(X)
        self.dim_ = X.shape[1]
        self.sc = StandardScaler().fit(X) if self.standardize else None
        Z = self.sc.transform(X) if self.sc is not None else X
        self.pca = PCA(self.pca_dims, random_state=self.seed).fit(Z) if self.pca_dims else None
        self.model = IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                     contamination=self.contamination, random_state=self.seed, n_jobs=1).fit(self._z(X))
        return self

    def score(self, X: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        return -self.model.score_samples(self._z(self._check_fitted(X)))


class MahalanobisAnomaly(AnomalyDetector):
    """Class-agnostic Mahalanobis distance: the Phase 5 estimator with a single 'baseline' class
    (StandardScaler -> optional train-fitted PCA -> Ledoit-Wolf / OAS shrinkage covariance)."""

    family = "mahalanobis"

    def __init__(self, pca_dims: int | None = 128, covariance: str = "ledoit_wolf", seed: int = 0) -> None:
        self.pca_dims, self.covariance, self.seed = pca_dims, covariance, seed

    def fit(self, X: np.ndarray, y=None) -> "MahalanobisAnomaly":
        X = check_embeddings(X)
        self.dim_ = X.shape[1]
        self.m = Mahalanobis(self.pca_dims, self.covariance, self.seed).fit(X, np.zeros(len(X), int))
        self.shrinkage_, self.condition_number_ = self.m.shrinkage_, self.m.condition_number_
        return self

    def score(self, X: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        return self.m.score(self._check_fitted(X))


class PCAReconstruction(AnomalyDetector):
    """Squared reconstruction error after a train-fitted PCA (a linear autoencoder)."""

    family = "pca_recon"

    def __init__(self, dims: int = 32, seed: int = 0) -> None:
        self.dims, self.seed = dims, seed

    def fit(self, X: np.ndarray, y=None) -> "PCAReconstruction":
        X = check_embeddings(X)
        self.dim_ = X.shape[1]
        self.sc = StandardScaler().fit(X)
        self.pca = PCA(min(self.dims, len(X) - 1), random_state=self.seed).fit(self.sc.transform(X))
        return self

    def score(self, X: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        Z = self.sc.transform(self._check_fitted(X))
        R = self.pca.inverse_transform(self.pca.transform(Z))
        return ((Z - R) ** 2).mean(1)


class AutoencoderAnomaly(AnomalyDetector):
    """Small MLP autoencoder on standardised embeddings; score = mean squared reconstruction error.

    Regularisation: dropout, weight decay, input noise. Early stopping on a held-out *group* subset of the
    reference (``groups``), so no validation or anomaly data is used during training."""

    family = "autoencoder"

    def __init__(self, hidden: int = 256, bottleneck: int = 32, dropout: float = 0.1, weight_decay: float = 1e-4,
                 input_noise: float = 0.1, lr: float = 1e-3, epochs: int = 400, patience: int = 25,
                 batch_size: int = 128, holdout_frac: float = 0.2, seed: int = 0, device: str = "cpu") -> None:
        self.hidden, self.bottleneck, self.dropout, self.weight_decay = hidden, bottleneck, dropout, weight_decay
        self.input_noise, self.lr, self.epochs, self.patience = input_noise, lr, epochs, patience
        self.batch_size, self.holdout_frac, self.seed, self.device = batch_size, holdout_frac, seed, device

    def fit(self, X: np.ndarray, y=None, groups: Sequence[str] | None = None) -> "AutoencoderAnomaly":
        import torch
        from torch import nn

        X = check_embeddings(X)
        self.dim_ = X.shape[1]
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        if groups is not None and len(set(groups)) >= 3:
            g = np.array(sorted(set(groups)))
            hold = set(rng.choice(g, max(1, int(round(self.holdout_frac * len(g)))), replace=False))
            va = np.array([x in hold for x in groups])
        else:
            va = rng.random(len(X)) < self.holdout_frac
        self.sc = StandardScaler().fit(X[~va])
        Z = torch.tensor(self.sc.transform(X), dtype=torch.float32)
        d = self.dim_
        self.net = nn.Sequential(nn.Dropout(self.dropout), nn.Linear(d, self.hidden), nn.GELU(),
                                 nn.Linear(self.hidden, self.bottleneck), nn.GELU(),
                                 nn.Linear(self.bottleneck, self.hidden), nn.GELU(), nn.Linear(self.hidden, d))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        tr_idx, Zva = np.where(~va)[0], Z[torch.from_numpy(va)]
        best, best_state, wait, t0 = np.inf, None, 0, time.perf_counter()
        self.history_ = []
        for ep in range(self.epochs):
            self.net.train()
            rng.shuffle(tr_idx)
            for a in range(0, len(tr_idx), self.batch_size):
                xb = Z[tr_idx[a:a + self.batch_size]]
                loss = ((self.net(xb + self.input_noise * torch.randn_like(xb)) - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = float(((self.net(Zva) - Zva) ** 2).mean()) if len(Zva) else float(loss)
            self.history_.append(vl)
            if vl < best - 1e-5:
                best, wait = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.epochs_run_, self.best_holdout_mse_ = ep + 1, best
        self.train_seconds_ = time.perf_counter() - t0
        return self

    def score(self, X: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        import torch

        Z = torch.tensor(self.sc.transform(self._check_fitted(X)), dtype=torch.float32)
        with torch.no_grad():
            return ((self.net(Z) - Z) ** 2).mean(1).numpy().astype(float)


class StandardizedEnsemble(AnomalyDetector):
    """Average of member scores, each robust-standardised by the median / MAD of its own *reference*
    scores (leave-one-out where supported), so the combination does not depend on the query batch."""

    family = "ensemble"

    def __init__(self, members: Sequence[AnomalyDetector]) -> None:
        self.members = list(members)

    def fit(self, X: np.ndarray, y=None) -> "StandardizedEnsemble":
        X = check_embeddings(X)
        self.dim_ = X.shape[1]
        self.stats_ = []
        for m in self.members:
            m.fit(X)
            r = m.score(X, exclude_self=True)
            med = float(np.median(r))
            self.stats_.append((med, float(np.median(np.abs(r - med))) * 1.4826 + 1e-12))
        return self

    def score(self, X: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        X = self._check_fitted(X)
        return np.mean([(m.score(X, exclude_self) - a) / b for m, (a, b) in zip(self.members, self.stats_)], 0)


class ConditionalDetector(AnomalyDetector):
    """Recording-condition baseline: one detector per condition (e.g. recording chain / sample rate) with at
    least ``min_n`` reference windows; queries from an unseen condition fall back to the global detector and
    are reported via ``last_unseen_``."""

    family = "conditional"

    def __init__(self, factory: Callable[[], AnomalyDetector], min_n: int = 100) -> None:
        self.factory, self.min_n = factory, min_n

    def fit(self, X: np.ndarray, conditions: Sequence[Any]) -> "ConditionalDetector":
        X = check_embeddings(X)
        conditions = np.asarray(conditions, dtype=object)
        if len(conditions) != len(X):
            raise ValueError("one condition per reference row required")
        self.dim_ = X.shape[1]
        self.global_ = self.factory().fit(X)
        self.by_ = {c: self.factory().fit(X[conditions == c]) for c in sorted(set(conditions), key=str)
                    if (conditions == c).sum() >= self.min_n}
        return self

    def score(self, X: np.ndarray, conditions: Sequence[Any] | None = None, exclude_self: bool = False) -> np.ndarray:
        X = self._check_fitted(X)
        if conditions is None:
            raise ValueError("ConditionalDetector.score needs the query conditions")
        conditions = np.asarray(conditions, dtype=object)
        out = np.empty(len(X))
        unseen = np.ones(len(X), bool)
        for c, det in self.by_.items():
            m = conditions == c
            if m.any():
                out[m], unseen[m] = det.score(X[m], exclude_self), False
        if unseen.any():
            out[unseen] = self.global_.score(X[unseen], exclude_self)
        self.last_unseen_ = unseen
        return out


def build_detector(spec: Mapping[str, Any]) -> AnomalyDetector:
    """Factory from a config dict ``{"family": ..., **params}``."""
    spec = dict(spec)
    fam = spec.pop("family")
    cls = {"knn": KNNAnomaly, "iforest": IsolationForestAnomaly, "mahalanobis": MahalanobisAnomaly,
           "pca_recon": PCAReconstruction, "autoencoder": AutoencoderAnomaly}[fam]
    return cls(**spec)


def spec_key(spec: Mapping[str, Any]) -> str:
    return spec["family"] + "(" + ",".join(f"{k}={spec[k]}" for k in sorted(spec) if k != "family") + ")"
