"""Model-agnostic faithfulness and stability measures for attribution maps over a cell grid.

Deletion: remove (fill) cells in order of decreasing attribution and track the model output; a faithful map
makes the target output fall faster than a random order (lower area under the curve). Insertion: start from
the fully filled window and restore cells in the same order; a faithful map makes the output rise faster
(higher AUC). Orders are computed here; the expensive forward passes are done by the caller.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import spearmanr


def check_map(a: np.ndarray, shape: tuple[int, ...] | None = None) -> np.ndarray:
    a = np.asarray(a, float)
    if a.size == 0:
        raise ValueError("empty attribution map")
    if shape is not None and a.shape != shape:
        raise ValueError(f"attribution shape {a.shape} != expected {shape}")
    if not np.isfinite(a).all():
        raise ValueError("attribution map contains NaN/inf")
    return a


def order_from_map(a: np.ndarray) -> np.ndarray:
    """Flat cell indices by decreasing attribution (stable, so ties keep grid order)."""
    return np.argsort(-check_map(a).ravel(), kind="stable")


def random_orders(n_cells: int, k: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.permutation(n_cells) for _ in range(k)]


def step_sets(order: np.ndarray, steps: int) -> list[np.ndarray]:
    """Cumulative cell sets for fractions 0, 1/steps, ..., 1 of the cells."""
    n = len(order)
    return [order[: int(round(n * s / steps))] for s in range(steps + 1)]


def auc(curve: Sequence[float]) -> float:
    y = np.asarray(curve, float)
    if y.size < 2:
        raise ValueError("need at least two curve points")
    return float(np.trapezoid(y, dx=1.0 / (len(y) - 1)))


def rank_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = check_map(a).ravel(), check_map(b).ravel()
    if a.shape != b.shape:
        raise ValueError("maps must have the same shape")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def topk_overlap(a: np.ndarray, b: np.ndarray, frac: float = 0.1) -> float:
    """Jaccard overlap of the top ``frac`` cells of two maps."""
    k = max(1, int(round(frac * a.size)))
    ta, tb = set(order_from_map(a)[:k]), set(order_from_map(b)[:k])
    return len(ta & tb) / len(ta | tb)


def cluster_bootstrap(values, clusters, n=5000, seed=0):
    """95 % CI of the mean of ``values`` resampling whole clusters (recordings) with replacement."""
    values, clusters = np.asarray(values, float), np.asarray(clusters, object)
    ids = sorted(set(clusters))
    idx = {c_: np.where(clusters == c_)[0] for c_ in ids}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.choice(len(ids), len(ids), replace=True)
        means.append(np.concatenate([values[idx[ids[i]]] for i in pick]).mean())
    return {"mean": float(values.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "n_windows": int(len(values)), "n_recordings": len(ids)}
