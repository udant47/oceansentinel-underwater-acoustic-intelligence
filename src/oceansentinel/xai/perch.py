"""Explanations for the deployed Perch pipeline.

Verified architecture (Phase 8 inspection):
* Perch 2.0 CPU SavedModel, signature ``serving_default``: input (N, 160000) float32 at 32 kHz (after the
  perch-hoplite normalisation), outputs ``embedding`` (N, 1536), ``spatial_embedding`` (N, 16, 4, 1536),
  ``spectrogram`` (N, 500, 128) and ``label`` (N, 14795).
* ``embedding`` equals the mean of ``spatial_embedding`` over its 16 x 4 grid (max abs diff ~1e-7).
* The model is jax2tf-converted **without gradients** ("The jax2tf-converted function does not support
  gradients"), so Integrated Gradients and Grad-CAM through Perch are impossible.
* The SRKW head is StandardScaler + L2 logistic regression on the frozen embedding, followed by temperature
  scaling (T = 1.60).

Because the head is linear and the embedding is the mean of the spatial grid, the logit decomposes exactly:

    logit = b + sum_c phi_c,   phi_c = (1/64) * w . ((s_c - mu) / sigma)

``phi`` is a class-activation map (Zhou et al., 2016) on Perch's own 16 x 4 time x frequency grid. It is exact
(completeness holds by construction) and needs one forward pass. Its frequency resolution is limited: deep
spatial features have wide receptive fields (a pure tone changes all four frequency cells), so time
localisation is reliable but frequency localisation must be checked with occlusion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from oceansentinel.preprocess.normalize import perch_hoplite_normalize


class LinearHead:
    """Phase 4B SRKW head as explicit numpy parameters (validated against ``Model.logit``)."""

    def __init__(self, root: Path) -> None:
        sel = joblib.load(root / "outputs/models/phase4b/perch_srkw_selected.joblib")
        pol = joblib.load(root / "outputs/models/phase5/openset_policy.joblib")
        self.model = sel["model"]
        sc, lr = self.model.sc, self.model.m
        self.mu, self.sigma = sc.mean_.astype(np.float64), sc.scale_.astype(np.float64)
        self.w, self.b = lr.coef_[0].astype(np.float64), float(lr.intercept_[0])
        self.T = float(pol["temperature"])

    def logit(self, E: np.ndarray) -> np.ndarray:
        """Unclipped decision function (``Model.logit`` clips p to [1e-6, 1-1e-6], i.e. |logit| <= 13.8)."""
        return ((np.asarray(E, np.float64) - self.mu) / self.sigma) @ self.w + self.b

    def prob(self, E: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logit(E) / self.T))

    def cam(self, S: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        """(N, 16, 4, 1536) spatial embeddings -> (N, 16, 4) logit contributions (sum + b = logit)."""
        w = self.w if w is None else w
        n_cells = S.shape[1] * S.shape[2]
        return ((np.asarray(S, np.float64) - self.mu) / self.sigma) @ w / n_cells

    def randomized(self, seed: int) -> np.ndarray:
        """Weight vector for the model-randomisation test (permuted coefficients, same norm)."""
        return np.random.default_rng(seed).permutation(self.w)


class PerchRunner:
    """Batched Perch forward passes (TensorFlow environment only)."""

    def __init__(self, model_dir: Path, target_peak: float = 0.25, batch: int = 32) -> None:
        import tensorflow as tf

        self.tf, self.batch, self.peak = tf, batch, target_peak
        self.sig = tf.saved_model.load(str(model_dir)).signatures["serving_default"]

    def run(self, frames: np.ndarray, spatial: bool = False) -> dict[str, np.ndarray]:
        frames = np.asarray(frames, np.float32)
        if frames.ndim != 2 or frames.shape[1] != 160000:
            raise ValueError(f"Perch expects (N, 160000) frames, got {frames.shape}")
        if not np.isfinite(frames).all():
            raise ValueError("non-finite input frames")
        out: dict[str, list[np.ndarray]] = {"embedding": [], "spatial_embedding": [], "spectrogram": []}
        for a in range(0, len(frames), self.batch):
            o = self.sig(inputs=self.tf.constant(perch_hoplite_normalize(frames[a:a + self.batch], self.peak)))
            out["embedding"].append(o["embedding"].numpy())
            if spatial:
                out["spatial_embedding"].append(o["spatial_embedding"].numpy().astype(np.float32))
                out["spectrogram"].append(o["spectrogram"].numpy())
        return {k: np.concatenate(v) for k, v in out.items() if v}


def explain_record(head: LinearHead, E: np.ndarray, S: np.ndarray) -> dict[str, Any]:
    cam = head.cam(S[None])[0]
    lg = float(head.logit(E[None])[0])
    return {"logit": lg, "p": float(1 / (1 + np.exp(-lg / head.T))), "cam": cam,
            "completeness_error": float(abs(cam.sum() + head.b - lg))}
