"""Integrated Gradients for the AST challenger (PyTorch, fully differentiable).

Explained part of the pipeline: normalised Kaldi fbank (1024 frames x 128 mel, 16 kHz, 10.24 s) -> AST encoder
-> pooler -> Phase 4B AST SRKW head (StandardScaler + L2 logistic regression, re-expressed in torch). The
waveform -> fbank step is a fixed transform and is not attributed. AST is not the deployed classifier; it is
used here because Perch cannot be differentiated.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np


class ASTHead:
    def __init__(self, root: Path, device: str = "cpu") -> None:
        import torch
        from transformers import ASTModel

        self.torch = torch
        self.device = device
        self.model = ASTModel.from_pretrained(str(root / "checkpoints/ast"), local_files_only=True).eval().to(device)
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        m = joblib.load(root / "outputs/models/phase4b/ast_srkw_selected.joblib")["model"]
        self.sk = m
        t = lambda a: torch.tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
        self.mu, self.sd = t(m.sc.mean_), t(m.sc.scale_)
        self.w, self.b = t(m.m.coef_[0]), float(m.m.intercept_[0])

    def logit(self, fb):
        """fb: (N, 1024, 128) normalised fbank tensor -> (N,) unclipped logit."""
        out = self.model(input_values=fb)
        return ((out.pooler_output - self.mu) / self.sd) @ self.w + self.b

    def logit_np(self, fb: np.ndarray, batch: int = 16) -> np.ndarray:
        with self.torch.no_grad():
            return np.concatenate([self.logit(self.torch.tensor(fb[a:a + batch], device=self.device)).cpu().numpy()
                                   for a in range(0, len(fb), batch)])

    def integrated_gradients(self, fb: np.ndarray, baseline: np.ndarray, steps: int = 64, batch: int = 16) -> tuple[np.ndarray, float]:
        """Riemann (midpoint) IG; returns attribution (1024, 128) and the completeness error
        |sum(attr) - (f(x) - f(baseline))|."""
        torch = self.torch
        x = torch.tensor(fb[None], device=self.device)
        x0 = torch.tensor(baseline[None], device=self.device)
        alphas = (torch.arange(steps, device=self.device, dtype=torch.float32) + 0.5) / steps
        grads = torch.zeros_like(x)
        for a in range(0, steps, batch):
            al = alphas[a:a + batch].view(-1, 1, 1)
            xi = (x0 + al * (x - x0)).detach().requires_grad_(True)
            out = self.logit(xi).sum()
            g, = torch.autograd.grad(out, xi)
            grads += g.sum(0, keepdim=True)
        attr = ((x - x0) * grads / steps)[0].detach().cpu().numpy()
        f = self.logit_np(np.stack([fb, baseline]))
        return attr, float(abs(attr.sum() - (f[0] - f[1])))

    def randomize_top_layers(self, n_layers: int, seed: int = 0) -> None:
        """Cascading model-randomisation test: re-initialise the last ``n_layers`` encoder layers."""
        torch = self.torch
        g = torch.Generator(device="cpu").manual_seed(seed)
        layers = self.model.layers if hasattr(self.model, "layers") else self.model.encoder.layer   # transformers 5: .layers
        for layer in layers[-n_layers:]:
            for prm in layer.parameters():
                prm.data = (torch.randn(prm.shape, generator=g) * 0.02).to(prm.device)


def noise_floor_baseline(fb: np.ndarray, pct: float = 20.0) -> np.ndarray:
    """Per-mel-bin low percentile over time, broadcast over frames (a 'background only' input)."""
    return np.broadcast_to(np.percentile(fb, pct, axis=0, keepdims=True), fb.shape).astype(np.float32).copy()


def patch_scores(attr: np.ndarray, t_cells: int, f_cells: int) -> np.ndarray:
    T, F = attr.shape
    return attr[: T - T % t_cells, : F - F % f_cells].reshape(t_cells, T // t_cells, f_cells, F // f_cells).sum((1, 3))
