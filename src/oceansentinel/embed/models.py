"""Backbone embedders with one interface: ``embed(model_inputs) -> {layer: (N, D) float32}``.

Model inputs come from the verified Phase 2 adapters (``oceansentinel.preprocess.adapters``); embedders
only run the network. Frameworks are imported lazily so the PyTorch environment never imports
TensorFlow and vice versa.

* ``panns_cnn14``: PyTorch, ported CNN14 with the checkpoint's own front end; layers ``embedding``
  (official fc1 output) and ``pooled`` (global-pooled conv features).
* ``ast``: PyTorch, Hugging Face ``ASTModel``; layers ``pooler`` ((CLS + distillation)/2, HF pooler)
  and ``patch_mean`` (mean over patch tokens of the last layer).
* ``perch``: TensorFlow SavedModel (Perch 2.0 CPU); layer ``embedding`` (1536).
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Embedder:
    name = "base"
    layers: tuple[str, ...] = ()
    dims: dict[str, int] = {}

    def embed(self, inputs: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "layers": list(self.layers), "dims": self.dims}


class _TorchEmbedder(Embedder):
    def __init__(self, device: str = "cpu", precision: str = "fp32") -> None:
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        if precision not in ("fp32", "fp16"):
            raise ValueError("precision must be fp32 or fp16")
        if precision == "fp16" and device != "cuda":
            raise ValueError("fp16 autocast is only used on CUDA")
        self.device, self.precision, self.torch = device, precision, torch

    def _ctx(self):
        if self.precision == "fp16":
            if self.device != "cuda":
                raise ValueError("fp16 autocast is only used on CUDA")
            return self.torch.autocast("cuda", dtype=self.torch.float16)
        return contextlib.nullcontext()

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "device": self.device, "precision": self.precision,
                "torch": self.torch.__version__}


class PannsEmbedder(_TorchEmbedder):
    name = "panns_cnn14"
    layers = ("embedding", "pooled")
    dims = {"embedding": 2048, "pooled": 2048}

    def __init__(self, weights: Path, device: str = "cpu", precision: str = "fp32") -> None:
        super().__init__(device, precision)
        from oceansentinel.embed.panns_cnn14 import load_cnn14

        self.model = load_cnn14(str(weights), device)

    def embed(self, inputs: np.ndarray) -> dict[str, np.ndarray]:
        t = self.torch
        with t.inference_mode(), self._ctx():
            out = self.model(t.from_numpy(np.ascontiguousarray(inputs, np.float32)).to(self.device))
        return {k: out[k].float().cpu().numpy() for k in self.layers}


class ASTEmbedder(_TorchEmbedder):
    name = "ast"
    layers = ("pooler", "patch_mean")
    dims = {"pooler": 768, "patch_mean": 768}

    def __init__(self, model_dir: Path, device: str = "cpu", precision: str = "fp32") -> None:
        super().__init__(device, precision)
        from transformers import ASTModel

        self.model = ASTModel.from_pretrained(str(model_dir), local_files_only=True).eval().to(device)

    def embed(self, inputs: np.ndarray) -> dict[str, np.ndarray]:
        t = self.torch
        with t.inference_mode(), self._ctx():
            out = self.model(input_values=t.from_numpy(np.ascontiguousarray(inputs, np.float32)).to(self.device))
        h = out.last_hidden_state.float()
        return {"pooler": out.pooler_output.float().cpu().numpy(), "patch_mean": h[:, 2:].mean(dim=1).cpu().numpy()}


class PerchEmbedder(Embedder):
    """Perch 2.0 SavedModel. Must run in the TensorFlow environment (.venv-tf)."""

    name = "perch"
    layers = ("embedding",)
    dims = {"embedding": 1536}

    def __init__(self, model_dir: Path) -> None:
        import tensorflow as tf

        self.tf = tf
        self.model = tf.saved_model.load(str(model_dir))
        self.sig = self.model.signatures["serving_default"]

    def embed(self, inputs: np.ndarray) -> dict[str, np.ndarray]:
        out = self.sig(inputs=self.tf.constant(np.ascontiguousarray(inputs, np.float32)))
        return {"embedding": np.asarray(out["embedding"], dtype=np.float32)}

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "device": "cpu", "precision": "fp32", "tensorflow": self.tf.__version__,
                "outputs": sorted(self.sig.structured_outputs)}


def build_embedder(name: str, models_cfg: Mapping[str, Any], root: Path, device: str = "cpu",
                   precision: str = "fp32") -> Embedder:
    ck = root / models_cfg["checkpoint_dir"]
    if name == "panns_cnn14":
        return PannsEmbedder(ck / "panns_cnn14" / models_cfg["panns_cnn14"]["files"]["weights"], device, precision)
    if name == "ast":
        return ASTEmbedder(ck / "ast", device, precision)
    if name == "perch":
        if device != "cpu" or precision != "fp32":
            raise ValueError("Perch runs here as the CPU SavedModel in fp32 only")
        return PerchEmbedder(ck / "perch" / models_cfg["perch"]["variant"])
    raise KeyError(name)
