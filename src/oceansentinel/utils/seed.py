"""Reproducibility helpers. Frameworks are seeded only if already importable; none are required."""

from __future__ import annotations

import importlib.util
import os
import random

import numpy as np

from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)


def set_seed(seed: int, deterministic: bool = False) -> dict[str, bool]:
    """Seed Python, NumPy and, when installed, PyTorch and TensorFlow.

    Args:
        seed: Non-negative integer seed.
        deterministic: Request deterministic GPU kernels (slower; some ops may raise).

    Returns:
        Mapping of framework name -> whether it was seeded.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)  # affects subprocesses only
    random.seed(seed)
    np.random.seed(seed)
    seeded = {"python": True, "numpy": True, "torch": False, "tensorflow": False}

    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        seeded["torch"] = True

    if importlib.util.find_spec("tensorflow") is not None:
        import tensorflow as tf

        tf.random.set_seed(seed)
        if deterministic:
            tf.config.experimental.enable_op_determinism()
        seeded["tensorflow"] = True

    log.debug("Seeded frameworks", extra={"seed": seed, "seeded": seeded})
    return seeded


def numpy_rng(seed: int) -> np.random.Generator:
    """Return an independent NumPy Generator; prefer this over the global RNG in new code."""
    return np.random.default_rng(seed)
