"""Amplitude normalisation strategies.

Normalisation changes only the array fed to a model; the gain applied and the original levels are
returned so intensity information stays in metadata. ``recording_rms`` uses one gain per recording
(computed over the whole file), which keeps relative loudness between windows of the same
recording; per-window normalisation removes it and is offered only for comparison.
Loudness standards such as EBU R128 / LUFS weight frequencies for human hearing and are not
meaningful for hydrophone data, so they are deliberately not implemented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRATEGIES = ("none", "peak", "rms", "recording_rms")


@dataclass(frozen=True)
class GainInfo:
    strategy: str
    gain_db: float
    original_peak_dbfs: float
    original_rms_dbfs: float


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def levels(x: np.ndarray) -> tuple[float, float]:
    """(peak, rms) linear."""
    if x.size == 0:
        return 0.0, 0.0
    x64 = x.astype(np.float64)
    return float(np.max(np.abs(x64))), float(np.sqrt(np.mean(x64 ** 2)))


def normalize(x: np.ndarray, strategy: str, *, peak_target: float = 0.95, rms_target_dbfs: float = -30.0,
              recording_rms: float | None = None) -> tuple[np.ndarray, GainInfo]:
    """Return the normalised copy of ``x`` and the gain that was applied."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown normalisation strategy {strategy!r}")
    peak, rms = levels(x)
    if strategy == "none":
        gain = 1.0
    elif strategy == "peak":
        gain = peak_target / peak if peak > 0 else 1.0
    elif strategy == "rms":
        gain = 10 ** (rms_target_dbfs / 20) / rms if rms > 0 else 1.0
    else:
        if recording_rms is None:
            raise ValueError("recording_rms strategy needs the recording-level RMS")
        gain = 10 ** (rms_target_dbfs / 20) / recording_rms if recording_rms > 0 else 1.0
    y = (x.astype(np.float32) * np.float32(gain)) if gain != 1.0 else x.astype(np.float32, copy=False)
    return y, GainInfo(strategy, _db(gain), _db(peak), _db(rms))


def perch_hoplite_normalize(frames: np.ndarray, target_peak: float = 0.25) -> np.ndarray:
    """Exact reimplementation of ``perch_hoplite.zoo.zoo_interface.EmbeddingModel.normalize_audio``:
    subtract the per-frame mean, divide by the per-frame peak (if > 0), multiply by ``target_peak``."""
    f = frames.astype(np.float32).copy()
    f -= np.mean(f, axis=-1, keepdims=True)
    peak = np.max(np.abs(f), axis=-1, keepdims=True)
    f = np.divide(f, peak, out=f, where=(peak > 0.0))
    return f * np.float32(target_peak)
