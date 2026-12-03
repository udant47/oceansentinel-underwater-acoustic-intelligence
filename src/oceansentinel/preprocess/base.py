"""Backbone input specifications and the shared waveform -> windows step.

Each backbone declares its own sample rate and window length (they differ: Perch and PANNs
use 32 kHz, AST uses 16 kHz with ~10.24 s windows), so nothing here assumes a single format.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from oceansentinel.data.audio_io import AudioClip, resample, to_mono


@dataclass(frozen=True)
class BackboneInputSpec:
    name: str
    framework: str
    sample_rate: int
    window_seconds: float
    hop_seconds: float
    input: str
    embedding_dim: int
    normalize: str = "none"

    @classmethod
    def from_config(cls, backbone: Mapping[str, Any]) -> "BackboneInputSpec":
        hop = float(backbone.get("hop_seconds", backbone["window_seconds"]))
        if hop <= 0 or float(backbone["window_seconds"]) <= 0:
            raise ValueError("window_seconds and hop_seconds must be > 0")
        return cls(
            name=str(backbone["name"]), framework=str(backbone["framework"]),
            sample_rate=int(backbone["sample_rate"]), window_seconds=float(backbone["window_seconds"]),
            hop_seconds=hop, input=str(backbone.get("input", "waveform")),
            embedding_dim=int(backbone["embedding_dim"]), normalize=str(backbone.get("normalize", "none")),
        )

    @property
    def window_samples(self) -> int:
        return int(round(self.window_seconds * self.sample_rate))

    @property
    def hop_samples(self) -> int:
        return int(round(self.hop_seconds * self.sample_rate))


class WaveformTransform(Protocol):
    """Interface for later preprocessing steps (filters, denoising, augmentation)."""

    def __call__(self, samples: np.ndarray, sample_rate: int) -> np.ndarray: ...


def peak_normalize(samples: np.ndarray, target: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    return samples if peak == 0 else (samples * (target / peak)).astype(np.float32)


def prepare_waveform(clip: AudioClip, spec: BackboneInputSpec,
                     transforms: tuple[WaveformTransform, ...] = ()) -> np.ndarray:
    """Mono, resample to the backbone rate, apply optional transforms, then normalise."""
    x = resample(to_mono(clip.samples), clip.sample_rate, spec.sample_rate)
    for t in transforms:
        x = t(x, spec.sample_rate)
    if spec.normalize == "peak":
        x = peak_normalize(x)
    elif spec.normalize != "none":
        raise ValueError(f"Unknown normalize mode {spec.normalize!r}")
    return x.astype(np.float32, copy=False)


@dataclass(frozen=True)
class Windows:
    frames: np.ndarray        # (n_windows, window_samples), float32
    start_s: np.ndarray       # (n_windows,)
    end_s: np.ndarray         # (n_windows,) end of real (unpadded) audio in each window
    sample_rate: int


def frame_signal(x: np.ndarray, sample_rate: int, window_s: float, hop_s: float,
                 pad_last: bool = True, min_fraction: float = 0.25) -> Windows:
    """Split a 1-D signal into fixed-length overlapping windows.

    Short signals are zero-padded to one window. A trailing partial window is kept (zero padded)
    when ``pad_last`` and it contains at least ``min_fraction`` of a window of real audio.
    """
    if x.ndim != 1:
        raise ValueError("frame_signal expects a 1-D mono signal")
    win, hop = int(round(window_s * sample_rate)), int(round(hop_s * sample_rate))
    if win <= 0 or hop <= 0:
        raise ValueError("window and hop must be positive")
    n = x.size
    if n == 0:
        empty = np.zeros((0, win), dtype=np.float32)
        return Windows(empty, np.zeros(0), np.zeros(0), sample_rate)
    n_full = 0 if n < win else 1 + (n - win) // hop
    covered = (n_full - 1) * hop + win if n_full else 0
    tail = n - (n_full * hop if n_full else 0)
    add_tail = n_full == 0 or (pad_last and covered < n and tail >= min_fraction * win)
    padded_len = (n_full * hop + win) if add_tail else n
    xp = x if padded_len <= n else np.pad(x, (0, padded_len - n))
    frames = sliding_window_view(xp, win)[::hop][: n_full + int(add_tail)]
    starts = np.arange(frames.shape[0]) * hop
    ends = np.minimum(starts + win, n)
    return Windows(np.ascontiguousarray(frames, dtype=np.float32), starts / sample_rate, ends / sample_rate,
                   sample_rate)
