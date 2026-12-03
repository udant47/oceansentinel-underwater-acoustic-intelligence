"""Audio loading, metadata extraction, resampling and saving.

Library choice: ``soundfile`` (libsndfile) for I/O and ``scipy.signal.resample_poly`` for
resampling. Both are small, framework-free and install everywhere (Windows, Kaggle, Colab);
``librosa`` was avoided because it pulls in numba/llvmlite for features we don't need yet.
Backbone-specific front ends (Perch, PANNs, AST) are applied later in their own environments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"})


class AudioLoadError(RuntimeError):
    """Raised when an audio file is missing, unsupported, empty or unreadable."""


@dataclass(frozen=True)
class AudioMetadata:
    """File-level metadata read from the header without decoding samples."""

    path: str
    format: str
    subtype: str
    sample_rate: int
    channels: int
    frames: int
    duration_s: float
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AudioClip:
    """Decoded audio. ``samples`` is float32, shape ``(n,)`` if mono else ``(channels, n)``."""

    samples: np.ndarray
    sample_rate: int
    metadata: AudioMetadata | None = None
    offset_s: float = 0.0

    @property
    def duration_s(self) -> float:
        return self.samples.shape[-1] / self.sample_rate

    @property
    def num_channels(self) -> int:
        return 1 if self.samples.ndim == 1 else self.samples.shape[0]


def _check_path(path: Path) -> None:
    if not path.exists():
        raise AudioLoadError(f"Audio file not found: {path}")
    if not path.is_file():
        raise AudioLoadError(f"Not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioLoadError(f"Unsupported audio format {path.suffix!r} for {path.name}")
    if path.stat().st_size == 0:
        raise AudioLoadError(f"Audio file is empty (0 bytes): {path}")


def read_metadata(path: str | Path) -> AudioMetadata:
    """Read header metadata. Raises :class:`AudioLoadError` for missing/unsupported/corrupt files."""
    path = Path(path)
    _check_path(path)
    try:
        info = sf.info(str(path))
    except (sf.LibsndfileError, RuntimeError, TypeError) as exc:
        raise AudioLoadError(f"Corrupt or unreadable audio file {path.name}: {exc}") from exc
    return AudioMetadata(
        path=str(path), format=info.format, subtype=info.subtype, sample_rate=int(info.samplerate),
        channels=int(info.channels), frames=int(info.frames),
        duration_s=float(info.frames) / info.samplerate if info.samplerate else 0.0,
        size_bytes=path.stat().st_size,
    )


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Average channels. Accepts ``(n,)`` or ``(channels, n)``."""
    return samples if samples.ndim == 1 else samples.mean(axis=0, dtype=np.float32)


def resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resampling along the last axis (anti-aliased). No-op when rates match."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive")
    if orig_sr == target_sr:
        return samples
    g = gcd(orig_sr, target_sr)
    return resample_poly(samples, target_sr // g, orig_sr // g, axis=-1).astype(np.float32, copy=False)


def load_audio(
    path: str | Path,
    target_sr: int | None = None,
    mono: bool = True,
    offset_s: float = 0.0,
    duration_s: float | None = None,
) -> AudioClip:
    """Decode audio (optionally a segment) to float32, optionally downmix and resample.

    Reading a segment with ``offset_s``/``duration_s`` only decodes those frames, which keeps
    memory bounded for multi-hour hydrophone recordings.
    """
    meta = read_metadata(path)
    if meta.frames == 0:
        raise AudioLoadError(f"Audio file contains no samples: {path}")
    if offset_s < 0 or (duration_s is not None and duration_s <= 0):
        raise ValueError("offset_s must be >= 0 and duration_s > 0")
    start = int(round(offset_s * meta.sample_rate))
    if start >= meta.frames:
        raise AudioLoadError(f"offset {offset_s}s is beyond end of file ({meta.duration_s:.2f}s)")
    stop = None if duration_s is None else min(meta.frames, start + int(round(duration_s * meta.sample_rate)))
    try:
        data, sr = sf.read(str(path), start=start, stop=stop, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise AudioLoadError(f"Failed to decode {path}: {exc}") from exc
    samples = data.T  # (channels, n)
    samples = to_mono(samples) if mono else (samples[0] if samples.shape[0] == 1 else samples)
    if target_sr is not None:
        samples = resample(samples, sr, target_sr)
        sr = target_sr
    return AudioClip(np.ascontiguousarray(samples, dtype=np.float32), int(sr), meta, offset_s)


def iter_blocks(path: str | Path, block_s: float = 60.0, mono: bool = True) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(start_time_s, block)`` chunks of a long file without loading it fully."""
    meta = read_metadata(path)
    block = max(1, int(block_s * meta.sample_rate))
    start = 0
    try:
        for data in sf.blocks(str(path), blocksize=block, dtype="float32", always_2d=True):
            yield start / meta.sample_rate, (to_mono(data.T) if mono else data.T)
            start += data.shape[0]
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise AudioLoadError(f"Failed while streaming {path}: {exc}") from exc


def save_audio(path: str | Path, samples: np.ndarray, sample_rate: int, subtype: str = "PCM_16") -> Path:
    """Write audio. ``samples`` is ``(n,)`` or ``(channels, n)``; values are clipped to [-1, 1]."""
    path = Path(path)
    if samples.size == 0:
        raise ValueError("Refusing to write empty audio")
    if not np.all(np.isfinite(samples)):
        raise ValueError("Audio contains NaN or Inf")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(samples, -1.0, 1.0)
    sf.write(str(path), data.T if data.ndim == 2 else data, sample_rate, subtype=subtype)
    return path
