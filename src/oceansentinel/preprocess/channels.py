"""Stereo channel analysis and per-recording channel selection.

Averaging two channels is only safe when they are strongly positively correlated. If they are
anti-phase the average cancels signal; if one channel is much quieter (dead/disconnected element)
the average dilutes the useful one. The policy is decided per recording from measured statistics
and recorded in metadata; the original file is never modified.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import soundfile as sf

METHODS = ("left", "right", "mean", "energy_select", "first")


@dataclass(frozen=True)
class ChannelStats:
    channels: int
    identical: bool
    correlation: float            # Pearson correlation L vs R (nan for mono)
    rms_db: tuple[float, ...]     # per-channel RMS in dBFS
    level_diff_db: float          # |L - R| RMS difference
    downmix_gain_db: float        # RMS(mean) vs mean of channel RMS: 0 dB identical, -3 dB uncorrelated, -inf anti-phase

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def analyse(data: np.ndarray, identical_tolerance: float = 0.0) -> ChannelStats:
    """Statistics for a ``(frames, channels)`` float array."""
    if data.ndim == 1 or data.shape[1] == 1:
        x = data.reshape(-1)
        return ChannelStats(1, True, float("nan"), (_db(float(np.sqrt(np.mean(x ** 2)))),), 0.0, 0.0)
    left, right = data[:, 0].astype(np.float64), data[:, 1].astype(np.float64)
    rms = [float(np.sqrt(np.mean(c ** 2))) for c in (left, right)]
    identical = bool(np.max(np.abs(left - right)) <= identical_tolerance) if left.size else True
    if np.std(left) > 0 and np.std(right) > 0:
        corr = float(np.corrcoef(left, right)[0, 1])
    else:
        corr = float("nan")
    mix = float(np.sqrt(np.mean(((left + right) / 2) ** 2)))
    gain = _db(mix) - _db(float(np.mean(rms))) if np.mean(rms) > 0 else 0.0
    return ChannelStats(2, identical, corr, (_db(rms[0]), _db(rms[1])), abs(_db(rms[0]) - _db(rms[1])), gain)


def analyse_file(path: Path, seconds: float = 120.0, segments: int = 4, identical_tolerance: float = 0.0,
                 chunk: int = 1 << 18) -> ChannelStats:
    """Streaming version of :func:`analyse` over ``segments`` evenly spaced excerpts totalling ``seconds``.

    Mono files return immediately from the header. Stereo statistics are accumulated chunk by chunk
    (sums of L, R, L^2, R^2, LR), so memory stays at one chunk instead of the whole excerpt.
    """
    with sf.SoundFile(str(path)) as f:
        if f.channels == 1:
            x = f.read(min(f.frames, int(10 * f.samplerate)), dtype="float32")
            return analyse(x)
        n = f.frames
        seg = max(1, int(seconds * f.samplerate / segments))
        acc = np.zeros(5)
        cnt, max_diff = 0, 0.0
        for k in range(segments):
            start = int(k * max(0, n - seg) / max(1, segments - 1)) if segments > 1 else 0
            f.seek(start)
            left_to_read = min(seg, n - start)
            while left_to_read > 0:
                d = f.read(min(chunk, left_to_read), dtype="float32", always_2d=True)
                if not len(d):
                    break
                left_to_read -= len(d)
                l, r = d[:, 0].astype(np.float64), d[:, 1].astype(np.float64)
                acc += (l.sum(), r.sum(), (l * l).sum(), (r * r).sum(), (l * r).sum())
                cnt += len(d)
                max_diff = max(max_diff, float(np.max(np.abs(l - r))))
    if cnt == 0:
        return ChannelStats(2, True, float("nan"), (-240.0, -240.0), 0.0, 0.0)
    sl, sr_, sll, srr, slr = acc / cnt
    var_l, var_r = sll - sl * sl, srr - sr_ * sr_
    corr = float((slr - sl * sr_) / np.sqrt(var_l * var_r)) if var_l > 0 and var_r > 0 else float("nan")
    rms = (np.sqrt(sll), np.sqrt(srr))
    mix = np.sqrt((sll + srr + 2 * slr) / 4)
    gain = _db(mix) - _db(float(np.mean(rms))) if np.mean(rms) > 0 else 0.0
    return ChannelStats(2, max_diff <= identical_tolerance * 2.0 ** -31, corr, (_db(rms[0]), _db(rms[1])),
                        abs(_db(rms[0]) - _db(rms[1])), gain)


def choose_method(stats: ChannelStats, cfg: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(method, reason)`` according to the configured policy."""
    policy = cfg.get("policy", "auto")
    if stats.channels == 1:
        return "first", "mono"
    if policy != "auto":
        if policy not in METHODS:
            raise ValueError(f"Unknown channel policy {policy!r}")
        return policy, "configured"
    if stats.identical:
        return "first", "channels identical"
    if not np.isnan(stats.correlation) and stats.correlation < cfg.get("anti_phase_corr", -0.3):
        return "energy_select", f"anti-phase (corr {stats.correlation:.2f}); averaging would cancel"
    if stats.level_diff_db > cfg.get("energy_select_db", 6.0):
        return "energy_select", f"channel levels differ by {stats.level_diff_db:.1f} dB"
    if np.isnan(stats.correlation) or stats.correlation < cfg.get("coherent_corr", 0.5):
        # Weakly correlated channels are independent sensors: averaging mixes two different sound fields
        # and lowered vessel-passage contrast in Experiment A, so keep the louder channel.
        return "energy_select", f"independent channels (corr {stats.correlation:.2f})"
    return "mean", f"coherent channels (corr {stats.correlation:.2f}, level diff {stats.level_diff_db:.1f} dB)"


def apply(data: np.ndarray, method: str, stats: ChannelStats | None = None) -> np.ndarray:
    """``(frames, channels)`` or ``(frames,)`` -> mono ``(frames,)`` float32."""
    if data.ndim == 1:
        return data.astype(np.float32, copy=False)
    if data.shape[1] == 1 or method == "first" or method == "left":
        return np.ascontiguousarray(data[:, 0], dtype=np.float32)
    if method == "right":
        return np.ascontiguousarray(data[:, 1], dtype=np.float32)
    if method == "mean":
        return data.mean(axis=1, dtype=np.float64).astype(np.float32)
    if method == "energy_select":
        if stats is not None and len(stats.rms_db) > 1:
            idx = int(np.argmax(stats.rms_db))
        else:
            idx = int(np.argmax(np.sqrt(np.mean(data.astype(np.float64) ** 2, axis=0))))
        return np.ascontiguousarray(data[:, idx], dtype=np.float32)
    raise ValueError(f"Unknown channel method {method!r}")
