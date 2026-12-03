"""Time-frequency regions, masking and the Perch spatial grid (numpy / scipy only).

Masking happens on the STFT of the 32 kHz model-input waveform (before Perch's own front end), followed by
inverse STFT, so every perturbed input is a valid waveform that goes through the *complete* deployed model
(normalisation -> Perch front end -> network -> linear head). Fill strategies:

* ``zero``: masked bins set to 0 (creates spectral holes, an unnatural pattern).
* ``noise_floor``: masked bins replaced by the per-frequency background magnitude of the same window (a low
  percentile of the magnitudes over time), keeping the phase. Pre-registered default.
* ``local_mean``: masked bins replaced by the mean magnitude of the same frequencies in the +/- 1 s
  neighbourhood outside the masked time span.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import istft, stft


def mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)


def inv_mel(m):
    return 700.0 * (10 ** (np.asarray(m, float) / 2595.0) - 1.0)


@dataclass(frozen=True)
class Grid:
    """Time cells x mel-equal frequency bands over one window."""

    duration_s: float = 5.0
    time_cells: int = 16
    freq_bands: int = 8
    fmin: float = 60.0
    fmax: float = 16000.0

    def time_edges(self) -> np.ndarray:
        return np.linspace(0.0, self.duration_s, self.time_cells + 1)

    def freq_edges(self) -> np.ndarray:
        """Hz edges of mel-equal bands; band 0 starts at 0 Hz (Perch's lowest bin also collects < fmin)."""
        e = inv_mel(np.linspace(mel(self.fmin), mel(self.fmax), self.freq_bands + 1))
        e[0] = 0.0
        return e

    def cells(self):
        te, fe = self.time_edges(), self.freq_edges()
        return [(i, j, (te[i], te[i + 1]), (fe[j], fe[j + 1])) for i in range(self.time_cells) for j in range(self.freq_bands)]


def check_waveform(x, n: int | None = None) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("expected a non-empty 1-D waveform")
    if n is not None and x.size != n:
        raise ValueError(f"expected {n} samples, got {x.size}")
    if not np.isfinite(x).all():
        raise ValueError("waveform contains NaN/inf")
    return x


class STFTMasker:
    """STFT -> region fill -> inverse STFT for one window."""

    def __init__(self, x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256, floor_pct: float = 20.0) -> None:
        self.x = check_waveform(x)
        self.sr, self.n_fft, self.hop, self.n = sr, n_fft, hop, len(self.x)
        self.f, self.t, self.Z = stft(self.x, sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="even", padded=True)
        self.mag, self.phase = np.abs(self.Z), np.exp(1j * np.angle(self.Z))
        self.floor = np.percentile(self.mag, floor_pct, axis=1, keepdims=True)

    def _istft(self, M: np.ndarray) -> np.ndarray:
        _, y = istft(M * self.phase, self.sr, nperseg=self.n_fft, noverlap=self.n_fft - self.hop, boundary=True)
        y = y[: self.n]
        if len(y) < self.n:
            y = np.pad(y, (0, self.n - len(y)))
        return y.astype(np.float32)

    def region_mask(self, regions) -> np.ndarray:
        """Boolean (freq, time) mask for a list of ((t0, t1), (f0, f1)) regions."""
        m = np.zeros(self.mag.shape, bool)
        for (t0, t1), (f0, f1) in regions:
            m[np.ix_((self.f >= f0) & (self.f < f1), (self.t >= t0) & (self.t < t1))] = True
        return m

    def fill(self, mask: np.ndarray, how: str = "noise_floor") -> np.ndarray:
        M = self.mag.copy()
        if how == "zero":
            M[mask] = 0.0
        elif how == "noise_floor":
            M = np.where(mask, np.broadcast_to(self.floor, M.shape), M)
        elif how == "local_mean":
            masked_t = mask.any(0)
            for fi in np.where(mask.any(1))[0]:
                tt = np.where(mask[fi])[0]
                lo, hi = self.t[tt].min() - 1.0, self.t[tt].max() + 1.0
                ctx = (self.t >= lo) & (self.t <= hi) & ~masked_t
                M[fi, tt] = M[fi, ctx].mean() if ctx.any() else self.floor[fi, 0]
        else:
            raise ValueError(f"unknown fill {how!r}")
        return self._istft(M)

    def roundtrip(self) -> np.ndarray:
        return self._istft(self.mag)

    def apply(self, regions, how: str = "noise_floor") -> np.ndarray:
        return self.fill(self.region_mask(regions), how)


def cam_to_grid(cam: np.ndarray, freq_bands: int) -> np.ndarray:
    """Expand a (time, f_cam) map to (time, freq_bands) when the bands nest the CAM frequency cells."""
    t, f = cam.shape
    if freq_bands % f:
        raise ValueError("freq bands must nest the CAM cells")
    return np.repeat(cam, freq_bands // f, axis=1) / (freq_bands // f)
