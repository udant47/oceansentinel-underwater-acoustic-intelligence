"""Deterministic synthetic underwater-like audio for tests and smoke runs.

These signals are crude stand-ins (tonal upsweeps, click trains, propeller-modulated broadband
noise, coloured ambient noise). They exist to exercise the pipeline end to end with known ground
truth; they are NOT a substitute for real recordings and must never be reported as evaluation data.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, chirp, sosfilt

from oceansentinel.data.audio_io import save_audio

SYNTHETIC_CLASSES = ("whale_upsweep", "dolphin_clicks", "vessel_noise", "ambient")


def _n(duration_s: float, sr: int) -> int:
    if duration_s < 0 or sr <= 0:
        raise ValueError("duration_s must be >= 0 and sr > 0")
    return int(round(duration_s * sr))


def silence(duration_s: float, sr: int) -> np.ndarray:
    return np.zeros(_n(duration_s, sr), dtype=np.float32)


def tone(freq_hz: float, duration_s: float, sr: int, amp: float = 0.5) -> np.ndarray:
    if not 0 < freq_hz < sr / 2:
        raise ValueError("freq_hz must be in (0, Nyquist)")
    t = np.arange(_n(duration_s, sr)) / sr
    return (amp * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)


def colored_noise(duration_s: float, sr: int, exponent: float, rng: np.random.Generator,
                  amp: float = 0.1) -> np.ndarray:
    """Noise with power spectrum ~ 1/f**exponent (0 white, 1 pink, 2 brown). Normalised to ``amp`` RMS."""
    n = _n(duration_s, sr)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    f[0] = f[1] if n > 1 else 1.0
    x = np.fft.irfft(spec / f ** (exponent / 2), n)
    return (amp * x / (np.sqrt(np.mean(x**2)) + 1e-12)).astype(np.float32)


def whale_upsweep(duration_s: float, sr: int, f0: float = 50.0, f1: float = 250.0, amp: float = 0.5) -> np.ndarray:
    """Baleen-whale-like tonal upsweep with a smooth Hann envelope."""
    n = _n(duration_s, sr)
    t = np.arange(n) / sr
    x = chirp(t, f0=f0, t1=max(duration_s, 1e-9), f1=min(f1, sr / 2 * 0.9), method="quadratic")
    return (amp * x * np.hanning(n)).astype(np.float32)


def click_train(duration_s: float, sr: int, rate_hz: float = 20.0, click_freq: float = 8000.0,
                amp: float = 0.6) -> np.ndarray:
    """Odontocete-like echolocation click train: short Gaussian-windowed tone bursts."""
    n = _n(duration_s, sr)
    out = np.zeros(n, dtype=np.float32)
    fc = min(click_freq, sr / 2 * 0.8)
    half = max(2, int(0.0005 * sr))
    t = np.arange(-half, half) / sr
    click = amp * np.exp(-0.5 * (t / (half / sr / 3)) ** 2) * np.sin(2 * np.pi * fc * t)
    for start in np.arange(0, n - 2 * half, max(1, int(sr / rate_hz))):
        out[start:start + 2 * half] += click.astype(np.float32)
    return out


def vessel_noise(duration_s: float, sr: int, rng: np.random.Generator, blade_rate_hz: float = 8.0,
                 shaft_hz: float = 60.0, amp: float = 0.3) -> np.ndarray:
    """Ship-like noise: low-passed broadband cavitation, amplitude-modulated at blade rate, plus tonals."""
    n = _n(duration_s, sr)
    t = np.arange(n) / sr
    broadband = colored_noise(duration_s, sr, 1.0, rng, amp=1.0)
    sos = butter(4, min(1000.0, sr / 2 * 0.9), btype="low", fs=sr, output="sos")
    broadband = sosfilt(sos, broadband)
    modulation = 1.0 + 0.6 * np.sin(2 * np.pi * blade_rate_hz * t)
    tonals = sum(np.sin(2 * np.pi * shaft_hz * k * t) / k for k in range(1, 5))
    x = broadband * modulation + 0.3 * tonals
    return (amp * x / (np.max(np.abs(x)) + 1e-12)).astype(np.float32)


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add ``noise`` scaled so that the signal-to-noise ratio equals ``snr_db``."""
    if signal.shape != noise.shape:
        raise ValueError("signal and noise must have the same shape")
    ps, pn = np.mean(signal**2), np.mean(noise**2)
    if pn == 0:
        return signal.copy()
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10))) if ps > 0 else 1.0
    return (signal + scale * noise).astype(np.float32)


@dataclass(frozen=True)
class SyntheticEvent:
    label: str
    onset_s: float
    offset_s: float


def generate_example(label: str, duration_s: float, sr: int, rng: np.random.Generator,
                     snr_db: float = 10.0) -> np.ndarray:
    """One labelled clip: class signal mixed into pink ambient noise at ``snr_db``."""
    ambient = colored_noise(duration_s, sr, 1.0, rng, amp=0.05)
    if label == "ambient":
        return ambient
    makers = {
        "whale_upsweep": lambda: whale_upsweep(duration_s, sr, f0=rng.uniform(40, 80), f1=rng.uniform(180, 300)),
        "dolphin_clicks": lambda: click_train(duration_s, sr, rate_hz=rng.uniform(10, 40)),
        "vessel_noise": lambda: vessel_noise(duration_s, sr, rng, blade_rate_hz=rng.uniform(4, 12)),
    }
    if label not in makers:
        raise ValueError(f"Unknown synthetic class {label!r}; choose from {SYNTHETIC_CLASSES}")
    return mix_at_snr(makers[label](), ambient, snr_db)


def generate_scene(duration_s: float, sr: int, events: list[SyntheticEvent], seed: int = 0) -> np.ndarray:
    """A long recording with events placed at known times (ground truth for event detection tests)."""
    rng = np.random.default_rng(seed)
    out = colored_noise(duration_s, sr, 1.0, rng, amp=0.05)
    for ev in events:
        if not 0 <= ev.onset_s < ev.offset_s <= duration_s:
            raise ValueError(f"Event {ev} outside scene bounds")
        a, b = _n(ev.onset_s, sr), _n(ev.offset_s, sr)
        seg = generate_example(ev.label, (b - a) / sr, sr, rng, snr_db=20.0)
        out[a:a + seg.size] += seg[: b - a]
    return out


def write_synthetic_dataset(out_dir: Path, sr: int, per_class: int = 3, duration_s: float = 5.0,
                            seed: int = 42) -> Path:
    """Write a tiny labelled WAV set plus ``manifest.csv``. Returns the manifest path."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "sample_rate", "duration_s", "seed", "synthetic"])
        for label in SYNTHETIC_CLASSES:
            for i in range(per_class):
                p = save_audio(out_dir / label / f"{label}_{i:03d}.wav",
                               generate_example(label, duration_s, sr, rng), sr)
                w.writerow([p.relative_to(out_dir).as_posix(), label, sr, duration_s, seed, True])
    return manifest
