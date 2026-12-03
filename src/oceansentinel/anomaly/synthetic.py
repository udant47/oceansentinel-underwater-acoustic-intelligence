"""Controlled perturbations for synthetic anomaly experiments (clearly separate from real-world evaluation).

Carriers are real validation windows; the signals are the project's own synthetic generators
(``data.synthetic``). Results are never used as real-world ground truth or for threshold selection, and no
perturbed audio is written into the validation/test stores (embeddings go to a separate file).

Kinds:
* ``inject:<signal>@<snr>``: synthetic signal added to the carrier at signal-to-carrier power ratio <snr> dB.
* ``noise:<type>@<snr>``: noise added at carrier-to-noise ratio <snr> dB (recording-condition degradation).
* ``gain:<db>``: level change only (a nuisance that should NOT be anomalous).
* ``lowpass:<hz>``: band-limit by resampling through 2*hz (recording-chain change).
"""

from __future__ import annotations

import numpy as np

from oceansentinel.data.audio_io import resample
from oceansentinel.data.synthetic import click_train, colored_noise, mix_at_snr, vessel_noise, whale_upsweep

SIGNALS = ("upsweep", "whistle", "clicks", "vessel")


def fm_whistle(n: int, sr: int, f0: float = 3000.0, f1: float = 6000.0, rate_hz: float = 2.0) -> np.ndarray:
    """Sinusoidally frequency-modulated tonal (a generic synthetic whistle, not modelled on any species)."""
    t = np.arange(n) / sr
    fc, dev = (f0 + f1) / 2, (f1 - f0) / 2
    phase = 2 * np.pi * fc * t - dev / rate_hz * np.cos(2 * np.pi * rate_hz * t)
    env = np.hanning(n)
    return (0.5 * np.sin(phase) * env).astype(np.float32)


def make_signal(kind: str, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    d = n / sr
    if kind == "upsweep":
        x = whale_upsweep(d, sr, f0=rng.uniform(60, 120), f1=rng.uniform(400, 800))
    elif kind == "whistle":
        x = fm_whistle(n, sr, rng.uniform(2500, 3500), rng.uniform(5500, 7000), rng.uniform(1.0, 3.0))
    elif kind == "clicks":
        x = click_train(d, sr, rate_hz=rng.uniform(8, 25), click_freq=rng.uniform(6000, 9000))
    elif kind == "vessel":
        x = vessel_noise(d, sr, rng, blade_rate_hz=rng.uniform(4, 12))
    else:
        raise ValueError(f"unknown signal {kind!r}")
    return np.asarray(x[:n], np.float32)


def perturb(x: np.ndarray, sr: int, spec: str, rng: np.random.Generator) -> np.ndarray:
    """Apply one perturbation spec to a mono window at the backbone rate."""
    x = np.asarray(x, np.float32)
    if spec == "clean":
        return x.copy()
    kind, _, arg = spec.partition(":")
    if kind == "inject":
        sig, _, snr = arg.partition("@")
        # mix_at_snr(a, b, r) adds b so that power(a)/power(b) = r dB; carrier/signal = -snr
        return mix_at_snr(x, make_signal(sig, len(x), sr, rng), -float(snr))
    if kind == "noise":
        typ, _, snr = arg.partition("@")
        noise = {"white": lambda: colored_noise(len(x) / sr, sr, 0.0, rng), "pink": lambda: colored_noise(len(x) / sr, sr, 1.0, rng),
                 "vessel": lambda: vessel_noise(len(x) / sr, sr, rng)}[typ]()[: len(x)]
        return mix_at_snr(x, noise, float(snr))
    if kind == "gain":
        return (x * 10 ** (float(arg) / 20)).astype(np.float32)
    if kind == "lowpass":
        hz = float(arg)
        y = resample(resample(x, sr, int(2 * hz)), int(2 * hz), sr)
        return np.asarray(y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y))), np.float32)
    raise ValueError(f"unknown perturbation {spec!r}")


def default_specs(snrs=(-10, 0, 5, 10, 20), noise_snrs=(20, 10, 5, 0)) -> dict[str, list[str]]:
    """Perturbations per carrier type. Background carriers get injections; SRKW-call carriers get noise only."""
    nuis = ["gain:-10", "gain:10", "lowpass:4000", "lowpass:8000"]
    noise = [f"noise:{t}@{s}" for t in ("white", "vessel") for s in noise_snrs]
    inj = [f"inject:{g}@{s}" for g in SIGNALS for s in snrs]
    return {"background": ["clean", *inj, *noise, *nuis], "srkw": ["clean", *noise, *nuis]}
