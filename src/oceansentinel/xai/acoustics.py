"""Simple, transparent call-level acoustic descriptors (signal processing, no model) used to compare annotated
SRKW and humpback calls. They describe the audio; they do not explain the model by themselves."""

from __future__ import annotations

import numpy as np
from scipy.signal import stft


def call_descriptors(x: np.ndarray, sr: int, call: tuple[float, float], context_s: float = 1.0,
                     fmin: float = 300.0, fmax: float = 8000.0, seg_start: float = 0.0) -> dict[str, float]:
    """Descriptors of one annotated call inside ``x`` (which starts at ``seg_start`` seconds).

    dominant_hz: median of the per-frame peak frequency within [fmin, fmax];
    sweep_hz: 10-90 % range of that peak track (frequency modulation extent);
    centroid_hz / bandwidth_hz: power-weighted mean / std of frequency in [fmin, fmax];
    harmonic_peaks: number of integer multiples (2-6) of the dominant frequency whose median power is
    >= 6 dB above the band's median power;
    snr_db: call-band power during the call vs the surrounding context."""
    x = np.asarray(x, np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("invalid audio")
    a, b = call
    if b <= a:
        raise ValueError("empty call interval")
    f, t, Z = stft(x, sr, nperseg=1024, noverlap=768)
    P = np.abs(Z) ** 2
    t = t + seg_start
    band = (f >= fmin) & (f <= min(fmax, sr / 2))
    inside = (t >= a) & (t <= b)
    ctx = ((t >= a - context_s) & (t < a)) | ((t > b) & (t <= b + context_s))
    if inside.sum() < 2:
        raise ValueError("call shorter than two STFT frames")
    Pc = P[np.ix_(band, inside)]
    fb = f[band]
    peak = fb[Pc.argmax(0)]
    w = Pc.sum(1)
    cen = float((fb * w).sum() / w.sum())
    dom = float(np.median(peak))
    med = np.median(Pc, axis=1)
    floor = np.median(med)
    harm = 0
    for h in range(2, 7):
        fh = dom * h
        if fh > fb[-1]:
            break
        sel = np.abs(fb - fh) <= 0.05 * fh
        if sel.any() and 10 * np.log10(med[sel].max() / floor + 1e-20) >= 6:
            harm += 1
    snr = 10 * np.log10(P[np.ix_(band, inside)].mean() / (P[np.ix_(band, ctx)].mean() + 1e-20)) if ctx.any() else np.nan
    return {"duration_s": b - a, "dominant_hz": dom, "sweep_hz": float(np.percentile(peak, 90) - np.percentile(peak, 10)),
            "centroid_hz": cen, "bandwidth_hz": float(np.sqrt((w * (fb - cen) ** 2).sum() / w.sum())),
            "harmonic_peaks": harm, "snr_db": float(snr)}
