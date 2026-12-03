"""Exact and near-duplicate detection that does not rely on filenames.

* ``audio_content_hash`` hashes the *decoded* integer PCM, so the same audio stored as WAV and FLAC
  (or with different headers) gets the same hash, while the file SHA-256 catches byte-identical files.
* ``fingerprint`` computes gain-invariant spectral-change features (per-band differences of log
  energies on 1 s windows, 0.25 s hop). ``near_duplicates`` cross-correlates fingerprints over all
  time offsets (FFT) and links pairs whose normalised correlation over >= 30 s exceeds a threshold:
  crops, gain changes, re-encodes and partially overlapping excerpts are found; unrelated recordings
  from the same site are not. (A hash-shingle variant was tried first and failed on sub-hop offsets.)
* ``time_overlaps`` flags recordings from the same site whose stated time ranges overlap.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import soundfile as sf

from oceansentinel.data.manifest import Recording

BLOCK_FRAMES = 1 << 20


def audio_content_hash(path: Path) -> str:
    h = hashlib.sha256()
    with sf.SoundFile(str(path)) as f:
        h.update(f"{f.samplerate}:{f.channels}".encode())
        while True:
            block = f.read(BLOCK_FRAMES, dtype="int32", always_2d=True)
            if not len(block):
                break
            h.update(np.ascontiguousarray(block).tobytes())
    return h.hexdigest()


def band_energies(path: Path, win_s: float = 1.0, hop_s: float = 0.25, n_bands: int = 16,
                  fmin: float = 100.0, fmax: float = 8000.0) -> np.ndarray:
    """(T, n_bands) log10 band energies, streamed so long files stay memory-bounded."""
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        win, hop = int(win_s * sr), int(hop_s * sr)
        fmax = min(fmax, 0.45 * sr)
        edges = np.geomspace(fmin, fmax, n_bands + 1)
        freqs = np.fft.rfftfreq(win, 1 / sr)
        idx = np.clip(np.searchsorted(freqs, edges), 1, len(freqs) - 1)
        window = np.hanning(win).astype(np.float32)
        out: list[np.ndarray] = []
        buf = np.zeros(0, dtype=np.float32)
        while True:
            block = f.read(max(BLOCK_FRAMES, win), dtype="float32", always_2d=True)
            if len(block):
                buf = np.concatenate([buf, block.mean(axis=1)])
            n = 0 if len(buf) < win else 1 + (len(buf) - win) // hop
            if n:
                frames = np.lib.stride_tricks.sliding_window_view(buf, win)[::hop][:n]
                spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
                csum = np.concatenate([np.zeros((n, 1)), np.cumsum(spec, axis=1)], axis=1)
                e = (csum[:, idx[1:]] - csum[:, idx[:-1]]) / np.maximum(idx[1:] - idx[:-1], 1)
                out.append(np.log10(e + 1e-12).astype(np.float32))
                buf = buf[n * hop:]
            if not len(block):
                break
    return np.concatenate(out) if out else np.zeros((0, n_bands), np.float32)


def fingerprint(path: Path, n_bands: int = 8) -> np.ndarray:
    """Gain-invariant fingerprint: per-band first differences of log energies, z-scored per band.

    Shape ``(T-1, n_bands)`` at a 0.25 s hop. Differencing removes constant gain; z-scoring removes
    level differences between recordings.
    """
    e = band_energies(path, n_bands=n_bands)
    if len(e) < 3:
        return np.zeros((0, n_bands), np.float32)
    d = np.diff(e, axis=0).astype(np.float64)
    d -= d.mean(axis=0)
    d /= d.std(axis=0) + 1e-9
    return d.astype(np.float32)


def max_ncc(a: np.ndarray, b: np.ndarray, min_overlap: int) -> tuple[float, int]:
    """Max over lags of the normalised cross-correlation (averaged over bands) with >= min_overlap frames.

    Returns ``(score, lag)`` where ``lag`` is the frame offset of ``b`` relative to ``a``.
    """
    ta, tb = len(a), len(b)
    if ta < min_overlap or tb < min_overlap:
        return 0.0, 0
    n = 1 << int(np.ceil(np.log2(ta + tb)))
    lags = np.arange(-(tb - 1), ta)
    lo_a = np.maximum(lags, 0)
    hi_a = np.minimum(ta, lags + tb)
    overlap = hi_a - lo_a
    lo_b = lo_a - lags
    hi_b = hi_a - lags
    total = np.zeros(len(lags))
    for c in range(a.shape[1]):
        x, y = a[:, c].astype(np.float64), b[:, c].astype(np.float64)
        full = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)), n)
        corr = np.concatenate([full[n - (tb - 1):], full[:ta]])   # lags -(tb-1) .. ta-1
        cx = np.concatenate([[0.0], np.cumsum(x * x)])
        cy = np.concatenate([[0.0], np.cumsum(y * y)])
        denom = np.sqrt((cx[hi_a] - cx[lo_a]) * (cy[hi_b] - cy[lo_b])) + 1e-9
        total += corr / denom
    score = np.where(overlap >= min_overlap, total / a.shape[1], -1.0)
    i = int(np.argmax(score))
    return float(score[i]), int(lags[i])


@dataclass(frozen=True)
class DuplicatePair:
    a: str
    b: str
    kind: str          # exact_file | exact_audio | near_duplicate | time_overlap
    score: float


def exact_duplicates(recs: list[Recording], content_hashes: dict[str, str]) -> list[DuplicatePair]:
    pairs: list[DuplicatePair] = []
    for kind, key in (("exact_file", lambda r: r.sha256), ("exact_audio", lambda r: content_hashes.get(r.recording_id))):
        groups: dict[str, list[str]] = defaultdict(list)
        for r in recs:
            k = key(r)
            if k:
                groups[k].append(r.recording_id)
        for ids in groups.values():
            pairs += [DuplicatePair(ids[0], other, kind, 1.0) for other in ids[1:]]
    return pairs


def near_duplicates(fps: dict[str, np.ndarray], threshold: float, min_overlap_s: float = 30.0,
                    hop_s: float = 0.25, candidates: list[tuple[str, str]] | None = None) -> list[DuplicatePair]:
    """Pairs whose fingerprints correlate at some time offset with NCC >= ``threshold``.

    ``candidates`` restricts the comparison (e.g. to same-site pairs); default compares all pairs.
    A 30 s minimum overlap keeps chance correlations of unrelated recordings low.
    """
    ids = sorted(fps)
    pairs = candidates if candidates is not None else [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
    min_frames = int(min_overlap_s / hop_s)
    out = []
    for a, b in pairs:
        score, _ = max_ncc(fps[a], fps[b], min_frames)
        if score >= threshold:
            out.append(DuplicatePair(a, b, "near_duplicate", round(score, 4)))
    return sorted(out, key=lambda p: -p.score)


def _interval(r: Recording) -> tuple[datetime, datetime] | None:
    if not r.recording_start_time or not r.duration_seconds:
        return None
    try:
        start = datetime.fromisoformat(r.recording_start_time)
    except ValueError:
        return None
    return start, start + timedelta(seconds=r.duration_seconds)


def time_overlaps(recs: list[Recording]) -> list[DuplicatePair]:
    """Same site, overlapping [start, end) according to the recording metadata."""
    by_site: dict[str, list[tuple[datetime, datetime, str]]] = defaultdict(list)
    for r in recs:
        iv = _interval(r)
        if iv and r.site_id:
            by_site[r.site_id].append((iv[0].replace(tzinfo=None), iv[1].replace(tzinfo=None), r.recording_id))
    out = []
    for items in by_site.values():
        items.sort()
        for i, (s1, e1, a) in enumerate(items):
            for s2, e2, b in items[i + 1:]:
                if s2 >= e1:
                    break
                ov = (min(e1, e2) - s2).total_seconds()
                out.append(DuplicatePair(a, b, "time_overlap", round(ov, 3)))
    return out
