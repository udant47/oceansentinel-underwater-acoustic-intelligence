"""Streaming audio quality control at recording and window level.

One decode pass per recording produces 100 ms frame statistics (RMS, peak, mean, clipped and
non-finite sample counts, repeated-sample dropouts) and 1 s band energies. Recording and window QC
are aggregated from those frames, so window QC costs no extra decoding and memory stays bounded for
30-minute stereo files.

Status levels: ``invalid`` (unusable: undecodable, non-finite, digital silence, heavy clipping),
``warning`` (usable but noteworthy), ``valid``. ``uncertain`` is assigned at window level when the
window touches an uncertain/excluded annotation. Low amplitude alone never makes audio invalid:
quiet ocean is normal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import soundfile as sf

from oceansentinel.preprocess import channels as ch


@dataclass
class FrameStats:
    sample_rate: int
    frame_s: float
    rms: np.ndarray          # (F,) linear
    peak: np.ndarray
    mean: np.ndarray
    clipped: np.ndarray      # (F,) counts
    nonfinite: np.ndarray
    dropout: np.ndarray      # (F,) bool: frame inside a run of identical samples >= dropout_min_s
    n_per_frame: np.ndarray  # samples per frame (last may be short)
    band_edges: list[tuple[float, float]]
    band_energy: np.ndarray  # (S, B) mean power per band per second

    @property
    def duration_s(self) -> float:
        return float(self.n_per_frame.sum() / self.sample_rate)


def _db(x: np.ndarray | float) -> np.ndarray | float:
    return 20 * np.log10(np.maximum(x, 1e-12))


def frame_stats(path: Path, method: str, cstats: ch.ChannelStats | None, cfg: Mapping[str, Any],
                block_s: float = 60.0) -> FrameStats:
    frame_s = float(cfg["silence_frame_s"])
    clip_t = float(cfg["clip_threshold"])
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        nf = max(1, int(round(frame_s * sr)))
        sec = sr
        bands = [(lo, min(hi, sr / 2)) for lo, hi in cfg["bands_hz"] if lo < sr / 2]
        freqs = np.fft.rfftfreq(sec, 1 / sr)
        masks = [(freqs >= lo) & (freqs < hi) for lo, hi in bands]
        # Block = block_s seconds, capped at max_block_samples so 250 kHz files do not need 8x the
        # memory of 32 kHz ones; always a whole number of seconds to keep 1 s frames aligned.
        max_samples = int(cfg.get("max_block_samples", 2_000_000))
        block = max(sec, min(int(block_s) * sec, (max_samples // sec) * sec))
        out: dict[str, list[np.ndarray]] = {k: [] for k in ("rms", "peak", "mean", "clip", "nonf", "n", "band")}
        drop_samples = int(float(cfg["dropout_min_s"]) * sr)
        dropout_flags: list[np.ndarray] = []
        while True:
            data = f.read(block, dtype="float32", always_2d=True)
            if not len(data):
                break
            x = ch.apply(data, method, cstats)
            finite = np.isfinite(x)
            nonf = ~finite
            x = np.where(finite, x, 0.0).astype(np.float32)
            n = len(x)
            k = int(np.ceil(n / nf))
            pad = k * nf - n
            xp = np.pad(x, (0, pad)).reshape(k, nf).astype(np.float64)
            cnt = np.full(k, nf)
            cnt[-1] = nf - pad
            out["rms"].append(np.sqrt((xp ** 2).sum(axis=1) / cnt))
            out["peak"].append(np.abs(xp).max(axis=1))
            out["mean"].append(xp.sum(axis=1) / cnt)
            out["clip"].append((np.abs(xp) >= clip_t).sum(axis=1))
            out["nonf"].append(np.pad(nonf, (0, pad)).reshape(k, nf).sum(axis=1))
            out["n"].append(cnt)
            # dropouts: runs of identical consecutive samples (stuck/zeroed stream)
            same = np.concatenate([[False], x[1:] == x[:-1]])
            flags = np.zeros(k, bool)
            if same.any() and drop_samples > 1:
                d = np.diff(np.concatenate([[0], same.astype(np.int8), [0]]))
                starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
                for s0, e0 in zip(starts, ends):
                    if e0 - s0 >= drop_samples:
                        flags[s0 // nf: (e0 - 1) // nf + 1] = True
            dropout_flags.append(flags)
            # 1 s band energies
            ks = n // sec
            if ks:
                spec = np.abs(np.fft.rfft(x[: ks * sec].reshape(ks, sec) * np.hanning(sec), axis=1)) ** 2
                out["band"].append(np.stack([spec[:, m].mean(axis=1) if m.any() else np.zeros(ks)
                                             for m in masks], axis=1))
    cat = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items() if k != "band"}
    band = np.concatenate(out["band"]) if out["band"] else np.zeros((0, len(bands)))
    return FrameStats(sr, frame_s, cat["rms"], cat["peak"], cat["mean"], cat["clip"], cat["nonf"],
                      np.concatenate(dropout_flags) if dropout_flags else np.zeros(0, bool),
                      cat["n"], bands, band)


def summarize(fs: FrameStats, cfg: Mapping[str, Any], start_s: float = 0.0, end_s: float | None = None) -> dict[str, Any]:
    """QC metrics and status for ``[start_s, end_s)`` (whole recording by default)."""
    a = int(round(start_s / fs.frame_s))
    b = len(fs.rms) if end_s is None else min(len(fs.rms), int(np.ceil(end_s / fs.frame_s - 1e-9)))
    sl = slice(a, max(a + 1, b))
    n = fs.n_per_frame[sl].astype(np.float64)
    total = n.sum()
    if total == 0:
        return {"qc_status": "invalid", "qc_reasons": "EMPTY"}
    power = (fs.rms[sl] ** 2 * n).sum() / total
    mean = (fs.mean[sl] * n).sum() / total
    rms_db = _db(fs.rms[sl])
    silent = rms_db < float(cfg["silence_dbfs"])
    jumps = np.abs(np.diff(rms_db[~silent])) if (~silent).sum() > 1 else np.zeros(0)
    m = {
        "duration_s": round(float(total / fs.sample_rate), 4),
        "peak": round(float(fs.peak[sl].max()), 6),
        "peak_dbfs": round(float(_db(fs.peak[sl].max())), 2),
        "rms_dbfs": round(float(_db(np.sqrt(power))), 2),
        "mean": float(mean),
        "std": float(np.sqrt(max(power - mean ** 2, 0.0))),
        "dc_offset": round(float(mean), 6),
        "clip_ratio": float(fs.clipped[sl].sum() / total),
        "silence_ratio": round(float((silent * n).sum() / total), 4),
        "nonfinite": int(fs.nonfinite[sl].sum()),
        "dropout_frames": int(fs.dropout[sl].sum()),
        "max_rms_jump_db": round(float(jumps.max()) if jumps.size else 0.0, 2),
    }
    # percentile-based dynamic range of 100 ms RMS (a background-vs-loud-moment proxy, NOT a true SNR)
    loud = rms_db[~silent]
    m["dyn_range_p95_p10_db"] = round(float(np.percentile(loud, 95) - np.percentile(loud, 10)), 2) if loud.size else 0.0
    s0, s1 = int(start_s), (fs.band_energy.shape[0] if end_s is None else int(np.ceil(end_s)))
    be = fs.band_energy[s0:max(s0 + 1, s1)]
    if be.size:
        tot = be.sum() + 1e-30
        for (lo, hi), frac in zip(fs.band_edges, be.sum(axis=0) / tot):
            m[f"band_{int(lo)}_{int(hi)}_frac"] = round(float(frac), 4)
    reasons_inv, reasons_warn = [], []
    if m["nonfinite"]:
        reasons_inv.append("NONFINITE")
    if m["silence_ratio"] >= float(cfg["silence_ratio_invalid"]):
        reasons_inv.append("DIGITAL_SILENCE")
    if m["clip_ratio"] >= float(cfg["clip_ratio_invalid"]):
        reasons_inv.append("HEAVY_CLIPPING")
    if m["clip_ratio"] >= float(cfg["clip_ratio_warning"]):
        reasons_warn.append("CLIPPING")
    if abs(m["dc_offset"]) >= float(cfg["dc_warning"]):
        reasons_warn.append("DC_OFFSET")
    if m["silence_ratio"] >= float(cfg["silence_ratio_warning"]):
        reasons_warn.append("MOSTLY_SILENT")
    if m["dropout_frames"]:
        reasons_warn.append("DROPOUT")
    if m["max_rms_jump_db"] >= float(cfg["jump_db_warning"]):
        reasons_warn.append("LEVEL_JUMP")
    m["qc_status"] = "invalid" if reasons_inv else ("warning" if reasons_warn else "valid")
    m["qc_reasons"] = ";".join(reasons_inv + reasons_warn)
    return m
