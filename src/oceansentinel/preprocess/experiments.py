"""Phase 2 preprocessing experiments A-G. Development data only: train/val recordings (never test),
plus the non-supervised sperm-whale and MBARI recordings where a source needs representing."""

from __future__ import annotations

import csv
import gzip
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample as fft_resample
from scipy.signal import resample_poly

from oceansentinel.data.manifest import Annotation, Recording
from oceansentinel.preprocess import channels as ch
from oceansentinel.preprocess.adapters import get_adapter
from oceansentinel.preprocess.pipeline import PeakRSS, load_phase1, process_recording
from oceansentinel.data.taxonomy import Taxonomy
from oceansentinel.utils.config import Config

DEV_SPLITS = {"train", "val", "unknown_eval", "unlabeled"}


def _db(x: float) -> float:
    return float(10 * np.log10(max(x, 1e-30)))


# ----------------------------------------------------------------------------- A. channels

def _band_power(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    if x.size < 64:
        return 0.0
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    f = np.fft.rfftfreq(x.size, 1 / sr)
    m = (f >= lo) & (f <= hi)
    return float(spec[m].mean()) if m.any() else 0.0


def event_snr(sig: np.ndarray, sr: int, ev: Annotation, others: list[Annotation], guard: float = 1.0) -> float | None:
    """Event band-power vs. the same band in up to ``guard`` s of event-free audio either side (dB)."""
    s, e = ev.start_s, ev.end_s
    lo, hi = ev.low_freq_hz or 50.0, ev.high_freq_hz or sr / 2 * 0.9
    seg = sig[int(s * sr): int(e * sr)]
    bg = []
    for a, b in ((s - guard, s), (e, e + guard)):
        a, b = max(0.0, a), min(len(sig) / sr, b)
        if b - a < 0.2 or any(min(b, o.end_s) - max(a, o.start_s) > 0 for o in others if o is not ev):
            continue
        bg.append(sig[int(a * sr): int(b * sr)])
    if seg.size < 64 or not bg:
        return None
    pb = np.mean([_band_power(x, sr, lo, hi) for x in bg])
    return _db(_band_power(seg, sr, lo, hi)) - _db(pb)


def experiment_channels(cfg: Config, recs: list[Recording], anns: dict[str, list[Annotation]]) -> dict[str, Any]:
    out: dict[str, Any] = {"recordings": []}
    pcfg = cfg.get("preprocess.channels")
    for r in recs:
        if (r.channels or 1) < 2 or r.split not in DEV_SPLITS:
            continue
        path = cfg.root / r.file_path
        stats = ch.analyse_file(path, float(pcfg["analysis_seconds"]))
        chosen, reason = ch.choose_method(stats, pcfg)
        row: dict[str, Any] = {"recording_id": r.recording_id, "source": r.source_dataset, "split": r.split,
                               "corr": round(stats.correlation, 3), "level_diff_db": round(stats.level_diff_db, 2),
                               "downmix_gain_db": round(stats.downmix_gain_db, 2), "chosen": chosen, "reason": reason}
        evs = [a for a in anns.get(r.recording_id, []) if a.start_s is not None and a.mapped_label
               and not a.exclusion_reason]
        if evs:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            evs = sorted(evs, key=lambda a: a.start_s)[:: max(1, len(evs) // 80)]  # <= ~80 events per file
            snr: dict[str, list[float]] = defaultdict(list)
            for m in ("left", "right", "mean", "energy_select"):
                sig = ch.apply(data, m, stats)
                for ev in evs:
                    v = event_snr(sig, sr, ev, evs)
                    if v is not None:
                        snr[m].append(v)
            row["event_snr_median_db"] = {m: round(float(np.median(v)), 2) for m, v in snr.items() if v}
            row["events_measured"] = len(snr.get("mean", []))
            del data
        else:
            # No events (vessel passages): compare the passage contrast, i.e. the p95-p10 range of 1 s
            # RMS levels in 10-1000 Hz (where ship noise dominates). A method that dilutes the vessel
            # signal lowers the contrast.
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            from scipy.signal import butter, sosfilt
            sos = butter(4, [10, 1000], btype="band", fs=sr, output="sos")
            contrast = {}
            for m in ("left", "right", "mean", "energy_select"):
                sig = sosfilt(sos, ch.apply(data, m, stats).astype(np.float64))
                k = len(sig) // sr
                lv = 10 * np.log10(np.mean(sig[: k * sr].reshape(k, sr) ** 2, axis=1) + 1e-20)
                contrast[m] = round(float(np.percentile(lv, 95) - np.percentile(lv, 10)), 2)
            row["passage_contrast_db_10_1000hz"] = contrast
            del data
        out["recordings"].append(row)
    return out


# ----------------------------------------------------------------------------- B. resampling

def _tone_level(x: np.ndarray, sr: int, f0: float) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    f = np.fft.rfftfreq(x.size, 1 / sr)
    return float(20 * np.log10(spec[np.abs(f - f0) < 3].max() + 1e-12))


def _methods() -> dict[str, Any]:
    from math import gcd

    def poly(beta):
        return lambda x, a, b: resample_poly(x, b // gcd(a, b), a // gcd(a, b), window=("kaiser", beta))

    m = {"polyphase_kaiser5": poly(5.0), "polyphase_kaiser10": poly(10.0),
         "fft": lambda x, a, b: fft_resample(x, int(round(len(x) * b / a)))}
    try:
        import torch
        import torchaudio.functional as taf

        m["torchaudio_sinc"] = lambda x, a, b: taf.resample(torch.from_numpy(x), a, b).numpy()
    except ImportError:
        pass
    return m


def experiment_resampling(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    """Synthetic-tone verification per (source, target) rate pair.

    * passband: level error of tones at 5-80 % of the output Nyquist (where calls must be kept intact);
    * band edge: level error at 90 % of Nyquist (inside the filter transition band);
    * alias: attenuation of tones at 1.25-1.8x the target Nyquist, whose aliases land at 20-75 % of
      the Nyquist, i.e. inside the usable band;
    * edge artefact: energy that a step at the end of a signal leaks into its first 50 ms (circular
      wrap-around of FFT resampling);
    * speed on 30 s of noise, scaled to seconds per audio hour.
    """
    res: dict[str, Any] = {}
    methods = _methods()
    rng = np.random.default_rng(0)
    for a, b in pairs:
        t = np.arange(int(2.0 * a)) / a
        ny = min(a, b) / 2

        def level_err(fn, f0):
            y = fn(np.sin(2 * np.pi * f0 * t).astype(np.float32), a, b)
            return _tone_level(y, b, f0) - _tone_level(np.sin(2 * np.pi * f0 * np.arange(len(y)) / b), b, f0)

        entry: dict[str, Any] = {}
        for name, fn in methods.items():
            pas = [level_err(fn, ny * k) for k in (0.05, 0.25, 0.5, 0.65, 0.8)]
            edge = level_err(fn, ny * 0.9)
            att = []
            if b < a:
                for k in (1.25, 1.5, 1.8):
                    f0 = b / 2 * k
                    if f0 >= a / 2:
                        continue
                    y = fn(np.sin(2 * np.pi * f0 * t).astype(np.float32), a, b)
                    alias = b - f0
                    ref = _tone_level(np.sin(2 * np.pi * alias * np.arange(len(y)) / b), b, alias)
                    att.append(ref - _tone_level(y, b, alias))
            step = np.zeros(a, np.float32)
            step[-a // 10:] = 1.0
            ys = fn(step, a, b)
            leak = float(np.sqrt(np.mean(ys[: int(0.05 * b)] ** 2)))
            noise = rng.standard_normal(a * 30).astype(np.float32)
            t0 = time.perf_counter()
            fn(noise, a, b)
            sec = time.perf_counter() - t0
            entry[name] = {"passband_max_err_db": round(float(np.max(np.abs(pas))), 3),
                           "err_at_0.9_nyquist_db": round(float(edge), 2),
                           "alias_attenuation_min_db": round(float(min(att)), 1) if att else None,
                           "edge_leak_rms": round(leak, 4),
                           "s_per_audio_hour": round(sec * 120, 2)}
        res[f"{a}->{b}"] = entry
    return res


def energy_above(cfg: Config, recs: list[Recording], cutoffs: tuple[int, ...] = (8000, 16000)) -> dict[str, Any]:
    """Fraction of recording energy above each target Nyquist (information lost when downsampling)."""
    out: dict[str, Any] = {}
    seen: set[str] = set()
    for r in recs:
        key = f"{r.source_dataset}@{r.sample_rate}"
        if key in seen or r.split not in DEV_SPLITS:
            continue
        seen.add(key)
        with sf.SoundFile(str(cfg.root / r.file_path)) as f:
            x = f.read(min(f.frames, 60 * f.samplerate), dtype="float32", always_2d=True).mean(axis=1)
            sr = f.samplerate
        spec = np.abs(np.fft.rfft(x)) ** 2
        fr = np.fft.rfftfreq(x.size, 1 / sr)
        out[key] = {f">{c // 1000}kHz": round(float(spec[fr > c].sum() / spec.sum()), 5) for c in cutoffs if c < sr / 2}
        out[key]["example"] = r.recording_id
    return out


# ----------------------------------------------------------------------------- C/D/E/F from manifests

def _windows(out_dir: Path, name: str) -> list[dict[str, str]]:
    with gzip.open(out_dir / "windows" / f"{name}.csv.gz", "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def experiment_normalization(rows: list[dict[str, str]]) -> dict[str, Any]:
    """How much intensity information each strategy would remove (dev splits only)."""
    by: dict[str, list[float]] = defaultdict(list)
    within: dict[str, list[float]] = defaultdict(list)
    per_rec: dict[str, list[float]] = defaultdict(list)
    for w in rows:
        if w["split"] not in ("train", "val") or w["label_status"] not in ("positive", "negative", "weak"):
            continue
        key = w["labels"] or "negative(srkw-scope)"
        by[key].append(float(w["rms_dbfs"]))
        per_rec[w["recording_id"]].append(float(w["rms_dbfs"]))
    for rid, v in per_rec.items():
        within[rid.split(":")[0]].append(float(np.std(v)))
    med = {k: round(float(np.median(v)), 2) for k, v in by.items()}
    return {
        "median_window_rms_dbfs_by_label": med,
        "iqr_window_rms_db_by_label": {k: round(float(np.subtract(*np.percentile(v, [75, 25]))), 2) for k, v in by.items()},
        "between_label_median_range_db": round(max(med.values()) - min(med.values()), 2) if med else None,
        "mean_within_recording_std_db_by_source": {k: round(float(np.mean(v)), 2) for k, v in within.items()},
        "effect": {"none": "keeps all level differences",
                   "peak/rms per window": "sets every window to the same level: removes the between-label and "
                                          "within-recording differences above",
                   "recording_rms": "keeps within-recording differences, removes between-recording gain"},
    }


def experiment_window_size(anns: dict[str, list[Annotation]], recs: list[Recording]) -> dict[str, Any]:
    from oceansentinel.data.windows import window_starts

    dev = {r.recording_id: r for r in recs if r.split in ("train", "val")}
    durs: dict[str, list[float]] = defaultdict(list)
    res: dict[str, Any] = {}
    evs = [(r, a) for rid, r in dev.items() for a in anns.get(rid, [])
           if a.start_s is not None and a.mapped_label and not a.exclusion_reason]
    for _, a in evs:
        durs[a.mapped_label].append(a.end_s - a.start_s)  # type: ignore[operator]
    res["event_duration_s"] = {k: {p: round(float(np.percentile(v, q)), 2) for p, q in
                                   (("p5", 5), ("p50", 50), ("p95", 95), ("max", 100))} | {"n": len(v)}
                               for k, v in durs.items()}
    for win, hop in ((2.0, 1.0), (3.0, 1.5), (5.0, 2.5), (10.24, 5.12)):
        contained, dilution = 0, []
        for r, a in evs:
            starts = window_starts(r.duration_seconds or 0, win, hop)
            full = [s for s in starts if s <= a.start_s + 1e-9 and s + win >= a.end_s - 1e-9]  # type: ignore[operator]
            if full:
                contained += 1
            dilution.append(min(1.0, (a.end_s - a.start_s) / win))  # type: ignore[operator]
        res[f"{win}s/hop{hop}s"] = {"events_fully_inside_some_window": round(contained / max(1, len(evs)), 4),
                                    "median_event_fraction_of_window": round(float(np.median(dilution)), 3)}
    return res


def experiment_qc(out_dir: Path, rows: list[dict[str, str]]) -> dict[str, Any]:
    with (out_dir / "recordings_preprocessed.csv").open(encoding="utf-8") as fh:
        metas = [m for m in csv.DictReader(fh) if m["split"] in DEV_SPLITS]
    by_src: dict[str, list[dict[str, str]]] = defaultdict(list)
    for m in metas:
        by_src[m["source_dataset"]].append(m)
    dist = {}
    for s, ms in by_src.items():
        def q(k):
            v = np.array([float(m[k]) for m in ms])
            return [round(float(x), 4) for x in np.percentile(v, [0, 50, 100])]
        dist[s] = {"rms_dbfs_min_med_max": q("qc_rms_dbfs"), "peak_dbfs": q("qc_peak_dbfs"),
                   "silence_ratio": q("qc_silence_ratio"), "clip_ratio": q("qc_clip_ratio"),
                   "max_rms_jump_db": q("qc_max_rms_jump_db"), "dyn_range_db": q("qc_dyn_range_p95_p10_db")}
    pos = [float(w["rms_dbfs"]) for w in rows if w["split"] in ("train", "val") and w["label_status"] == "positive"]
    sens = {f"reject_windows_below_{t}dBFS": round(float(np.mean(np.array(pos) < t)), 4) for t in (-60, -50, -40)}
    return {"recording_metric_ranges": dist, "positive_windows_lost_by_amplitude_rule": sens,
            "n_positive_windows": len(pos)}


def experiment_alignment(rows: list[dict[str, str]], anns: dict[str, list[Annotation]],
                         recs: list[Recording]) -> dict[str, Any]:
    dev = {r.recording_id: r for r in recs if r.split in ("train", "val")}
    wins: dict[str, list[dict[str, str]]] = defaultdict(list)
    for w in rows:
        wins[w["recording_id"]].append(w)
    covered = missed = boundary = boundary_ok = 0
    neg_on_doubt = 0
    for rid, r in dev.items():
        ws = wins.get(rid, [])
        for a in anns.get(rid, []):
            if a.start_s is None:
                continue
            hits = [w for w in ws if float(w["start_s"]) < a.end_s and float(w["end_s"]) > a.start_s]  # type: ignore[operator]
            if a.mapped_label and not a.exclusion_reason:
                ok = any(w["label_status"] == "positive" and a.mapped_label in w["labels"].split("|") for w in hits)
                covered += ok
                missed += not ok
                if a.start_s < 0.5 or a.end_s > (r.duration_seconds or 0) - 0.5:  # type: ignore[operator]
                    boundary += 1
                    boundary_ok += ok
            else:
                neg_on_doubt += sum(w["label_status"] == "negative" for w in hits)
    statuses = defaultdict(int)
    for w in rows:
        if w["split"] in ("train", "val"):
            statuses[w["label_status"]] += 1
    return {"usable_events": covered + missed, "events_with_positive_window": covered, "events_missed": missed,
            "events_at_file_boundary": boundary, "boundary_events_with_positive_window": boundary_ok,
            "negative_windows_overlapping_uncertain_annotations": neg_on_doubt,
            "dev_window_label_status": dict(statuses)}


# ----------------------------------------------------------------------------- G. performance

def experiment_performance(cfg: Config, recs: list[Recording], anns: dict[str, list[Annotation]]) -> dict[str, Any]:
    tax = Taxonomy.from_config(cfg.get("taxonomy"))
    sample = [r for r in recs if r.split in DEV_SPLITS][:: 6][:16]
    res: dict[str, Any] = {}
    from concurrent.futures import ThreadPoolExecutor

    for workers in (1, 4):
        t0 = time.perf_counter()
        with PeakRSS() as mem, ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda r: process_recording(r, anns.get(r.recording_id, []), cfg, tax), sample))
        el = time.perf_counter() - t0
        hours = sum(r.duration_seconds or 0 for r in sample) / 3600
        res[f"pipeline_workers_{workers}"] = {"recordings": len(sample), "audio_h": round(hours, 3),
                                              "elapsed_s": round(el, 2), "s_per_audio_hour": round(el / hours, 2),
                                              "peak_rss_mb": round(mem.peak / 1e6, 1)}
    bb = cfg.get("preprocess.backbones")
    x = np.random.default_rng(0).standard_normal(44100 * 60).astype(np.float32) * 0.05
    for name, win in (("perch", 5.0), ("panns_cnn14", 5.0), ("ast", 10.24)):
        ad = get_adapter(name, bb)
        windows = [(s, s + win) for s in np.arange(0, 60 - win + 1e-9, win / 2)]
        t0 = time.perf_counter()
        batch = ad.prepare(x, 44100, windows)
        if name == "panns_cnn14":
            ad.features(batch.inputs)
        el = time.perf_counter() - t0
        res[f"adapter_{name}"] = {"input_shape": list(batch.inputs.shape), "s_per_audio_minute_44k": round(el, 3),
                                  "dtype": str(batch.inputs.dtype),
                                  "mb_per_window": round(batch.inputs[0].nbytes / 1e6, 3)}
    return res


def run_all(cfg: Config) -> dict[str, Any]:
    man_dir = (cfg.root / cfg.get("datasets.manifest_dir")).resolve()
    out_dir = (cfg.root / cfg.get("preprocess.output_dir")).resolve()
    recs, anns = load_phase1(man_dir)
    recs = [r for r in recs if not r.exclusion_reason]
    rows5 = _windows(out_dir, "train_5s")
    pairs = sorted({(int(r.sample_rate), int(bb["sample_rate"])) for r in recs if r.sample_rate
                    for bb in cfg.get("preprocess.backbones").values()})
    out: dict[str, Any] = {"note": "development data only (train/val + non-supervised sets); test untouched"}
    t = time.perf_counter()
    out["A_channels"] = experiment_channels(cfg, recs, anns)
    out["B_resampling"] = {"synthetic": experiment_resampling(pairs), "energy_above_nyquist": energy_above(cfg, recs)}
    out["C_normalization"] = experiment_normalization(rows5)
    out["D_window_size"] = experiment_window_size(anns, recs)
    out["E_qc"] = experiment_qc(out_dir, rows5)
    out["F_alignment"] = experiment_alignment(rows5, anns, recs)
    out["G_performance"] = experiment_performance(cfg, recs, anns)
    out["elapsed_s"] = round(time.perf_counter() - t, 1)
    return out
