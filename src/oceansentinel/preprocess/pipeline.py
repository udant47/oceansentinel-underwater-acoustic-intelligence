"""Phase 2 pipeline: per-recording channel decision, streaming QC, and window manifests.

Reads the Phase 1 manifests (never rewrites them), so recording-level splits are inherited exactly.
No audio is written: backbone inputs are regenerated on demand by the adapters (cheap, reproducible),
which avoids storing three resampled copies of the dataset.
"""

from __future__ import annotations

import csv
import gzip
import json
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil

from oceansentinel.data.manifest import Annotation, Recording, read_rows
from oceansentinel.data.taxonomy import Taxonomy
from oceansentinel.preprocess import channels as ch
from oceansentinel.preprocess import qc
from oceansentinel.preprocess.windowing import WINDOW_COLUMNS, window_rows
from oceansentinel.utils.config import Config
from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)


def _f(v: str) -> float | None:
    return float(v) if v not in ("", None) else None


def load_phase1(manifest_dir: Path) -> tuple[list[Recording], dict[str, list[Annotation]]]:
    """Rebuild records from Phase 1 CSVs (read-only)."""
    recs = []
    for r in read_rows(manifest_dir / "recordings.csv"):
        kw = {k: v for k, v in r.items() if k in Recording.__dataclass_fields__}
        for k in ("duration_seconds",):
            kw[k] = _f(kw[k])
        for k in ("sample_rate", "channels", "size_bytes"):
            kw[k] = int(kw[k]) if kw.get(k) else None
        recs.append(Recording(**kw))
    anns: dict[str, list[Annotation]] = defaultdict(list)
    for a in read_rows(manifest_dir / "annotations.csv"):
        anns[a["recording_id"]].append(Annotation(
            a["clip_id"], a["recording_id"], a["original_label"], a["mapped_label"] or None, _f(a["start_s"]),
            _f(a["end_s"]), a["confidence"], a["annotator"], _f(a["low_freq_hz"]), _f(a["high_freq_hz"]),
            a["exclusion_reason"]))
    return recs, anns


class PeakRSS:
    """Samples this process's RSS in a background thread to report peak memory."""

    def __init__(self, interval: float = 0.05) -> None:
        self.interval, self.peak, self._stop = interval, 0, threading.Event()
        self._proc = psutil.Process()

    def __enter__(self) -> "PeakRSS":
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            time.sleep(self.interval)

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._t.join()


def process_recording(rec: Recording, anns: list[Annotation], cfg: Config, tax: Taxonomy) -> dict[str, Any]:
    p = cfg.get("preprocess")
    path = cfg.root / rec.file_path
    t0 = time.perf_counter()
    cstats = ch.analyse_file(path, float(p["channels"]["analysis_seconds"]),
                             identical_tolerance=float(p["channels"]["identical_tolerance"]))
    method, reason = ch.choose_method(cstats, p["channels"])
    t1 = time.perf_counter()
    fs = qc.frame_stats(path, method, cstats, p["qc"], float(p["block_seconds"]))
    rqc = qc.summarize(fs, p["qc"])
    t2 = time.perf_counter()
    wins: dict[str, list[dict[str, Any]]] = {}
    w = p["windows"]
    for name, wcfg in w.items():
        if not isinstance(wcfg, dict):
            continue
        wins[name] = window_rows(rec, anns, name, wcfg, tax, min_overlap_s=float(w["min_event_overlap_s"]),
                                 exhaustive_scopes=set(w["exhaustive_scopes"]), channel_method=method,
                                 version=p["version"], qc_fn=lambda s, e: qc.summarize(fs, p["qc"], s, e))
    t3 = time.perf_counter()
    meta = {
        "recording_id": rec.recording_id, "source_dataset": rec.source_dataset, "split": rec.split,
        "group_id": rec.group_id, "source_sample_rate": rec.sample_rate, "channels": rec.channels,
        "channel_method": method, "channel_reason": reason, **{f"ch_{k}": v for k, v in cstats.to_dict().items()},
        **{f"qc_{k}" if not k.startswith("qc_") else k: v for k, v in rqc.items()},
        "preprocess_version": p["version"],
        "t_channels_s": round(t1 - t0, 3), "t_qc_s": round(t2 - t1, 3), "t_windows_s": round(t3 - t2, 3),
    }
    return {"meta": meta, "windows": wins}


def run(cfg: Config, workers: int | None = None) -> dict[str, Any]:
    p = cfg.get("preprocess")
    tax = Taxonomy.from_config(cfg.get("taxonomy"))
    man_dir = (cfg.root / cfg.get("datasets.manifest_dir")).resolve()
    out_dir = (cfg.root / p["output_dir"]).resolve()
    recs, anns = load_phase1(man_dir)
    usable = [r for r in recs if not r.exclusion_reason]
    workers = int(workers or p["workers"])
    t0 = time.perf_counter()
    with PeakRSS() as mem, ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda r: process_recording(r, anns.get(r.recording_id, []), cfg, tax), usable))
    elapsed = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = [r["meta"] for r in results]
    cols = list(dict.fromkeys(k for m in metas for k in m))
    with (out_dir / "recordings_preprocessed.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(metas)
    win_counts: dict[str, Any] = {}
    (out_dir / "windows").mkdir(exist_ok=True)
    for name in [k for k, v in p["windows"].items() if isinstance(v, dict)]:
        rows = [w for r in results for w in r["windows"][name]]
        with gzip.open(out_dir / "windows" / f"{name}.csv.gz", "wt", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=WINDOW_COLUMNS)
            wr.writeheader()
            wr.writerows(rows)
        win_counts[name] = {
            "windows": len(rows),
            "by_split_status": {f"{s}/{st}": n for (s, st), n in sorted(Counter((x["split"], x["label_status"])
                                                                               for x in rows).items())},
            "by_qc": dict(Counter(x["qc_status"] for x in rows)),
            "by_label": dict(Counter(x["labels"] or "(none)" for x in rows)),
        }
    hours = sum(r.duration_seconds or 0 for r in usable) / 3600
    summary = {
        "preprocess_version": p["version"], "recordings": len(usable), "audio_hours": round(hours, 3),
        "workers": workers, "elapsed_s": round(elapsed, 2), "s_per_audio_hour": round(elapsed / hours, 2),
        "peak_rss_mb": round(mem.peak / 1e6, 1),
        "recording_qc": dict(Counter(m["qc_status"] for m in metas)),
        "recording_qc_reasons": dict(Counter(r for m in metas for r in m["qc_reasons"].split(";") if r)),
        "channel_methods": dict(Counter(f"{m['source_dataset']}:{m['channel_method']}" for m in metas)),
        "windows": win_counts,
        "manifest_bytes": {f.name: f.stat().st_size for f in (out_dir / "windows").glob("*.csv.gz")},
    }
    (out_dir / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
