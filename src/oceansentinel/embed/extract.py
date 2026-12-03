"""Manifest-driven, resumable embedding extraction into per-backbone, per-split HDF5 files.

For each recording in a Phase 2 window manifest: decode once, apply the recorded channel method,
resample once to the backbone rate (adapter), cut every window, run the embedder in batches, validate
shapes/finite values, and append embeddings + per-window metadata. A recording is written in a single
append, so an interrupted run resumes at the next recording and never duplicates a window.

Layout: ``data/embeddings/<backbone>/<split>.h5`` (train, val, test, unknown_eval, unlabeled).
"""

from __future__ import annotations

import csv
import gzip
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import soundfile as sf

from oceansentinel.embed.models import Embedder
from oceansentinel.embed.store import EmbeddingStore
from oceansentinel.data.audio_io import resample
from oceansentinel.preprocess import channels as ch
from oceansentinel.preprocess.adapters import BackboneAdapter
from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)

META_COLUMNS = {
    "window_id": "str", "source_dataset": "str", "split": "str", "group_id": "str", "labels": "str",
    "label_status": "str", "original_labels": "str", "annotation_confidence": "str", "max_overlap_s": "f4",
    "event_coverage": "f4", "uncertain": "bool", "qc_status": "str", "source_sample_rate": "f4",
    "channel_method": "str", "padded_s": "f4",
}
SPLITS = ("train", "val", "test", "unknown_eval", "unlabeled")


def read_windows(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def channel_stats_from_phase2(path: Path) -> dict[str, ch.ChannelStats]:
    """Rebuild the per-channel levels Phase 2 used, so ``energy_select`` picks the same channel."""
    out = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rms = tuple(float(x) for x in r["ch_rms_db"].strip("()[] ").split(",") if x.strip())
            out[r["recording_id"]] = ch.ChannelStats(int(r["ch_channels"]), r["ch_identical"] == "True",
                                                     float(r["ch_correlation"]), rms, float(r["ch_level_diff_db"]),
                                                     float(r["ch_downmix_gain_db"]))
    return out


MARGIN_S = 1.0   # decoded on each side of a segment so resampling edge effects never reach a window


def _segments(root: Path, rows: list[dict[str, str]], adapter: BackboneAdapter, stats: ch.ChannelStats | None,
              segment_s: float, chain_rate: int | None = None):
    """Yield (rows, resampled mono audio, segment start time, load s, resample s) per <= ``segment_s`` span.

    Long recordings are decoded and resampled piecewise (plus a 1 s margin each side, which is
    discarded) so peak memory no longer scales with file length. Windows are never split across
    segments.
    """
    path = root / rows[0]["file_path"]
    with sf.SoundFile(str(path)) as f:
        sr, n = f.samplerate, f.frames
        i = 0
        while i < len(rows):
            first = float(rows[i]["start_s"])
            j = i
            while j < len(rows) and (float(rows[j]["start_s"]) + float(rows[j]["duration_s"]) - first <= segment_s
                                     or j == i):
                j += 1
            seg = rows[i:j]
            end = max(float(r["start_s"]) + float(r["duration_s"]) for r in seg)
            a = max(0, int((first - MARGIN_S) * sr))
            b = min(n, int(np.ceil((end + MARGIN_S) * sr)))
            t0 = time.perf_counter()
            f.seek(a)
            data = f.read(b - a, dtype="float32", always_2d=True)
            mono = ch.apply(data, rows[0]["channel_method"], stats)
            del data
            t1 = time.perf_counter()
            if chain_rate is not None and chain_rate < sr:
                # recording-chain control: pass through a lower source rate first (e.g. Pod.Cast's 20 kHz)
                mono = resample(mono, sr, chain_rate)
                x = adapter.to_rate(mono, chain_rate)
            else:
                x = adapter.to_rate(mono, sr)
            del mono
            t2 = time.perf_counter()
            yield seg, x, a / sr, t1 - t0, t2 - t1
            i = j


@dataclass
class ExtractStats:
    windows: int = 0
    skipped_existing: int = 0
    recordings: int = 0
    audio_s: float = 0.0
    load_s: float = 0.0
    prep_s: float = 0.0
    model_s: float = 0.0


def extract(windows: list[dict[str, str]], root: Path, out_dir: Path, embedder: Embedder,
            adapter: BackboneAdapter, attrs: Mapping[str, Any], chstats: Mapping[str, ch.ChannelStats],
            batch_size: int = 32, store_dtype: str = "float16", splits: Iterable[str] = SPLITS,
            max_recordings: int | None = None, segment_s: float = 300.0,
            chain_rate: int | None = None) -> dict[str, ExtractStats]:
    by_split: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for w in windows:
        by_split[w["split"]][w["recording_id"]].append(w)
    primary, extras = embedder.layers[0], embedder.layers[1:]
    results: dict[str, ExtractStats] = {}
    for split in splits:
        recs = by_split.get(split)
        if not recs:
            continue
        st = ExtractStats()
        path = out_dir / f"{split}.h5"
        with EmbeddingStore(path, "a" if path.exists() else "w",
                            attrs={**attrs, "split": split, "primary_layer": primary,
                                   "embedding_dim": embedder.dims[primary]},
                            dtype=store_dtype, meta_columns=META_COLUMNS,
                            extra_layers={k: embedder.dims[k] for k in extras}) as store:
            done = store.existing_window_ids()
            for k, (rid, rows) in enumerate(sorted(recs.items())):
                if max_recordings is not None and k >= max_recordings:
                    break
                rows = sorted(rows, key=lambda r: float(r["start_s"]))
                todo = [r for r in rows if r["window_id"] not in done]
                st.skipped_existing += len(rows) - len(todo)
                if not todo:
                    continue
                if len(todo) != len(rows):   # partial recording should not happen (atomic appends)
                    raise RuntimeError(f"{rid}: partially stored recording; store is inconsistent")
                embs: dict[str, list[np.ndarray]] = defaultdict(list)
                for seg_rows, x, seg_start, t_load, t_res in _segments(root, rows, adapter, chstats.get(rid),
                                                                       segment_s, chain_rate):
                    st.load_s += t_load
                    st.prep_s += t_res
                    for b in range(0, len(seg_rows), batch_size):
                        chunk = seg_rows[b:b + batch_size]
                        tp = time.perf_counter()
                        batch = adapter.prepare(
                            x, adapter.sample_rate,
                            [(float(r["start_s"]) - seg_start, float(r["start_s"]) - seg_start
                              + float(r["duration_s"]) + float(r["padded_s"])) for r in chunk],
                            already_resampled=True)
                        tm = time.perf_counter()
                        out = embedder.embed(batch.inputs)
                        st.prep_s += tm - tp
                        st.model_s += time.perf_counter() - tm
                        for layer in embedder.layers:
                            v = out[layer]
                            if v.shape != (len(chunk), embedder.dims[layer]) or not np.isfinite(v).all():
                                raise ValueError(f"{rid}: bad {layer} output {v.shape} or non-finite values")
                            embs[layer].append(v)
                meta = {c: [r[c] if c != "uncertain" else r[c] == "True" for r in rows] for c in META_COLUMNS}
                store.append(np.concatenate(embs[primary]), rid, [float(r["start_s"]) for r in rows],
                             [float(r["end_s"]) for r in rows], meta=meta,
                             layers={k: np.concatenate(embs[k]) for k in extras})
                store.flush()
                st.windows += len(rows)
                st.recordings += 1
                st.audio_s += float(rows[-1]["end_s"])
                log.info("embedded", extra={"recording": rid, "windows": len(rows), "split": split})
        results[split] = st
    return results
