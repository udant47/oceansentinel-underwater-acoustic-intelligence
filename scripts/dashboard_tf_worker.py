"""TensorFlow-side worker for the dashboard (runs in .venv-tf; the dashboard runs in .venv).

  embed      Perch embeddings for every 5 s / 1 s-hop window of an audio file (same window rule, channel rule,
             resampling and adapter as the Phase 6 inference extraction).
  occlusion  On-demand local-mean occlusion (Phase 8 audited method) + Perch-CAM for one 5 s window.

Both write a single .npz (and print a JSON summary). Nothing in data/ is modified.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

from oceansentinel.data.windows import window_starts
from oceansentinel.embed.extract import _segments, channel_stats_from_phase2
from oceansentinel.embed.models import PerchEmbedder
from oceansentinel.preprocess.adapters import get_adapter
from oceansentinel.utils.config import load_config

SR = 32000


def _setup(root: Path):
    cfg = load_config(None, overrides=["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml", "configs/xai.yaml"])
    pre, m = cfg.get("preprocess"), cfg.get("models")
    adapter = get_adapter("perch", pre["backbones"])
    chst = channel_stats_from_phase2(root / pre["output_dir"] / "recordings_preprocessed.csv")
    return cfg, adapter, chst, root / m["checkpoint_dir"] / "perch" / m["perch"]["variant"]


def _rows(root: Path, path: Path, starts, channel_method: str):
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    return [{"file_path": rel, "start_s": str(s), "duration_s": "5.0", "padded_s": "0.0", "channel_method": channel_method,
             "window_id": f"{i:06d}"} for i, s in enumerate(starts)]


def cmd_embed(a, root: Path) -> dict:
    cfg, adapter, chst, model_dir = _setup(root)
    path = Path(a.input)
    info = sf.info(str(path))
    dur = info.frames / info.samplerate
    starts = [s for s in window_starts(dur, 5.0, 1.0)]
    rows = _rows(root, path, starts, a.channel_method)
    emb = PerchEmbedder(model_dir)
    E, st = [], []
    t0 = time.perf_counter()
    for seg_rows, x, seg_start, _, _ in _segments(root, rows, adapter, chst.get(a.recording_id or ""), 300.0):
        wins = [(float(r["start_s"]) - seg_start, float(r["start_s"]) - seg_start + 5.0) for r in seg_rows]
        for b in range(0, len(wins), 32):
            batch = adapter.prepare(x, adapter.sample_rate, wins[b:b + 32], already_resampled=True)
            v = emb.embed(batch.inputs)["embedding"]
            if not np.isfinite(v).all():
                raise ValueError("non-finite embedding")
            E.append(v)
        st += [float(r["start_s"]) for r in seg_rows]
    E = np.concatenate(E).astype(np.float32)
    np.savez_compressed(a.out, embeddings=E, start_s=np.array(st), end_s=np.array(st) + 5.0)
    return {"windows": int(len(E)), "duration_s": dur, "seconds": round(time.perf_counter() - t0, 1), "sample_rate": info.samplerate,
            "channels": info.channels}


def cmd_occlusion(a, root: Path) -> dict:
    from oceansentinel.xai.faithfulness import order_from_map, random_orders
    from oceansentinel.xai.perch import LinearHead, PerchRunner
    from oceansentinel.xai.regions import Grid, STFTMasker
    cfg, adapter, chst, model_dir = _setup(root)
    X = cfg.get("xai")
    path = Path(a.input)
    rows = _rows(root, path, [a.start], a.channel_method)
    seg = next(_segments(root, rows, adapter, chst.get(a.recording_id or ""), 60.0))
    _, x, seg_start, _, _ = seg
    i0 = int(round((a.start - seg_start) * SR))
    w = np.asarray(x[i0:i0 + 160000], np.float32)
    if len(w) < 160000:
        w = np.pad(w, (0, 160000 - len(w)))
    t0 = time.perf_counter()
    runner, head = PerchRunner(model_dir), LinearHead(root)
    grid = Grid(5.0, X["grid"]["time_cells"], X["grid"]["freq_bands"], X["perch_mel"]["fmin"], X["perch_mel"]["fmax"])
    o = runner.run(w[None], spatial=True)
    lg0 = float(head.logit(o["embedding"])[0])
    m = STFTMasker(w, SR, X["stft"]["n_fft"], X["stft"]["hop"], X["noise_floor_percentile"])
    cells = grid.cells()
    fill = X.get("primary_fill", "local_mean")
    Eo = runner.run(np.stack([m.apply([(tr, fr)], fill) for _, _, tr, fr in cells]))["embedding"]
    occ = (lg0 - head.logit(Eo)).reshape(grid.time_cells, grid.freq_bands)
    k = len(cells) // 8
    top = order_from_map(occ)[:k]
    regs = lambda idx: [(cells[i][2], cells[i][3]) for i in idx]  # noqa: E731
    sets = [top] + [r[:k] for r in random_orders(len(cells), 3, zlib.crc32(f"{a.input}|{a.start}".encode()))]
    pdel = head.prob(runner.run(np.stack([m.apply(regs(s), fill) for s in sets]))["embedding"])
    res = {"p_srkw": float(1 / (1 + np.exp(-lg0 / head.T))), "logit": lg0, "fill": fill, "cells": len(cells),
           "p_after_top_12.5pct": float(pdel[0]), "p_after_random_12.5pct": [float(v) for v in pdel[1:]],
           "cam_completeness_error": float(abs(head.cam(o["spatial_embedding"])[0].sum() + head.b - lg0)),
           "seconds": round(time.perf_counter() - t0, 1), "freq_edges_hz": grid.freq_edges().tolist()}
    np.savez_compressed(a.out, occ=occ.astype(np.float32), cam=head.cam(o["spatial_embedding"])[0].astype(np.float32),
                        spectrogram=o["spectrogram"][0].astype(np.float16), top_cells=np.array(top), meta=json.dumps(res))
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["embed", "occlusion"])
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--channel-method", default="mean")
    p.add_argument("--recording-id", default="")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        res = (cmd_embed if a.command == "embed" else cmd_occlusion)(a, root)
    except Exception as ex:  # noqa: BLE001  (reported to the dashboard)
        print(json.dumps({"error": f"{type(ex).__name__}: {ex}"}))
        return 2
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
