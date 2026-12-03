"""Controlled inference benchmarks and numerical-fidelity checks on a fixed sample of train windows.

Measures, per configuration (device x precision x batch size): windows/s, seconds per audio hour of
5 s-hop-equivalent windows, peak RSS and peak VRAM. Fidelity: FP16-inference vs FP32 (cosine),
FP16-storage round trip, batch-size consistency (batch 1 vs batch N), run-to-run determinism and
CPU vs GPU agreement. Works in both environments (torch imported only when present).
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import soundfile as sf

from oceansentinel.embed.extract import channel_stats_from_phase2, read_windows
from oceansentinel.embed.models import build_embedder
from oceansentinel.preprocess import channels as ch
from oceansentinel.preprocess.adapters import get_adapter
from oceansentinel.preprocess.pipeline import PeakRSS


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def sample_inputs(cfg, backbone: str, n: int = 96, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """Model inputs for ``n`` train windows drawn from several sources (fixed seed)."""
    m, pre = cfg.get("models"), cfg.get("preprocess")
    rows = [r for r in read_windows(cfg.root / pre["output_dir"] / "windows" / f"{m['windows'][backbone]}.csv.gz")
            if r["split"] == "train"]
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False))
    rows = [rows[i] for i in pick]
    chstats = channel_stats_from_phase2(cfg.root / pre["output_dir"] / "recordings_preprocessed.csv")
    ad = get_adapter(backbone, pre["backbones"])
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["recording_id"], []).append(r)
    parts, ids = [], []
    for rid, rs in by.items():
        data, sr = sf.read(str(cfg.root / rs[0]["file_path"]), dtype="float32", always_2d=True)
        x = ad.to_rate(ch.apply(data, rs[0]["channel_method"], chstats.get(rid)), sr)
        win = [(float(r["start_s"]), float(r["start_s"]) + float(r["duration_s"]) + float(r["padded_s"])) for r in rs]
        parts.append(ad.prepare(x, ad.sample_rate, win, already_resampled=True).inputs)
        ids += [r["window_id"] for r in rs]
    return np.concatenate(parts), ids


def _run(emb, x: np.ndarray, bs: int) -> tuple[dict[str, np.ndarray], float]:
    emb.embed(x[:bs])                       # warm-up (CUDA kernels, TF graph)
    t0 = time.perf_counter()
    outs: dict[str, list[np.ndarray]] = {}
    for i in range(0, len(x), bs):
        for k, v in emb.embed(x[i:i + bs]).items():
            outs.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in outs.items()}, time.perf_counter() - t0


def benchmark(cfg, backbone: str, configs: list[tuple[str, str, int]], n: int = 96,
              window_s: float = 5.0) -> dict[str, Any]:
    m = cfg.get("models")
    x, ids = sample_inputs(cfg, backbone, n)
    has_torch = importlib.util.find_spec("torch") is not None
    res: dict[str, Any] = {"n_windows": len(x), "input_shape": list(x.shape[1:]), "runs": {}}
    ref: dict[str, np.ndarray] | None = None
    outputs: dict[str, dict[str, np.ndarray]] = {}
    for device, precision, bs in configs:
        key = f"{device}_{precision}_bs{bs}"
        if has_torch:
            import torch

            if device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        with PeakRSS() as mem:
            emb = build_embedder(backbone, m, cfg.root, device, precision)
            out, el = _run(emb, x, bs)
        vram = torch.cuda.max_memory_allocated() / 1e6 if has_torch and device == "cuda" else None
        res["runs"][key] = {"windows_per_s": round(len(x) / el, 2),
                            "s_per_audio_hour_at_train_hop": round(el / len(x) * 3600 / (window_s / 2), 1),
                            "peak_rss_mb": round(mem.peak / 1e6, 1),
                            "peak_vram_mb": round(vram, 1) if vram else None}
        outputs[key] = out
        if ref is None and precision == "fp32":
            ref = out
            # determinism + batch consistency on the reference configuration
            again, _ = _run(emb, x, bs)
            one = {k: np.concatenate([emb.embed(x[i:i + 1])[k] for i in range(8)]) for k in out}
            res["determinism_max_abs_diff"] = {k: float(np.abs(again[k] - out[k]).max()) for k in out}
            res["batch1_vs_batchN_max_abs_diff"] = {k: float(np.abs(one[k] - out[k][:8]).max()) for k in out}
            res["reference"] = key
        del emb
    assert ref is not None
    for key, out in outputs.items():
        res["runs"][key]["cosine_vs_reference_min"] = {k: round(float(_cos(out[k], ref[k]).min()), 6) for k in out}
    res["fp16_storage_roundtrip"] = {
        k: {"cosine_min": round(float(_cos(v.astype(np.float16).astype(np.float32), v).min()), 7),
            "max_abs_err": float(np.abs(v.astype(np.float16).astype(np.float32) - v).max()),
            "max_abs_value": float(np.abs(v).max())}
        for k, v in ref.items()}
    res["embedding_stats"] = {k: {"dim": v.shape[1], "norm_mean": round(float(np.linalg.norm(v, axis=1).mean()), 3),
                                  "norm_std": round(float(np.linalg.norm(v, axis=1).std()), 3),
                                  "frac_zero_dims": round(float((np.abs(v).max(0) == 0).mean()), 4),
                                  "duplicate_rows": int(len(v) - len(np.unique(v.round(6), axis=0))),
                                  "finite": bool(np.isfinite(v).all())}
                              for k, v in ref.items()}
    return res
