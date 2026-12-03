"""Extract embeddings for one backbone from its Phase 2 window manifest (resumable).

PyTorch backbones (panns_cnn14, ast):   .venv\\Scripts\\python scripts/embed_extract.py --backbone ast --device cuda
Perch (TensorFlow, separate env):       .venv-tf\\Scripts\\python scripts/embed_extract.py --backbone perch
"""

from __future__ import annotations

import json
import sys
import time

from _common import base_parser, init

from oceansentinel.embed.extract import SPLITS, channel_stats_from_phase2, extract, read_windows
from oceansentinel.embed.models import build_embedder
from oceansentinel.preprocess.adapters import get_adapter
from oceansentinel.preprocess.pipeline import PeakRSS
from oceansentinel.utils.storage import GB, StorageMonitor
from oceansentinel.utils.tracking import ExperimentRun

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml"]


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--backbone", required=True, choices=["perch", "panns_cnn14", "ast"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--split", action="append", default=[])
    p.add_argument("--max-recordings", type=int, default=None)
    p.add_argument("--out-subdir", default="", help="write under data/embeddings/<subdir>/<backbone> (benchmarks)")
    p.add_argument("--source", action="append", default=[], help="only windows from these source datasets")
    p.add_argument("--chain-rate", type=int, default=None,
                   help="resample to this rate before the backbone rate (recording-chain control experiments)")
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, f"embed_{args.backbone}")
    m = cfg.get("models")
    pre = cfg.get("preprocess")
    win_name = m["windows"][args.backbone]
    windows = read_windows(cfg.root / pre["output_dir"] / "windows" / f"{win_name}.csv.gz")
    if args.source:
        windows = [w for w in windows if w["source_dataset"] in args.source]
    est = len(windows) * 2 * (m[args.backbone]["embedding_dim"] * 2 + 400)   # generous upper bound
    StorageMonitor(cfg).check_can_write(est)
    out_dir = cfg.root / m["embeddings_dir"] / args.out_subdir / args.backbone
    embedder = build_embedder(args.backbone, m, cfg.root, args.device, args.precision)
    adapter = get_adapter(args.backbone, pre["backbones"])
    attrs = {"backbone": args.backbone, "checkpoint_version": m[args.backbone]["version"],
             "preprocess_version": pre["version"], "window_config": win_name, "sample_rate": adapter.sample_rate,
             "device": args.device, "precision": args.precision, "framework_env": m[args.backbone]["environment"],
             "chain_rate": args.chain_rate or 0}
    chstats = channel_stats_from_phase2(cfg.root / pre["output_dir"] / "recordings_preprocessed.csv")
    t0 = time.perf_counter()
    with ExperimentRun(cfg, f"phase3_extract_{args.backbone}", tags={"phase": "3"}) as run, PeakRSS() as mem:
        try:
            import torch

            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            torch = None  # type: ignore[assignment]
        res = extract(windows, cfg.root, out_dir, embedder, adapter, attrs, chstats, args.batch_size,
                      m["store_dtype"], args.split or SPLITS, args.max_recordings, chain_rate=args.chain_rate)
        el = time.perf_counter() - t0
        vram = (torch.cuda.max_memory_allocated() / 1e6) if (torch is not None and args.device == "cuda") else None
        summary = {
            "backbone": args.backbone, "embedder": embedder.describe(), "batch_size": args.batch_size,
            "elapsed_s": round(el, 1), "peak_rss_mb": round(mem.peak / 1e6, 1),
            "peak_vram_mb": round(vram, 1) if vram is not None else None,
            "splits": {s: vars(v) for s, v in res.items()},
            "files_mb": {f.name: round(f.stat().st_size / 1e6, 2) for f in sorted(out_dir.glob("*.h5"))},
        }
        n = sum(v.windows for v in res.values())
        audio_h = sum(v.audio_s for v in res.values()) / 3600
        summary["windows_embedded"] = n
        if n:
            summary["windows_per_s"] = round(n / el, 2)
            summary["s_per_audio_hour"] = round(el / audio_h, 1) if audio_h else None
        run.log_params({"backbone": args.backbone, "device": args.device, "precision": args.precision,
                        "batch_size": args.batch_size})
        run.log_metrics({"elapsed_s": el, "windows": n}, split="extract")
    rep = cfg.root / m["reports_dir"] / f"extract_{args.backbone}{('_' + args.out_subdir) if args.out_subdir else ''}.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    r = StorageMonitor(cfg).report()
    print(f"Budgeted storage {r.budgeted_bytes / GB:.2f} GiB, status {r.status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
