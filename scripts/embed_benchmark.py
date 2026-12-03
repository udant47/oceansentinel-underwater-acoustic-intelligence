"""Benchmark one backbone: device/precision/batch-size grid + numerical fidelity (train windows only).

  .venv\\Scripts\\python scripts/embed_benchmark.py --backbone panns_cnn14
  .venv-tf\\Scripts\\python scripts/embed_benchmark.py --backbone perch
"""

from __future__ import annotations

import importlib.util
import json
import sys

from _common import base_parser, init

from oceansentinel.embed.benchmark import benchmark

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml"]


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--backbone", required=True, choices=["perch", "panns_cnn14", "ast"])
    p.add_argument("--n", type=int, default=96)
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, f"bench_{args.backbone}")
    if args.backbone == "perch":
        grid = [("cpu", "fp32", 1), ("cpu", "fp32", 8), ("cpu", "fp32", 32)]
    else:
        grid = [("cpu", "fp32", 8)]
        if importlib.util.find_spec("torch") is not None:
            import torch

            if torch.cuda.is_available():
                grid = [("cuda", "fp32", 32), ("cpu", "fp32", 8), ("cuda", "fp32", 8), ("cuda", "fp32", 64),
                        ("cuda", "fp16", 32), ("cuda", "fp16", 64)]
    win = 10.24 if args.backbone == "ast" else 5.0
    res = benchmark(cfg, args.backbone, grid, args.n, win)
    out = cfg.root / cfg.get("models.reports_dir") / f"benchmark_{args.backbone}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
