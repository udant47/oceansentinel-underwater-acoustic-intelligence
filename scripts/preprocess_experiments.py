"""Run Phase 2 preprocessing experiments A-G (train/val + non-supervised data only; test untouched).

Writes outputs/reports/preprocess/experiments.json. Run scripts/preprocess_run.py first.
"""

from __future__ import annotations

import json
import sys

from _common import base_parser, init

from oceansentinel.preprocess.experiments import run_all

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml"]


def main() -> int:
    args = base_parser(__doc__).parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "preprocess_experiments")
    res = run_all(cfg)
    out = cfg.root / cfg.get("preprocess.reports_dir")
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiments.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
