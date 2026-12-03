"""Run Phase 2 preprocessing metadata generation: channel decisions, QC and window manifests.

Usage:  python scripts/preprocess_run.py [--workers N]
Reads data/manifests (Phase 1, read-only); writes data/processed/*. No audio is written.
"""

from __future__ import annotations

import json
import sys

from _common import base_parser, init

from oceansentinel.preprocess.pipeline import run
from oceansentinel.utils.storage import StorageMonitor
from oceansentinel.utils.tracking import ExperimentRun

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml"]


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "preprocess_run")
    StorageMonitor(cfg).check_can_write(50 * 1024 ** 2)   # manifests are small; refuse if budget is nearly gone
    with ExperimentRun(cfg, "phase2_preprocess", tags={"phase": "2"}) as run_rec:
        s = run(cfg, args.workers)
        run_rec.log_params({"preprocess_version": s["preprocess_version"], "workers": s["workers"]})
        run_rec.log_metrics({"elapsed_s": s["elapsed_s"], "s_per_audio_hour": s["s_per_audio_hour"],
                             "peak_rss_mb": s["peak_rss_mb"]}, split="preprocess")
    print(json.dumps({k: v for k, v in s.items() if k != "windows"}, indent=2))
    for name, w in s["windows"].items():
        print(name, w["windows"], w["by_qc"])
    print(StorageMonitor(cfg).report().format_table())
    return 0


if __name__ == "__main__":
    sys.exit(main())
