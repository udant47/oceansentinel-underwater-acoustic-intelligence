"""Build manifests, quality audit, duplicate/leakage checks, splits and reports from local data.

Usage:  python scripts/dataset_prepare.py
Outputs: data/manifests/*.csv, outputs/reports/dataset/*.{json,md}. No network access.
"""

from __future__ import annotations

import sys

from _common import base_parser, init

from oceansentinel.data.pipeline_common import DATASETS_CONFIG, contexts, dataset_paths
from oceansentinel.data.prepare import run
from oceansentinel.data.reports import write_markdown_reports
from oceansentinel.utils.storage import StorageMonitor
from oceansentinel.utils.tracking import ExperimentRun


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.override = [DATASETS_CONFIG, *args.override]
    cfg = init(args, "dataset_prepare")
    paths = dataset_paths(cfg)
    with ExperimentRun(cfg, "phase1_dataset_prepare", tags={"phase": "1"}) as run_rec:
        summary = run(cfg, contexts(cfg, with_downloader=False), paths["manifest_dir"], paths["reports_dir"],
                      args.workers)
        storage = StorageMonitor(cfg).report()
        write_markdown_reports(summary, storage, paths["reports_dir"])
        failed = [c["name"] for c in summary["leakage_checks"] if not c["passed"]]
        run_rec.log_params({"split_seed": cfg.get("splits.seed"), "sources": list(summary["sources"])})
        run_rec.log_metrics({"recordings": summary["counts"]["recordings"],
                             "annotations": summary["counts"]["annotations"],
                             "leakage_checks_failed": len(failed),
                             "storage_budgeted_mb": storage.budgeted_bytes / 1e6}, split="dataset")
        for f in sorted(paths["manifest_dir"].glob("*.csv")):
            run_rec.log_artifact(f, "manifest")
    print(storage.format_table())
    print(f"Recordings {summary['counts']['recordings']}, annotations {summary['counts']['annotations']}")
    print("Leakage checks:", "ALL PASSED" if not failed else f"FAILED {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
