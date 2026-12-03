"""Download the selected dataset objects (budget-checked, resumable, ledgered).

Usage:  python scripts/dataset_acquire.py [--source NAME ...] [--dry-run]
--dry-run prints the planned remote objects and sizes without downloading.
"""

from __future__ import annotations

import sys

from _common import base_parser, init

from oceansentinel.data.download import remote_size, s3_list
from oceansentinel.data.pipeline_common import DATASETS_CONFIG, contexts
from oceansentinel.data.sources import registry
from oceansentinel.utils.logging import get_logger
from oceansentinel.utils.storage import GB, StorageMonitor

log = get_logger("dataset_acquire")


def plan_bytes(name: str, src: dict) -> int:
    """Remote bytes the acquisition of ``name`` will transfer (upper bound)."""
    b = src.get("base_url", "")
    if name == "orcasound_podcast":
        return sum(remote_size(f"{b}/{k}") for k in src["archives"])
    if name == "orcasound_humpback":
        return sum(s for k, s in s3_list(b, src["prefix"] + "/") if k.endswith((".flac", ".txt")))
    if name == "orcasound_vessels":
        per: dict[str, list[int]] = {}
        for k, s in s3_list(b, src["prefix"] + "/"):
            if k.endswith(".wav") and k.count("/") == 3:
                per.setdefault(k.split("/")[2], []).append(s)
        return sum(max(v) * src.get("files_per_passage", 1) for v in per.values())
    if name == "orcasound_sperm_whale":
        return sum(remote_size(f"{b}/{i['key']}") for i in src["files"])
    if name == "mbari_pacific_sound":
        return len(src["excerpts"]) * src["excerpt_minutes"] * 60 * 16000 * 3
    return 0


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--source", action="append", default=[])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.override = [DATASETS_CONFIG, *args.override]
    cfg = init(args, "dataset_acquire")
    ctxs = contexts(cfg, with_downloader=True)
    reg = registry()
    selected = args.source or list(ctxs)
    rep = StorageMonitor(cfg).report()
    print(f"Budget before: {rep.budgeted_bytes / GB:.3f} GB used of {rep.budget_bytes / GB:.1f} GB limit "
          f"({rep.remaining_bytes / GB:.2f} GB remaining)")
    total = 0
    for name in selected:
        src, ctx = ctxs[name]
        nb = plan_bytes(name, src)
        total += nb
        print(f"{name:24s} planned transfer {nb / 1e6:9.1f} MB")
    print(f"{'TOTAL':24s} planned transfer {total / 1e6:9.1f} MB")
    if rep.budgeted_bytes + total > rep.target_bytes:
        print("WARNING: plan would exceed the storage target; reduce the selection in configs/datasets.yaml")
    if args.dry_run:
        return 0
    for name in selected:
        src, ctx = ctxs[name]
        log.info("Acquiring %s", name)
        reg[name][0](src, ctx)
        print(f"done: {name}")
    print(StorageMonitor(cfg).report().format_table())
    return 0


if __name__ == "__main__":
    sys.exit(main())
