"""Report project storage by category against the configured budget.

Exit code 0 when within the limit, 2 when over it (usable as a CI / pre-download guard).
"""

from __future__ import annotations

import json
import sys

from _common import base_parser, init

from oceansentinel.utils.storage import StorageMonitor


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    p.add_argument("--save", action="store_true", help="Also write outputs/reports/storage_report.json")
    args = p.parse_args()
    cfg = init(args, "storage_report")
    rep = StorageMonitor(cfg).report()
    print(json.dumps(rep.to_dict(), indent=2) if args.json else rep.format_table())
    if args.save:
        out = cfg.path("reports")
        out.mkdir(parents=True, exist_ok=True)
        (out / "storage_report.json").write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    return 2 if rep.status == "OVER_LIMIT" else 0


if __name__ == "__main__":
    sys.exit(main())
