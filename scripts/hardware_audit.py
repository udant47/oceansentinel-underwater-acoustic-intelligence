"""Audit the machine and Python environment; writes JSON + Markdown to outputs/reports/."""

from __future__ import annotations

import json
import sys

from _common import base_parser, init

from oceansentinel.utils.hardware import format_audit, run_audit


def main() -> int:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "hardware_audit")
    audit = run_audit(cfg.root)
    out = cfg.path("reports")
    out.mkdir(parents=True, exist_ok=True)
    (out / "hardware_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    md = format_audit(audit)
    (out / "hardware_audit.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved to {out / 'hardware_audit.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
