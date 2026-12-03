"""Load and validate the config (plus optional overrides) and print the merged result."""

from __future__ import annotations

import sys

import yaml

from _common import base_parser

from oceansentinel.utils.config import ConfigError, load_config


def main() -> int:
    args = base_parser(__doc__).parse_args()
    try:
        cfg = load_config(args.config, overrides=args.override, sets=args.sets)
    except ConfigError as exc:
        print(f"INVALID CONFIG: {exc}", file=sys.stderr)
        return 1
    print(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    print(f"OK: {', '.join(str(s) for s in cfg.sources)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
