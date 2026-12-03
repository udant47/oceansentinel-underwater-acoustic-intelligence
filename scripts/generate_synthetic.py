"""Generate a tiny synthetic labelled dataset (for pipeline checks only, never for evaluation)."""

from __future__ import annotations

import sys

from _common import base_parser, init

from oceansentinel.data.synthetic import write_synthetic_dataset
from oceansentinel.utils.storage import StorageMonitor


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--per-class", type=int, default=3)
    p.add_argument("--duration", type=float, default=5.0)
    args = p.parse_args()
    cfg = init(args, "generate_synthetic")
    sr = cfg.get("audio.target_sample_rate")
    estimate = int(4 * args.per_class * args.duration * sr * 2 * 1.05)  # 4 classes, PCM16, + headers
    StorageMonitor(cfg).check_can_write(estimate)
    manifest = write_synthetic_dataset(cfg.path("data_synthetic"), sr, args.per_class, args.duration,
                                       cfg.get("project.seed"))
    print(f"Wrote {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
