"""Phase 8 audit correction (TensorFlow env): local-mean occlusion + low-fraction deletion for every example.

Why: the audit found that noise-floor masking itself creates SRKW evidence (validation negatives: median
p 0.011 -> 0.18 after masking a random 12.5 % of cells; zero fill: 0.64), while local-mean masking keeps
p at 0.011-0.022 up to 25 %. Deletion is therefore re-measured with local-mean fill and only up to 25 % of the
cells (steps 0-4 of 16), where validation negatives show no artefact. Resumable; writes
outputs/phase8/attributions_localmean/<example_id>.npz and leaves the original maps untouched.

  .venv-tf\\Scripts\\python scripts/phase8_perch_localmean.py
"""

from __future__ import annotations

import json
import sys
import time
import zlib

import numpy as np

from _common import base_parser, init

from oceansentinel.xai.faithfulness import order_from_map, random_orders, step_sets
from oceansentinel.xai.perch import LinearHead, PerchRunner
from oceansentinel.xai.regions import Grid, STFTMasker, cam_to_grid

sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from phase8_perch import CONFIGS, SR, load_waveforms  # noqa: E402

MAX_STEP = 4          # 4/16 = 25 % of the cells


def main() -> int:
    p = base_parser(__doc__)
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase8_localmean")
    X = cfg.get("xai")
    base = cfg.root / X["output_dir"]
    out = base / "attributions_localmean"
    out.mkdir(parents=True, exist_ok=True)
    examples = [e for e in json.loads((base / "examples.json").read_text()) if not (out / f"{e['example_id']}.npz").exists()]
    runner = PerchRunner(cfg.root / cfg.get("models.checkpoint_dir") / "perch" / cfg.get("models.perch.variant"))
    head = LinearHead(cfg.root)
    grid = Grid(5.0, X["grid"]["time_cells"], X["grid"]["freq_bands"], X["perch_mel"]["fmin"], X["perch_mel"]["fmax"])
    cells = grid.cells()
    wav = load_waveforms(cfg, examples)
    for n, e in enumerate(examples):
        t0 = time.perf_counter()
        eid = e["example_id"]
        old = np.load(base / "attributions" / f"{eid}.npz")
        x = wav[eid]
        E0 = runner.run(x[None])["embedding"]
        lg0 = float(head.logit(E0)[0])
        m = STFTMasker(x, SR, X["stft"]["n_fft"], X["stft"]["hop"], X["noise_floor_percentile"])
        if "occ_local_mean" in old.files:
            occ = old["occ_local_mean"]
        else:
            Eo = runner.run(np.stack([m.apply([(tr, fr)], "local_mean") for _, _, tr, fr in cells]))["embedding"]
            occ = (lg0 - head.logit(Eo)).reshape(grid.time_cells, grid.freq_bands).astype(np.float32)
        arr = {"occ_local_mean": occ}
        orders = {"occ_local_mean": order_from_map(occ), "occ_noise_floor": order_from_map(old["occ_noise_floor"]),
                  "cam": order_from_map(cam_to_grid(old["cam"], grid.freq_bands))}
        for r_, o_ in enumerate(random_orders(len(cells), 3, zlib.crc32((eid + "lm").encode()))):
            orders[f"random{r_}"] = o_
        for name, order in orders.items():
            sets = step_sets(order, X["faithfulness"]["steps"])[: MAX_STEP + 1]
            fr = np.stack([m.apply([(cells[i][2], cells[i][3]) for i in s], "local_mean") if len(s) else x for s in sets])
            arr[f"del_{name}"] = head.prob(runner.run(fr)["embedding"]).astype(np.float32)
        np.savez_compressed(out / f"{eid}.npz", **arr)
        print(f"[{n + 1}/{len(examples)}] {eid} {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
