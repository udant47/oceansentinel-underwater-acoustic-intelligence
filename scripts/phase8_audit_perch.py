"""Phase 8 audit (TensorFlow env): independently recompute one figure example from raw audio.

  .venv-tf\\Scripts\\python scripts/phase8_audit_perch.py [--example-id test-hb_fp_call-...]

Recomputes, without reading the stored maps first: the prediction, Perch-CAM (and its completeness), the full
16 x 8 noise-floor occlusion map, deletion of the top 12.5 % cells, 50 fresh random 12.5 % deletions, the
head-randomised maps, and spectral checks of the masked audio (masked region at the floor, the rest unchanged).
Then compares everything with the stored npz. Output: outputs/reports/phase8/audit_perch_example.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

from _common import base_parser, init

from oceansentinel.xai.faithfulness import order_from_map
from oceansentinel.xai.perch import LinearHead, PerchRunner
from oceansentinel.xai.regions import Grid, STFTMasker

sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from phase8_perch import CONFIGS, SR, load_waveforms  # noqa: E402


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--example-id", default=None)
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase8_audit_perch")
    X = cfg.get("xai")
    out = cfg.root / X["output_dir"]
    ex = json.loads((out / "examples.json").read_text())
    if args.example_id is None:   # the fig2 example: first test humpback-call false positive by id
        args.example_id = sorted(e["example_id"] for e in ex if e["split"] == "test" and e["category"] == "hb_fp_call")[0]
    e = next(x for x in ex if x["example_id"] == args.example_id)
    stored = dict(np.load(out / "attributions" / f"{e['example_id']}.npz"))
    runner = PerchRunner(cfg.root / cfg.get("models.checkpoint_dir") / "perch" / cfg.get("models.perch.variant"))
    head = LinearHead(cfg.root)
    grid = Grid(5.0, X["grid"]["time_cells"], X["grid"]["freq_bands"], X["perch_mel"]["fmin"], X["perch_mel"]["fmax"])
    x = load_waveforms(cfg, [e])[e["example_id"]]
    o = runner.run(x[None], spatial=True)
    lg0 = float(head.logit(o["embedding"])[0])
    p0 = float(head.prob(o["embedding"])[0])
    sk_p = float(1 / (1 + np.exp(-head.model.logit(o["embedding"])[0] / head.T)))   # the Phase 4B Model object itself
    cam = head.cam(o["spatial_embedding"])[0]
    m = STFTMasker(x, SR, X["stft"]["n_fft"], X["stft"]["hop"], X["noise_floor_percentile"])
    cells = grid.cells()
    frames = np.stack([m.apply([(tr, fr)], "noise_floor") for _, _, tr, fr in cells])
    Eo = runner.run(frames)["embedding"]
    occ = (lg0 - head.logit(Eo)).reshape(16, 8)
    k = len(cells) // 8                                            # 12.5 % = 16 cells
    top = order_from_map(occ)[:k]
    p_top = float(head.prob(runner.run(m.apply([(cells[i][2], cells[i][3]) for i in top], "noise_floor")[None])["embedding"])[0])
    rng = np.random.default_rng(123)
    rsets = [rng.choice(len(cells), k, replace=False) for _ in range(50)]
    pr = head.prob(runner.run(np.stack([m.apply([(cells[i][2], cells[i][3]) for i in s], "noise_floor") for s in rsets]))["embedding"])
    # randomised head (seed 0) recomputed from fresh embeddings
    w0 = head.randomized(0)
    lr0 = float(((o["embedding"][0] - head.mu) / head.sigma) @ w0 + head.b)
    occ_r0 = (lr0 - (((Eo - head.mu) / head.sigma) @ w0 + head.b)).reshape(16, 8)
    cam_r0 = head.cam(o["spatial_embedding"], w0)[0]
    # spectral check of the masked audio for the top-16 deletion
    y = m.apply([(cells[i][2], cells[i][3]) for i in top], "noise_floor")
    my = STFTMasker(y, SR, X["stft"]["n_fft"], X["stft"]["hop"], X["noise_floor_percentile"])
    mask = m.region_mask([(cells[i][2], cells[i][3]) for i in top])
    inside_ratio = float(np.median(my.mag[mask] / (m.floor.repeat(m.mag.shape[1], 1)[mask] + 1e-12)))
    outside = ~mask
    interior = outside.copy()
    interior[:, :] = outside                                         # bins far (> 2 frames) from any masked bin
    from scipy.ndimage import binary_dilation
    interior = ~binary_dilation(mask, iterations=3)
    outside_dev = float(np.median(np.abs(20 * np.log10((my.mag[interior] + 1e-9) / (m.mag[interior] + 1e-9)))))
    res = {"example_id": e["example_id"], "recording_id": e["recording_id"], "start_s": e["start_s"],
           "phase6_p": e["p_srkw"], "phase5_unfamiliarity": e["unfamiliarity"], "phase7_anomaly": e["anomaly_score"], "phase6_state": e["state"],
           "recomputed_p": p0, "recomputed_p_via_phase4b_model_object": sk_p, "stored_p": None,
           "cam_completeness_error": float(abs(cam.sum() + head.b - lg0)),
           "cam_max_abs_diff_vs_stored": float(np.abs(cam - stored["cam"]).max()),
           "occlusion_max_abs_diff_vs_stored": float(np.abs(occ - stored["occ_noise_floor"]).max()),
           "top16_identical_to_stored_order": bool(set(top) == set(order_from_map(stored["occ_noise_floor"])[:k])),
           "p_after_top16_deletion": p_top, "stored_del_occlusion_step2": float(stored["del_occlusion"][2]),
           "random16_deletion_p": {"mean": float(pr.mean()), "median": float(np.median(pr)), "min": float(pr.min()), "max": float(pr.max()),
                                   "fraction_below_0.5": float((pr < 0.5).mean()), "n": len(pr)},
           "stored_random_step2": [float(stored[k_][2]) for k_ in stored if k_.startswith("del_random") and k_[10:].isdigit()],
           "randhead0_occ_max_abs_diff_vs_stored": float(np.abs(occ_r0 - stored["occ_randhead0"]).max()),
           "randhead0_cam_max_abs_diff_vs_stored": float(np.abs(cam_r0 - stored["cam_randhead0"]).max()),
           "masked_audio": {"median_mag_over_floor_inside_mask": inside_ratio, "median_abs_db_change_away_from_mask": outside_dev},
           "occlusion_positive_cells": int((occ > 0).sum()), "occlusion_negative_cells": int((occ < 0).sum())}
    (cfg.root / X["reports_dir"] / "audit_perch_example.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
