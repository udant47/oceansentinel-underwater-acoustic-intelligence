"""Phase 8 Perch attributions (TensorFlow environment).

  .venv-tf\\Scripts\\python scripts/phase8_perch.py [--limit N] [--only-split val|test]

For every example in outputs/phase8/examples.json (written by ``phase8_run.py --stage select``):
reproduce the stored prediction, Perch-CAM (exact logit decomposition on Perch's 16 x 4 spatial grid),
STFT occlusion on a 16 x 8 time x mel-band grid (noise-floor fill; validation also zero and local-mean fills),
1-D band and time occlusion, deletion / insertion curves (CAM order, occlusion order, random orders),
head-randomisation maps, and (validation subset) stability under small perturbations.
Also runs alignment checks with synthetic tones / bursts. Results: outputs/phase8/attributions/*.npz + json.
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from collections import defaultdict

import numpy as np

from _common import base_parser, init

from oceansentinel.anomaly.synthetic import perturb
from oceansentinel.embed.extract import _segments, channel_stats_from_phase2
from oceansentinel.preprocess.adapters import get_adapter
from oceansentinel.preprocess.pipeline import PeakRSS
from oceansentinel.xai.faithfulness import order_from_map, random_orders, step_sets
from oceansentinel.xai.perch import LinearHead, PerchRunner
from oceansentinel.xai.regions import Grid, STFTMasker, cam_to_grid

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml", "configs/xai.yaml"]
SR = 32000


def load_waveforms(cfg, examples):
    pre = cfg.get("preprocess")
    adapter = get_adapter("perch", pre["backbones"])
    chst = channel_stats_from_phase2(cfg.root / pre["output_dir"] / "recordings_preprocessed.csv")
    by = defaultdict(list)
    for e in examples:
        by[e["recording_id"]].append(e)
    wav = {}
    for rid, es in by.items():
        rows = sorted(({**e, "start_s": str(e["start_s"]), "duration_s": str(e["duration_s"])} for e in es), key=lambda r: float(r["start_s"]))
        for seg_rows, x, seg_start, _, _ in _segments(cfg.root, rows, adapter, chst.get(rid), 600.0):
            for r in seg_rows:
                a = int(round((float(r["start_s"]) - seg_start) * SR))
                w = np.asarray(x[a:a + 160000], np.float32)
                if len(w) != 160000:
                    raise ValueError(f"{r['example_id']}: short window ({len(w)})")
                wav[r["example_id"]] = w
    return wav


def alignment_checks(runner, grid):
    t = np.arange(160000) / SR
    rng = np.random.default_rng(0)
    out = {"tones": [], "bursts": []}
    fs = [200, 500, 1000, 2000, 3000, 5000, 8000, 12000]
    X = np.stack([0.5 * np.sin(2 * np.pi * f * t) for f in fs]).astype(np.float32)
    o = runner.run(X, spatial=True)
    fe = grid.freq_edges()
    for i, f in enumerate(fs):
        b = int(o["spectrogram"][i].mean(0).argmax())
        band_expected = int(np.searchsorted(fe, f, side="right") - 1)
        band_of_bin = b // (128 // grid.freq_bands)
        out["tones"].append({"hz": f, "perch_mel_bin": b, "band_from_bin": band_of_bin, "band_from_hz": band_expected,
                             "aligned": band_of_bin == band_expected})
    base = 0.001 * rng.normal(size=160000).astype(np.float32)
    Xb = np.stack([base.copy() for _ in range(4)])
    starts = [0.4, 1.6, 3.0, 4.4]
    for j, s in enumerate(starts):
        a = int(s * SR)
        Xb[j, a:a + int(0.2 * SR)] += 0.5 * np.sin(2 * np.pi * 2000 * t[: int(0.2 * SR)])
    ob, o0 = runner.run(Xb, spatial=True), runner.run(base[None], spatial=True)
    for j, s in enumerate(starts):
        d = np.linalg.norm(ob["spatial_embedding"][j] - o0["spatial_embedding"][0], axis=-1).mean(1)
        exp = int((s + 0.1) / (5.0 / 16))
        out["bursts"].append({"start_s": s, "argmax_time_cell": int(d.argmax()), "expected_cell": exp,
                              "aligned": abs(int(d.argmax()) - exp) <= 1,
                              "spectrogram_peak_frame": int(ob["spectrogram"][j].mean(1).argmax()), "expected_frame": int((s + 0.1) * 100)})
    return out


def occlusion(runner, head, masker, grid, how, heads=()):
    """Single-cell occlusion: delta logit (original - masked) per cell; also for extra heads."""
    cells = grid.cells()
    frames = np.stack([masker.apply([(tr, fr)], how) for _, _, tr, fr in cells])
    E = runner.run(frames)["embedding"]
    shape = (grid.time_cells, grid.freq_bands)
    return E, shape


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only-split", default=None)
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase8_perch")
    X = cfg.get("xai")
    out = cfg.root / X["output_dir"] / "attributions"
    out.mkdir(parents=True, exist_ok=True)
    examples = json.loads((cfg.root / X["output_dir"] / "examples.json").read_text())
    if args.only_split:
        examples = [e for e in examples if e["split"] == args.only_split]
    if args.limit:
        examples = examples[: args.limit]
    runner = PerchRunner(cfg.root / cfg.get("models.checkpoint_dir") / "perch" / cfg.get("models.perch.variant"), batch=32)
    head = LinearHead(cfg.root)
    grid = Grid(5.0, X["grid"]["time_cells"], X["grid"]["freq_bands"], X["perch_mel"]["fmin"], X["perch_mel"]["fmax"])
    F = X["faithfulness"]
    rand_w = [head.randomized(s) for s in range(3)]
    summary = {"examples": {}, "alignment": alignment_checks(runner, grid), "grid": {"time_edges": grid.time_edges().tolist(),
               "freq_edges_hz": grid.freq_edges().tolist()}}
    t_all = time.perf_counter()
    prev = out / "perch_summary.json"
    if prev.exists():                                   # resume: keep finished examples (atomic npz per example)
        old = json.loads(prev.read_text()).get("examples", {})
        summary["examples"].update({k: v for k, v in old.items() if (out / f"{k}.npz").exists()})
        summary["resumed_examples"] = len(summary["examples"])
    stab_left = X["stability"]["n_val"] - sum(1 for v in summary["examples"].values() if "stab_p_gain_6" in v)
    examples = [e for e in examples if e["example_id"] not in summary["examples"]]
    wav = load_waveforms(cfg, examples)
    with PeakRSS() as mem:
        for k, e in enumerate(examples):
            t0 = time.perf_counter()
            eid = e["example_id"]
            x = wav[eid]
            base = runner.run(x[None], spatial=True)
            E0, S0 = base["embedding"][0], base["spatial_embedding"][0]
            lg0 = float(head.logit(E0[None])[0])
            p0 = float(head.prob(E0[None])[0])
            cam = head.cam(S0[None])[0]                                    # (16, 4)
            m = STFTMasker(x, SR, X["stft"]["n_fft"], X["stft"]["hop"], X["noise_floor_percentile"])
            rt = runner.run(m.roundtrip()[None])["embedding"]
            rec = {"p_reproduced": p0, "p_phase6": e["p_srkw"], "abs_p_diff": abs(p0 - e["p_srkw"]), "logit": lg0,
                   "roundtrip_abs_logit_diff": float(abs(head.logit(rt)[0] - lg0)),
                   "cam_completeness_error": float(abs(cam.sum() + head.b - lg0)), "category": e["category"], "split": e["split"]}
            arrays = {"cam": cam.astype(np.float32), "spectrogram": base["spectrogram"][0].astype(np.float16),
                      "waveform_rms": np.float32(np.sqrt(np.mean(x ** 2)))}
            fills = X["fills"] if e["split"] == "val" else ["noise_floor"]
            occ = {}
            for how in fills:
                Eo, shape = occlusion(runner, head, m, grid, how)
                occ[how] = (lg0 - head.logit(Eo)).reshape(shape)
                arrays[f"occ_{how}"] = occ[how].astype(np.float32)
                if how == "noise_floor":
                    for s, w in enumerate(rand_w):                      # model randomisation (head weights permuted)
                        lr = (E0 - head.mu) / head.sigma @ w + head.b
                        arrays[f"occ_randhead{s}"] = (lr - (((Eo - head.mu) / head.sigma) @ w + head.b)).reshape(shape).astype(np.float32)
                        arrays[f"cam_randhead{s}"] = head.cam(S0[None], w)[0].astype(np.float32)
            # 1-D masks
            fe, te = grid.freq_edges(), grid.time_edges()
            Eb = runner.run(np.stack([m.apply([((0, 5.0), (fe[j], fe[j + 1]))], "noise_floor") for j in range(grid.freq_bands)]))["embedding"]
            Et = runner.run(np.stack([m.apply([((te[i], te[i + 1]), (0, SR / 2 + 1))], "noise_floor") for i in range(grid.time_cells)]))["embedding"]
            arrays["occ_band"] = (lg0 - head.logit(Eb)).astype(np.float32)
            arrays["occ_time"] = (lg0 - head.logit(Et)).astype(np.float32)
            arrays["p_band_masked"] = head.prob(Eb).astype(np.float32)
            # deletion / insertion
            cells = grid.cells()
            orders = {"cam": order_from_map(cam_to_grid(cam, grid.freq_bands)), "occlusion": order_from_map(occ["noise_floor"])}
            for r_, o_ in enumerate(random_orders(len(cells), F["random_orders"], zlib.crc32(eid.encode()))):
                orders[f"random{r_}"] = o_
            for name, order in orders.items():
                sets = step_sets(order, F["steps"])
                regs = lambda idx: [(cells[i][2], cells[i][3]) for i in idx]  # noqa: E731
                all_idx = np.arange(len(cells))
                fr_del = np.stack([m.apply(regs(s), "noise_floor") if len(s) else x for s in sets])
                fr_ins = np.stack([m.apply(regs(np.setdiff1d(all_idx, s)), "noise_floor") if len(s) < len(cells) else x for s in sets])
                arrays[f"del_{name}"] = head.prob(runner.run(fr_del)["embedding"]).astype(np.float32)
                arrays[f"ins_{name}"] = head.prob(runner.run(fr_ins)["embedding"]).astype(np.float32)
            if e["split"] == "val":                                      # fill comparison: deletion by own map
                for how in fills:
                    if how == "noise_floor":
                        continue
                    sets = step_sets(order_from_map(occ[how]), F["steps"])
                    fr = np.stack([m.apply([(cells[i][2], cells[i][3]) for i in s], how) if len(s) else x for s in sets])
                    arrays[f"del_own_{how}"] = head.prob(runner.run(fr)["embedding"]).astype(np.float32)
                    rs = step_sets(random_orders(len(cells), 1, zlib.crc32((eid + how).encode()))[0], F["steps"])
                    fr = np.stack([m.apply([(cells[i][2], cells[i][3]) for i in s], how) if len(s) else x for s in rs])
                    arrays[f"del_random_{how}"] = head.prob(runner.run(fr)["embedding"]).astype(np.float32)
            # stability (first validation examples predicted positive)
            if e["split"] == "val" and p0 >= 0.5 and stab_left > 0:
                stab_left -= 1
                for spec in X["stability"]["perturbations"]:
                    xp = perturb(x, SR, spec, np.random.default_rng(zlib.crc32((eid + spec).encode())))
                    bp = runner.run(xp[None], spatial=True)
                    mp = STFTMasker(xp, SR, X["stft"]["n_fft"], X["stft"]["hop"], X["noise_floor_percentile"])
                    lgp = float(head.logit(bp["embedding"])[0])
                    Eo, shape = occlusion(runner, head, mp, grid, "noise_floor")
                    key = spec.replace(":", "_").replace("@", "_")
                    arrays[f"stab_cam_{key}"] = head.cam(bp["spatial_embedding"])[0].astype(np.float32)
                    arrays[f"stab_occ_{key}"] = (lgp - head.logit(Eo)).reshape(shape).astype(np.float32)
                    rec[f"stab_p_{key}"] = float(head.prob(bp["embedding"])[0])
            for kk, v in arrays.items():
                if isinstance(v, np.ndarray) and v.dtype.kind == "f" and not np.isfinite(v.astype(np.float32)).all():
                    raise ValueError(f"{eid}: non-finite values in {kk}")
            np.savez_compressed(out / f"{eid}.npz", **arrays)
            rec["seconds"] = round(time.perf_counter() - t0, 1)
            summary["examples"][eid] = rec
            print(f"[{k + 1}/{len(examples)}] {eid} p={p0:.3f} (phase6 {e['p_srkw']:.3f}) {rec['seconds']}s", flush=True)
            (out / "perch_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    summary["total_seconds"] = round(time.perf_counter() - t_all, 1)
    summary["peak_rss_mb"] = round(mem.peak / 1e6, 1)
    (out / "perch_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
