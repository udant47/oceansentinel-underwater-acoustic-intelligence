"""Phase 7 controlled perturbation set: embed perturbed copies of real *validation* windows.

Perch (TensorFlow env):  .venv-tf\\Scripts\\python scripts/phase7_synthetic_embed.py --backbone perch
AST (PyTorch env):       .venv\\Scripts\\python scripts/phase7_synthetic_embed.py --backbone ast --device cuda

Carriers: ``--n`` validation Pod.Cast SRKW-negative windows ("background") and ``--n`` validation SRKW-call
windows, sampled evenly across recordings with a fixed seed, unpadded and without the uncertain flag.
Perturbations: ``anomaly.synthetic.default_specs``. Output (separate from all real stores, never used for
training or threshold selection): ``data/embeddings/_p7_synthetic/<backbone>.npz``.
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from collections import defaultdict

import numpy as np

from _common import base_parser, init

from oceansentinel.anomaly.synthetic import default_specs, perturb
from oceansentinel.embed.extract import _segments, channel_stats_from_phase2, read_windows
from oceansentinel.embed.models import build_embedder
from oceansentinel.preprocess.adapters import get_adapter
from oceansentinel.preprocess.pipeline import PeakRSS

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml"]


def pick(rows, n, seed):
    """Round-robin over recordings (sorted), random order within a recording, fixed seed."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for r in rows:
        by[r["recording_id"]].append(r)
    queues = {k: list(rng.permutation(len(v))) for k, v in sorted(by.items())}
    out = []
    while len(out) < n and any(queues.values()):
        for k in sorted(queues):
            if queues[k] and len(out) < n:
                out.append(by[k][queues[k].pop()])
    return out


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--backbone", required=True, choices=["perch", "ast"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, f"phase7_synth_{args.backbone}")
    m, pre = cfg.get("models"), cfg.get("preprocess")
    rows = read_windows(cfg.root / pre["output_dir"] / "windows" / f"{m['windows'][args.backbone]}.csv.gz")
    ok = [r for r in rows if r["split"] == "val" and r["source_dataset"] == "orcasound_podcast"
          and r["uncertain"] == "False" and float(r["padded_s"]) == 0.0]
    carriers = {"background": pick([r for r in ok if r["label_status"] == "negative"], args.n, 0),
                "srkw": pick([r for r in ok if r["label_status"] == "positive"], args.n, 1)}
    specs = default_specs()
    adapter = get_adapter(args.backbone, pre["backbones"])
    emb = build_embedder(args.backbone, m, cfg.root, args.device, "fp32")
    chst = channel_stats_from_phase2(cfg.root / pre["output_dir"] / "recordings_preprocessed.csv")
    sr = adapter.sample_rate
    out = defaultdict(list)
    t0 = time.perf_counter()
    with PeakRSS() as mem:
        for ctype, cs in carriers.items():
            by = defaultdict(list)
            for r in cs:
                by[r["recording_id"]].append(r)
            for rid, rs in sorted(by.items()):
                rs.sort(key=lambda r: float(r["start_s"]))
                for seg_rows, x, seg_start, _, _ in _segments(cfg.root, rs, adapter, chst.get(rid), 400.0):
                    for r in seg_rows:
                        dur = float(r["duration_s"])
                        a = int(round((float(r["start_s"]) - seg_start) * sr))
                        w = x[a:a + int(round(dur * sr))]
                        batch_in, meta = [], []
                        for spec in specs[ctype]:
                            rng = np.random.default_rng(zlib.crc32(f"{r['window_id']}|{spec}".encode()))
                            y = perturb(w, sr, spec, rng)
                            batch_in.append(adapter.prepare(y, sr, [(0.0, dur)], already_resampled=True).inputs[0])
                            meta.append(spec)
                        X = np.concatenate([emb.embed(np.stack(batch_in[b:b + args.batch_size]))[emb.layers[0]]
                                            for b in range(0, len(batch_in), args.batch_size)])
                        if not np.isfinite(X).all():
                            raise ValueError(f"non-finite embedding for {r['window_id']}")
                        out["X"].append(X.astype(np.float16))
                        out["spec"] += meta
                        out["carrier_type"] += [ctype] * len(meta)
                        for c in ("window_id", "recording_id", "group_id"):
                            out[c] += [r[c]] * len(meta)
    el = time.perf_counter() - t0
    dst = cfg.root / m["embeddings_dir"] / "_p7_synthetic"
    dst.mkdir(parents=True, exist_ok=True)
    f = dst / f"{args.backbone}.npz"
    np.savez_compressed(f, X=np.concatenate(out["X"]), **{k: np.array(v, dtype=object).astype(str) for k, v in out.items() if k != "X"})
    summary = {"backbone": args.backbone, "windows": len(out["spec"]), "carriers": {k: len(v) for k, v in carriers.items()},
               "carrier_recordings": {k: len({r["recording_id"] for r in v}) for k, v in carriers.items()},
               "specs": specs, "elapsed_s": round(el, 1), "windows_per_s": round(len(out["spec"]) / el, 2),
               "peak_rss_mb": round(mem.peak / 1e6, 1), "file_mb": round(f.stat().st_size / 1e6, 2)}
    rep = cfg.root / "outputs/reports/phase7"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"synthetic_embed_{args.backbone}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "specs"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
