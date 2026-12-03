"""Exploratory, model-based indication (NOT verification) of sperm-whale presence in the held-out recordings.

Runs Perch 2.0's own species head on every unknown_eval window and, as a control, on Pod.Cast val negative
windows, and reports where 'Physeter macrocephalus' ranks among Perch's 14,795 classes. Must run in .venv-tf.
"""

from __future__ import annotations

import csv
import json
import sys

import numpy as np
import soundfile as sf

from _common import base_parser, init

from oceansentinel.embed.extract import channel_stats_from_phase2, read_windows
from oceansentinel.preprocess import channels as ch
from oceansentinel.preprocess.adapters import get_adapter

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml", "configs/openset.yaml"]
TARGET = "Physeter macrocephalus"


def main() -> int:
    args = base_parser(__doc__).parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase5_sperm_check")
    import tensorflow as tf

    m, pre = cfg.get("models"), cfg.get("preprocess")
    mdir = cfg.root / m["checkpoint_dir"] / "perch" / m["perch"]["variant"]
    model = tf.saved_model.load(str(mdir))
    names = [r[0] for r in csv.reader(open(mdir / "assets" / "labels.csv", encoding="utf-8"))][1:]
    ti = names.index(TARGET)
    rows = read_windows(cfg.root / pre["output_dir"] / "windows" / "train_5s.csv.gz")
    chs = channel_stats_from_phase2(cfg.root / pre["output_dir"] / "recordings_preprocessed.csv")
    ad = get_adapter("perch", pre["backbones"])
    groups = {"sperm_unknown_eval": [r for r in rows if r["split"] == "unknown_eval"],
              "control_podcast_val_negative": [r for r in rows if r["split"] == "val" and r["label_status"] == "negative"
                                               and r["source_dataset"] == "orcasound_podcast"]}
    out = {}
    for name, rs in groups.items():
        by = {}
        for r in rs:
            by.setdefault(r["recording_id"], []).append(r)
        ranks, per_rec = [], {}
        for rid, rr in by.items():
            data, sr = sf.read(str(cfg.root / rr[0]["file_path"]), dtype="float32", always_2d=True)
            x = ad.to_rate(ch.apply(data, rr[0]["channel_method"], chs.get(rid)), sr)
            win = [(float(r["start_s"]), float(r["start_s"]) + float(r["duration_s"]) + float(r["padded_s"])) for r in rr]
            rec_ranks = []
            for b in range(0, len(win), 16):
                inp = ad.prepare(x, ad.sample_rate, win[b:b + 16], already_resampled=True).inputs
                logits = np.asarray(model.signatures["serving_default"](inputs=tf.constant(inp))["label"])
                rec_ranks += [int((row > row[ti]).sum()) + 1 for row in logits]
            ranks += rec_ranks
            per_rec[rid] = {"windows": len(rec_ranks), "median_rank": float(np.median(rec_ranks)),
                            "windows_rank<=10": int(np.sum(np.array(rec_ranks) <= 10)),
                            "windows_rank1": int(np.sum(np.array(rec_ranks) == 1))}
        ranks = np.array(ranks)
        out[name] = {"windows": int(len(ranks)), "median_rank": float(np.median(ranks)),
                     "frac_rank<=10": round(float((ranks <= 10).mean()), 4),
                     "frac_rank1": round(float((ranks == 1).mean()), 4), "per_recording": per_rec}
    out["interpretation"] = ("Model-based indication only. Perch was not trained or validated for sperm whales at "
                             "this site; a high rank is supporting evidence, a low rank is not evidence of absence.")
    rep = cfg.root / cfg.get("openset.reports_dir")
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "sperm_perch_indication.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_recording"} if isinstance(v, dict) else v
                      for k, v in out.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
