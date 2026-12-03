"""Semantic check that each checkpoint loaded correctly: run the model's own classifier head on a few
train windows with known labels and report the top predicted classes. (A wrongly loaded model gives
shapes that pass but predictions that make no sense.)

  .venv\\Scripts\\python scripts/models_verify.py --backbone panns_cnn14 --backbone ast
  .venv-tf\\Scripts\\python scripts/models_verify.py --backbone perch
"""

from __future__ import annotations

import csv
import json
import sys

import numpy as np

from _common import base_parser, init

from oceansentinel.embed.extract import read_windows

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml"]
TARGETS = {"perch": {"baleen_whale": "Megaptera novaeangliae", "toothed_whale": "Orcinus orca", "vessel": "Vehicle"},
           "audioset": {"baleen_whale": "Whale vocalization", "toothed_whale": "Whale vocalization",
                        "vessel": "Boat, Water vehicle"}}


def top(scores: np.ndarray, names: list[str], k: int = 3) -> list[list]:
    out = []
    for row in scores:
        i = np.argsort(row)[::-1][:k]
        out.append([[names[j], round(float(row[j]), 3)] for j in i])
    return out


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--backbone", action="append", required=True)
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "models_verify")
    m, pre = cfg.get("models"), cfg.get("preprocess")
    ck = cfg.root / m["checkpoint_dir"]
    report = {}
    for bb in args.backbone:
        rows = [r for r in read_windows(cfg.root / pre["output_dir"] / "windows" / f"{m['windows'][bb]}.csv.gz")
                if r["split"] == "train" and r["label_status"] in ("positive", "weak") and r["uncertain"] == "False"
                and "|" not in r["labels"]]
        res = {}
        for label in ("baleen_whale", "toothed_whale", "vessel"):
            pick = [r for r in rows if r["labels"] == label]
            pick = sorted(pick, key=lambda r: -float(r["max_overlap_s"] or 0))[:4]
            if not pick:
                continue
            from oceansentinel.embed.extract import channel_stats_from_phase2
            from oceansentinel.preprocess import channels as ch
            from oceansentinel.preprocess.adapters import get_adapter
            import soundfile as sf

            ad = get_adapter(bb, pre["backbones"])
            chs = channel_stats_from_phase2(cfg.root / pre["output_dir"] / "recordings_preprocessed.csv")
            batch = []
            for r in pick:
                data, sr = sf.read(str(cfg.root / r["file_path"]), dtype="float32", always_2d=True)
                xx = ad.to_rate(ch.apply(data, r["channel_method"], chs.get(r["recording_id"])), sr)
                s = float(r["start_s"])
                batch.append(ad.prepare(xx, ad.sample_rate, [(s, s + float(r["duration_s"]) + float(r["padded_s"]))],
                                        already_resampled=True).inputs)
            x = np.concatenate(batch)
            if bb == "panns_cnn14":
                import torch
                from oceansentinel.embed.panns_cnn14 import load_cnn14

                names = [v for _, v in sorted(json.loads((ck / "ast" / "config.json").read_text())["id2label"].items(),
                                              key=lambda kv: int(kv[0]))]   # same AudioSet 527 ordering
                mdl = load_cnn14(str(ck / "panns_cnn14" / m["panns_cnn14"]["files"]["weights"]))
                with torch.inference_mode():
                    sc = mdl(torch.from_numpy(x))["clipwise"].numpy()
            elif bb == "ast":
                import torch
                from transformers import ASTForAudioClassification

                mdl = ASTForAudioClassification.from_pretrained(str(ck / "ast"), local_files_only=True).eval()
                names = [mdl.config.id2label[i] for i in range(mdl.config.num_labels)]
                with torch.inference_mode():
                    sc = torch.sigmoid(mdl(input_values=torch.from_numpy(x)).logits).numpy()
            else:
                import tensorflow as tf

                mdl = tf.saved_model.load(str(ck / "perch" / m["perch"]["variant"]))
                with open(ck / "perch" / m["perch"]["variant"] / "assets" / "labels.csv", encoding="utf-8") as fh:
                    names = [r[0] for r in csv.reader(fh)]
                logits = np.asarray(mdl.signatures["serving_default"](inputs=tf.constant(x))["label"])
                if len(names) == logits.shape[1] + 1:      # header row
                    names = names[1:]
                sc = logits
            target = TARGETS[bb if bb == "perch" else "audioset"].get(label)
            ranks = None
            if target in names:
                ti = names.index(target)
                ranks = [int((row > row[ti]).sum()) + 1 for row in sc]
            res[label] = {"windows": [r["window_id"] for r in pick], "top3": top(sc, names),
                          "target_class": target, "target_rank_of": len(names), "target_ranks": ranks}
        report[bb] = res
    out = cfg.root / m["reports_dir"] / f"semantic_check_{'_'.join(args.backbone)}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
