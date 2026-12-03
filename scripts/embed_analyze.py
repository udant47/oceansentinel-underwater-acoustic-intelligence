"""Representation comparison on train+val embeddings for every backbone and layer (test never loaded).

Writes outputs/reports/embeddings/analysis.json and figures/*.png.
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _common import base_parser, init  # noqa: E402

from oceansentinel.embed.analysis import (evaluate, load, projections, recording_task, separability,  # noqa: E402
                                          window_task)

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml"]
COLORS = {"baleen_whale": "#1f77b4", "toothed_whale": "#d62728", "srkw_negative": "#7f7f7f",
          "vessel": "#2ca02c", "unlabeled(MBARI)": "#bcbd22", "unknown(sperm)": "#9467bd"}


def main() -> int:
    args = base_parser(__doc__).parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "embed_analyze")
    m = cfg.get("models")
    rep = cfg.root / m["reports_dir"]
    figs = rep / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    out: dict = {"note": "train+val only; test embeddings were not loaded"}
    for bb in ("perch", "panns_cnn14", "ast"):
        d = load(cfg.root / m["embeddings_dir"] / bb)
        if not d["layers"]:
            out[bb] = {"status": "no embeddings found"}
            continue
        extra = load(cfg.root / m["embeddings_dir"] / bb, splits=("unlabeled", "unknown_eval"))
        res: dict = {"attrs": {k: str(v) for k, v in d["attrs"].items()}, "layers": {}}
        idx, y, g = window_task(d)
        pidx, py, pg = window_task(d, podcast_only=True)
        splits = d["meta"]["split"]
        res["window_task_counts"] = {c: int((y == c).sum()) for c in sorted(set(y))}
        for layer, X in d["layers"].items():
            L: dict = {}
            L["calls_3class"] = evaluate(X[idx], y, g, splits[idx])
            L["srkw_detection_podcast_only"] = evaluate(X[pidx], py, pg, splits[pidx])
            RX, Ry, Rg, rids = recording_task(d, layer)
            rsplit = np.array([splits[d["meta"]["recording_id"] == r][0] for r in rids])
            L["vessel_recording_level"] = evaluate(RX, Ry, Rg, rsplit)
            L["separability"] = separability(X[idx], y)
            res["layers"][layer] = L
            # projections: labelled dev windows + exploratory unlabeled/unknown windows
            ex_layer = extra["layers"].get(layer)
            allX = X[idx]
            ally = y.copy().astype(object)
            vmask = d["meta"]["label_status"] == "weak"
            allX = np.concatenate([allX, X[vmask]])
            ally = np.concatenate([ally, np.array(["vessel"] * int(vmask.sum()), dtype=object)])
            if ex_layer is not None:
                lab = np.where(extra["meta"]["split"] == "unlabeled", "unlabeled(MBARI)", "unknown(sperm)")
                allX = np.concatenate([allX, ex_layer])
                ally = np.concatenate([ally, lab.astype(object)])
            rng = np.random.default_rng(0)
            keep = rng.choice(len(ally), size=min(6000, len(ally)), replace=False)
            proj = projections(allX[keep])
            for kind in ("pca", "umap"):
                if kind not in proj:
                    continue
                fig, ax = plt.subplots(figsize=(6.5, 5.2))
                for c in COLORS:
                    s = ally[keep] == c
                    if s.any():
                        ax.scatter(proj[kind][s, 0], proj[kind][s, 1], s=4, alpha=0.5, c=COLORS[c],
                                   label=f"{c} ({int(s.sum())})")
                title = f"{bb} / {layer}: {kind.upper()}"
                if kind == "pca":
                    title += f" (var {proj['pca_var'][0]:.2f}, {proj['pca_var'][1]:.2f})"
                ax.set_title(title, fontsize=10)
                ax.legend(fontsize=7, markerscale=3, loc="best")
                ax.set_xticks([]), ax.set_yticks([])
                fig.text(0.01, 0.01, "vessel = weak recording-level label; MBARI/sperm exploratory only", fontsize=6)
                fig.tight_layout()
                fig.savefig(figs / f"{bb}_{layer}_{kind}.png", dpi=130)
                plt.close(fig)
            if "umap_error" in proj:
                L["umap_error"] = proj["umap_error"]
        out[bb] = res
    (rep / "analysis.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    for bb, r in out.items():
        if not isinstance(r, dict) or "layers" not in r:
            continue
        for layer, L in r["layers"].items():
            print(bb, layer,
                  "calls3 F1 %.3f %s" % (L["calls_3class"]["group_cv"]["macro_f1"], L["calls_3class"]["group_cv"]["macro_f1_95ci"]),
                  "srkw F1 %.3f %s" % (L["srkw_detection_podcast_only"]["group_cv"]["macro_f1"],
                                      L["srkw_detection_podcast_only"]["group_cv"]["macro_f1_95ci"]),
                  "vessel F1 %.3f" % L["vessel_recording_level"]["group_cv"]["macro_f1"],
                  "sil %.3f" % L["separability"]["silhouette_cosine"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
