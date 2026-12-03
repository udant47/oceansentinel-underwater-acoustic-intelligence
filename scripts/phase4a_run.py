"""Phase 4A: audit, eligibility manifests, leakage analysis and frozen-embedding baselines.

Development data only (train + val). Test embeddings are never loaded; the audit reads test
*metadata* to verify alignment. Outputs: data/processed/eligibility/, outputs/reports/phase4a/.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve  # noqa: E402

from _common import base_parser, init  # noqa: E402

from oceansentinel.train import baselines as B  # noqa: E402
from oceansentinel.train.data import audit, load_dev  # noqa: E402
from oceansentinel.train.eligibility import recording_table, window_statuses  # noqa: E402
from oceansentinel.train.leakage import random_vs_grouped, recording_identity_probe, similarity_by_relation  # noqa: E402
from oceansentinel.utils.tracking import ExperimentRun  # noqa: E402

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml", "configs/training.yaml"]


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def task_data(d, task, tcfg, layer):
    m = d["meta"]
    X = d["layers"][layer]
    if tcfg["level"] == "recording":
        tab = [t for t in recording_table(m, tcfg) if t["status"] in ("positive", "negative")]
        rec = m["recording_id"]
        Xr = np.stack([X[rec == t["recording_id"]].mean(0) for t in tab])
        return B.TaskData(Xr, np.array([t["label"] for t in tab]), np.array([t["group_id"] for t in tab]),
                          np.array([t["split"] for t in tab]), np.array([t["recording_id"] for t in tab]))
    st, lab = window_statuses(m, task, tcfg)
    keep = np.isin(st, ["positive", "negative"]) & (lab != "")
    return B.TaskData(X[keep], lab[keep].astype(str), m["group_id"][keep].astype(str), m["split"][keep].astype(str),
                      m["window_id"][keep].astype(str))


def error_analysis(res, d, level):
    """Where do val errors come from? (window tasks: overlap/coverage bins and recordings)."""
    yv, sv, gv, ids = res["_val_scores"]
    pred = sv >= res["selected"]["threshold"]
    out = {"false_negatives": int(((yv == 1) & ~pred).sum()), "false_positives": int(((yv == 0) & pred).sum())}
    if level == "recording":
        out["errors"] = [str(i) for i, y, p in zip(ids, yv, pred) if y != p]
        return out
    m = d["meta"]
    pos = {w: k for k, w in enumerate(m["window_id"])}
    k = np.array([pos[i] for i in ids])
    ov = m["max_overlap_s"][k].astype(float)
    cov = m["event_coverage"][k].astype(float)
    rec = m["recording_id"][k]
    fn = (yv == 1) & ~pred
    bins = {"overlap<1s": ov < 1, "overlap1-2s": (ov >= 1) & (ov < 2), "overlap>=2s": ov >= 2}
    out["fn_rate_by_overlap"] = {b: {"positives": int(((yv == 1) & s_).sum()),
                                     "missed": int((fn & s_).sum())} for b, s_ in bins.items()}
    out["fn_rate_by_event_coverage"] = {"partial_event(<1)": int((fn & (cov < 1)).sum()),
                                        "full_event": int((fn & (cov >= 1)).sum())}
    errs = {}
    for r in np.unique(rec):
        sel = rec == r
        e = int(((yv[sel] == 1) & ~pred[sel]).sum() + ((yv[sel] == 0) & pred[sel]).sum())
        if e:
            errs[str(r)] = {"errors": e, "windows": int(sel.sum())}
    out["errors_by_recording"] = dict(sorted(errs.items(), key=lambda kv: -kv[1]["errors"])[:10])
    return out


def plot_task(res, title, path, pos_label):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    yv, sv, _, _ = res["_val_scores"]
    yc, sc, _ = res.get("_cv_scores", (yv[:0], sv[:0], None))
    for y, s, lab in ((yc, sc, "train grouped-CV (OOF)"), (yv, sv, "val")):
        if len(np.unique(y)) == 2:
            p, r, _ = precision_recall_curve(y, s)
            ax[0].plot(r, p, label=f"{lab} AP={average_precision_score(y, s):.3f}")
    ax[0].set_xlabel("recall"), ax[0].set_ylabel("precision"), ax[0].legend(fontsize=7), ax[0].set_title("PR curves")
    cm = np.array(res["val"]["confusion"])
    ax[1].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[1].text(j, i, str(cm[i, j]), ha="center", va="center")
    ax[1].set_xticks([0, 1], ["neg/other", pos_label]), ax[1].set_yticks([0, 1], ["neg/other", pos_label])
    ax[1].set_xlabel("predicted"), ax[1].set_ylabel("true"), ax[1].set_title(f"val confusion @thr {res['selected']['threshold']:.2f}")
    if res["selected"]["model"] != "linear_svm":
        bins = np.linspace(0, 1, 11)
        for y, s, lab in ((yc, sc, "CV"), (yv, sv, "val")):
            if not len(y):
                continue
            idx = np.digitize(s, bins[1:-1])
            xs = [s[idx == b].mean() for b in range(10) if (idx == b).any()]
            ys = [y[idx == b].mean() for b in range(10) if (idx == b).any()]
            ax[2].plot(xs, ys, "o-", label=lab)
        ax[2].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[2].set_title("reliability"), ax[2].legend(fontsize=7)
    else:
        ax[2].text(0.1, 0.5, "SVM scores are not probabilities", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    args = base_parser(__doc__).parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase4a")
    T, M, P = cfg.get("training"), cfg.get("models"), cfg.get("preprocess")
    rep = cfg.root / T["reports_dir"]
    figs = rep / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    mdir = cfg.root / T["model_dir"]
    mdir.mkdir(parents=True, exist_ok=True)
    tasks = T["tasks"]
    sup_tasks = {k: v for k, v in tasks.items() if v.get("supported", True)}
    recs = {r["recording_id"]: r for r in csv.DictReader((cfg.root / "data/manifests/recordings.csv").open(encoding="utf-8"))}
    out: dict = {"policy_version": T["policy_version"], "audit": {}, "leakage": {}, "baselines": {}, "comparisons": {}}
    t_all = time.perf_counter()

    # 1. audit + eligibility manifests
    elig_dir = cfg.root / T["output_dir"]
    elig_dir.mkdir(parents=True, exist_ok=True)
    for bb in T["backbones"]:
        emb = cfg.root / M["embeddings_dir"] / bb
        wm = cfg.root / P["output_dir"] / "windows" / f"{M['windows'][bb]}.csv.gz"
        out["audit"][bb] = audit(cfg.root, emb, wm, cfg.root / "data/manifests/recordings.csv", tasks)
    for wcfg in sorted({M["windows"][b] for b in T["backbones"]}):
        with gzip.open(cfg.root / P["output_dir"] / "windows" / f"{wcfg}.csv.gz", "rt", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        meta = {k: np.array([r[k] for r in rows], dtype=object) for k in rows[0]}
        cols = ["window_id", "recording_id", "split", "group_id", "source_dataset", "label_status", "labels", "uncertain"]
        stat = {t: window_statuses(meta, t, c) for t, c in tasks.items() if c["level"] == "window"}
        with gzip.open(elig_dir / f"eligibility_{wcfg}.csv.gz", "wt", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols + [f"{t}_{x}" for t in stat for x in ("status", "class")])
            for i, r in enumerate(rows):
                w.writerow([r[c] for c in cols] + [v for t in stat for v in (stat[t][0][i], stat[t][1][i])])
        if wcfg == M["windows"]["perch"]:
            tab = recording_table(meta, tasks["vessel_recording"])
            with (elig_dir / "eligibility_vessel_recording.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(tab[0]))
                w.writeheader()
                w.writerows(tab)

    # 2. leakage (train + val only)
    data = {bb: load_dev(cfg.root / M["embeddings_dir"] / bb) for bb in T["backbones"]}
    for bb, d in data.items():
        m = d["meta"]
        X = d["layers"][T["backbones"][bb]["layer"]]
        day = np.array([recs[r]["recording_date"] for r in m["recording_id"]], dtype=object)
        st, lab = window_statuses(m, "srkw_detection", tasks["srkw_detection"])
        neg = st == "negative"
        L = {"all_dev_windows": similarity_by_relation(X, m["recording_id"], m["group_id"], day,
                                                       np.ones(len(X), bool)),
             "srkw_negative_windows_only": similarity_by_relation(X, m["recording_id"], m["group_id"], day, neg)}
        tr = m["split"] == "train"
        sup = tr & np.isin(m["source_dataset"], ["orcasound_podcast", "orcasound_humpback", "orcasound_vessels"])
        L["recording_identity_probe_train"] = recording_identity_probe(X[sup], m["recording_id"][sup])
        td = task_data(d, "srkw_detection", tasks["srkw_detection"], T["backbones"][bb]["layer"])
        sel = td.split == "train"
        L["srkw_random_vs_grouped_cv_train"] = random_vs_grouped(td.X[sel], (td.y[sel] == "toothed_whale").astype(int),
                                                                 td.groups[sel], T["cv"]["folds"], T["cv"]["seed"])
        # stricter separation: leave-one-recording-DAY-out on dev (train+val) SRKW data (only 2 days exist)
        wpos = {w: k for k, w in enumerate(m["window_id"])}
        kk = np.array([wpos[w] for w in td.ids])
        tday = day[kk]
        yb = (td.y == "toothed_whale").astype(int)
        cross = {}
        for held in sorted(set(tday)):
            trm, tem = tday != held, tday == held
            mdl = B.LogReg(1.0, "balanced").fit(td.X[trm], yb[trm])
            sc = mdl.predict_proba(td.X[tem])[:, 1]
            cross[f"heldout_day_{held}"] = {"train_windows": int(trm.sum()), "test_windows": int(tem.sum()),
                                            "pr_auc": round(float(average_precision_score(yb[tem], sc)), 4),
                                            "macro_f1_at_0.5": round(float(f1_score(yb[tem], sc >= 0.5, average="macro")), 4)}
        L["srkw_leave_one_day_out_dev"] = cross
        out["leakage"][bb] = L

    # 3. baselines
    which = {"perch": ("logreg", "linear_svm", "mlp"), "ast": ("logreg", "linear_svm", "mlp"),
             "panns_cnn14": ("logreg",)}
    pos = {"srkw_detection": "toothed_whale", "call_species": "baleen_whale", "vessel_recording": "vessel"}
    keep_scores = {}
    for bb, d in data.items():
        layer = T["backbones"][bb]["layer"]
        out["baselines"][bb] = {}
        for task, tcfg in sup_tasks.items():
            td = task_data(d, task, tcfg, layer)
            grid = B.model_grid(T["models"], which[bb])
            note = None
            if task == "call_species":
                hb = td.y == "baleen_whale"
                if len(np.unique(td.groups[(td.split == "train") & hb])) < 2:
                    note = ("only 1 humpback recording group (one day) in train: grouped CV cannot hold out humpback "
                            "groups, so CV folds are SRKW-group folds with the single humpback day always in training "
                            "or in one fold; model selection for humpback is unreliable. Val = 1 humpback day.")
            t0 = time.perf_counter()
            with ExperimentRun(cfg, f"p4a_{bb}_{task}", tags={"phase": "4A", "backbone": bb, "task": task}) as run:
                default = ("logreg", {"C": 0.1, "class_weight": "balanced"}, lambda: B.LogReg(0.1, "balanced"))
                res = B.run_binary_task(td, pos[task], grid, T["cv"], T["bootstrap"], T["threshold"]["grid"], default)
                res["note"] = note
                res["layer"] = layer
                res["elapsed_s"] = round(time.perf_counter() - t0, 1)
                run.log_params({"backbone": bb, "task": task, "layer": layer, "policy": T["policy_version"],
                                "seed": T["cv"]["seed"], "selected": res["selected"],
                                "train_groups": res["train_groups"], "val_groups": res["val_groups"],
                                "class_counts_train": res["class_counts_train"]})
                sel_cv = next((c["cv"] for c in res["candidates"] if c.get("cv") and c["model"] == res["selected"]["model"]
                               and c["params"] == res["selected"]["params"]), None) or {}
                run.log_metrics({"cv_pr_auc": sel_cv.get("pr_auc", float("nan")),
                                 "val_macro_f1": res.get("val", {}).get("macro_f1", float("nan")),
                                 "val_pr_auc": res.get("val", {}).get("pr_auc", float("nan"))}, split="val")
                mp = mdir / f"{bb}_{task}.joblib"
                if "_final_model" in res and res["selected"]["model"] != "mlp":
                    joblib.dump(res["_final_model"], mp)
                    run.log_artifact(mp, "model")
                res["run_id"] = run.run_id
            plot_task(res, f"{bb}/{layer} - {task} ({res['selected']['model']})", figs / f"{bb}_{task}.png",
                      pos[task])
            res["error_analysis"] = error_analysis(res, d, tcfg["level"])
            keep_scores[(bb, task)] = res
            out["baselines"][bb][task] = strip(res)
            print(bb, task, res["selected"]["model"], res["selected"]["params"],
                  "val F1 %.3f" % res["val"]["macro_f1"], "val AP %.3f" % res["val"].get("pr_auc", float("nan")),
                  res["val_ci"]["macro_f1"].get("ci95"))

    # 4. paired comparisons on identical evaluation units (val), group bootstrap of the difference
    for task in sup_tasks:
        for a, b in (("perch", "panns_cnn14"), ("perch", "ast")):
            ra, rb = keep_scores[(a, task)], keep_scores[(b, task)]
            ya, sa, ga, ia = ra["_val_scores"]
            yb, sb, gb, ib = rb["_val_scores"]
            common = sorted(set(ia) & set(ib))
            if len(common) < 10:
                out["comparisons"][f"{task}:{a}-{b}"] = {"paired": False, "reason": "different evaluation units "
                                                        "(AST uses 10.24 s windows)" if task != "vessel_recording" else "too few"}
                continue
            pa = {k: v for k, v in zip(ia, sa)}
            pb = {k: v for k, v in zip(ib, sb)}
            yy = {k: v for k, v in zip(ia, ya)}
            gg = {k: v for k, v in zip(ia, ga)}
            ids = np.array(common)
            y = np.array([yy[k] for k in ids])
            s1, s2 = np.array([pa[k] for k in ids]), np.array([pb[k] for k in ids])
            g = np.array([gg[k] for k in ids])
            fn = lambda i: B.safe_ap(y[i], s1[i]) - B.safe_ap(y[i], s2[i])  # noqa: E731
            ci = B.group_bootstrap(fn, g, T["bootstrap"]["n"], T["bootstrap"]["seed"])
            out["comparisons"][f"{task}:{a}-{b}"] = {"paired": True, "units": int(len(ids)), "groups": int(len(np.unique(g))),
                                                    "delta_val_pr_auc": round(float(fn(np.arange(len(ids)))), 4),
                                                    "delta_ci95": ci.get("ci95")}
    out["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    (rep / "phase4a_results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out["comparisons"], indent=1))
    print("audit aligned:", {bb: a["checks"]["all_aligned"] for bb, a in out["audit"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
