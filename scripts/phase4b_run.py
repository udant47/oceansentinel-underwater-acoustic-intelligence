"""Phase 4B: pre-registered SRKW optimisation, robustness and confound experiments (dev data only).

Stages (all by default): ablations, optuna, select, threshold_calibration, confound, crossday, matched,
vessel, humpback, final_val. Results accumulate in outputs/reports/phase4b/phase4b_results.json.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from _common import base_parser, init  # noqa: E402

from oceansentinel.train import baselines as B  # noqa: E402
from oceansentinel.train import confound as CF  # noqa: E402
from oceansentinel.train import optimize as O  # noqa: E402
from oceansentinel.train.data import load_dev  # noqa: E402
from oceansentinel.train.eligibility import recording_table, window_statuses  # noqa: E402
from oceansentinel.train.leakage import random_vs_grouped  # noqa: E402
from oceansentinel.utils.tracking import ExperimentRun  # noqa: E402

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml", "configs/training.yaml",
           "configs/phase4b.yaml"]
FAMILIES = {"linear_svm_platt": {"family": "linear_svm_platt", "C": 0.01},
            "ridge": {"family": "ridge", "alpha": 10.0},
            "lda_shrinkage": {"family": "lda_shrinkage"},
            "mlp64x1": {"family": "mlp", "hidden": 64, "layers": 1, "dropout": 0.3, "weight_decay": 1e-3},
            "mlp128x1": {"family": "mlp", "hidden": 128, "layers": 1, "dropout": 0.3, "weight_decay": 1e-3},
            "mlp256x1": {"family": "mlp", "hidden": 256, "layers": 1, "dropout": 0.3, "weight_decay": 1e-3},
            "mlp128x2": {"family": "mlp", "hidden": 128, "layers": 2, "dropout": 0.3, "weight_decay": 1e-3}}
ORDER = {"logreg": 0, "linear_svm_platt": 1, "ridge": 2, "lda_shrinkage": 2, "mlp": 3}


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not str(k).startswith("_")}
    if isinstance(d, list):
        return [strip(x) for x in d]
    return d


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.T, self.M, self.P, self.Q = (cfg.get("training"), cfg.get("models"), cfg.get("preprocess"),
                                          cfg.get("phase4b"))
        self.rep = cfg.root / self.Q["reports_dir"]
        self.figs = self.rep / "figures"
        self.figs.mkdir(parents=True, exist_ok=True)
        (cfg.root / self.Q["model_dir"]).mkdir(parents=True, exist_ok=True)
        self.recs = {r["recording_id"]: r for r in csv.DictReader((cfg.root / "data/manifests/recordings.csv")
                                                                  .open(encoding="utf-8"))}
        self.days = {k: v["recording_date"] for k, v in self.recs.items()}
        self.data = {bb: load_dev(cfg.root / self.M["embeddings_dir"] / bb) for bb in ("perch", "ast")}
        self.layer = {bb: self.T["backbones"][bb]["layer"] for bb in ("perch", "ast")}
        self.tcfg = self.T["tasks"]["srkw_detection"]
        self.D = {bb: O.srkw_data(self.data[bb], self.layer[bb], self.tcfg, self.days) for bb in self.data}
        self.TR = {bb: self.D[bb].subset(self.D[bb].split == "train") for bb in self.D}
        self.seeds = self.Q["fold_seeds"]
        self.path = self.rep / "phase4b_results.json"
        self.res = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self):
        self.path.write_text(json.dumps(strip(self.res), indent=1, default=str), encoding="utf-8")


def ref_spec(Q):
    return {"family": "logreg", **Q["reference"]}


# ----------------------------------------------------------------------------- stages

def stage_ablations(c: Ctx):
    out = {}
    for bb, tr in c.TR.items():
        R = {}
        ref = O.cv_eval(tr, ref_spec(c.Q), c.seeds)
        R["reference"] = ref
        abl = c.Q["ablations"]
        R["scaling"] = {s: O.cv_eval(tr, {**ref_spec(c.Q), "scaler": s}, c.seeds) for s in abl["scaling"]}
        R["class_weight"] = {w: O.cv_eval(tr, {**ref_spec(c.Q), "class_weight": w}, c.seeds) for w in abl["class_weight"]}
        R["penalty"] = {f"{p['penalty']}_C{p['C']}" + (f"_l1r{p['l1_ratio']}" if "l1_ratio" in p else ""):
                        O.cv_eval(tr, {**ref_spec(c.Q), **p}, c.seeds) for p in abl["penalty"]}
        R["family"] = {f: O.cv_eval(tr, {"scaler": "standard", "class_weight": "balanced", **FAMILIES[f]}, c.seeds)
                       for f in abl["family"]}
        R["partial"] = {p: O.cv_eval(tr, ref_spec(c.Q), c.seeds, partial=p) for p in abl["partial"]}
        for grp in ("scaling", "class_weight", "penalty", "family", "partial"):
            for k, v in R[grp].items():
                v["vs_reference"] = O.adopt(v, ref, c.Q["adoption_margin"])
        R["train_groups"] = {"pos": int(len(np.unique(tr.groups[(tr.y == 1) & ~tr.partial]))),
                             "neg": int(len(np.unique(tr.groups[tr.y == 0]))),
                             "partial_windows": int(tr.partial.sum())}
        out[bb] = R
        print(bb, "ablations done", {g: {k: round(v["pr_auc_mean"], 4) for k, v in R[g].items()}
                                     for g in ("scaling", "class_weight", "penalty", "family", "partial")})
    c.res["ablations"] = out


def stage_optuna(c: Ctx):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = {}
    for bb, tr in c.TR.items():
        trials = []

        def objective(trial):
            fam = trial.suggest_categorical("family", ["logreg", "mlp"])
            if fam == "logreg":
                pen = trial.suggest_categorical("penalty", ["l2", "elasticnet"])
                spec = {"family": "logreg", "penalty": pen, "C": trial.suggest_float("C", 1e-3, 10, log=True),
                        "scaler": trial.suggest_categorical("scaler", ["none", "standard"]), "class_weight": "balanced"}
                if pen == "elasticnet":
                    spec["l1_ratio"] = trial.suggest_float("l1_ratio", 0.1, 0.9)
            else:
                spec = {"family": "mlp", "hidden": trial.suggest_categorical("hidden", [64, 128, 256]),
                        "layers": trial.suggest_int("layers", 1, 2),
                        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
                        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-2, log=True),
                        "scaler": "standard", "class_weight": "balanced"}
            r = O.cv_eval(tr, spec, [c.Q["optuna"]["objective_fold_seed"]])
            trials.append({"number": trial.number, "spec": spec, "pr_auc": r["pr_auc_mean"], "seconds": r["seconds"]})
            return r["pr_auc_mean"]

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=c.Q["optuna"]["seed"]))
        t0 = time.perf_counter()
        study.optimize(objective, n_trials=c.Q["optuna"]["trials"])
        top = sorted(trials, key=lambda t: -t["pr_auc"])[: c.Q["optuna"]["recheck_top"]]
        recheck = []
        for t in top:
            r = O.cv_eval(tr, t["spec"], c.seeds)
            recheck.append({"number": t["number"], "spec": t["spec"], "objective": round(t["pr_auc"], 4),
                            "pr_auc_mean_3seeds": round(r["pr_auc_mean"], 4), "per_seed": r["pr_auc_per_seed"],
                            "_full": r})
        ranks_obj = [t["number"] for t in top]
        ranks_all = [t["number"] for t in sorted(recheck, key=lambda x: -x["pr_auc_mean_3seeds"])]
        out[bb] = {"trials": trials, "elapsed_s": round(time.perf_counter() - t0, 1), "top_recheck": recheck,
                   "rank_by_objective": ranks_obj, "rank_by_3_seeds": ranks_all,
                   "best_value_spread_top5": round(max(t["pr_auc"] for t in top) - min(t["pr_auc"] for t in top), 4)}
        print(bb, "optuna best", round(study.best_value, 4), study.best_params)
    c.res["optuna"] = out


def stage_select(c: Ctx):
    """Apply the adoption rule: reference + adopted single-factor changes, then Optuna best vs current."""
    sel = {}
    for bb, tr in c.TR.items():
        A = c.res["ablations"][bb]
        spec = ref_spec(c.Q)
        partial = "exclude"
        log = []
        for grp in ("scaling", "class_weight", "penalty"):
            best = max(A[grp].items(), key=lambda kv: kv[1]["pr_auc_mean"])
            if best[1]["vs_reference"]["adopt"]:
                spec.update({k: v for k, v in best[1]["spec"].items() if k != "family"} if grp != "penalty"
                            else {k: v for k, v in best[1]["spec"].items() if k in ("penalty", "C", "l1_ratio")})
                log.append(f"adopted {grp}={best[0]}")
            else:
                log.append(f"kept reference for {grp} (best {best[0]} delta {best[1]['vs_reference']['delta_mean']})")
        fam = max(A["family"].items(), key=lambda kv: kv[1]["pr_auc_mean"])
        if fam[1]["vs_reference"]["adopt"]:
            spec = dict(fam[1]["spec"])
            log.append(f"adopted family {fam[0]}")
        else:
            log.append(f"kept logistic regression (best family {fam[0]} delta {fam[1]['vs_reference']['delta_mean']})")
        part = max(A["partial"].items(), key=lambda kv: kv[1]["pr_auc_mean"])
        if part[0] != "exclude" and part[1]["vs_reference"]["adopt"]:
            partial = part[0]
            log.append(f"adopted partial={part[0]}")
        else:
            log.append(f"kept partial=exclude (best {part[0]} delta {part[1]['vs_reference']['delta_mean']})")
        current = O.cv_eval(tr, spec, c.seeds, partial=partial)
        if spec != ref_spec(c.Q) or partial != "exclude":
            comb = O.adopt(current, A["reference"], c.Q["adoption_margin"])
            log.append(f"combined change vs reference: {comb}")
            if not comb["adopt"]:
                spec, partial, current = ref_spec(c.Q), "exclude", A["reference"]
                log.append("combination not adopted -> reference")
        ob = max(c.res["optuna"][bb]["top_recheck"], key=lambda t: t["pr_auc_mean_3seeds"])
        oa = O.adopt(ob["_full"] if "_full" in ob else O.cv_eval(tr, ob["spec"], c.seeds), current,
                     c.Q["adoption_margin"])
        log.append(f"optuna best #{ob['number']} {ob['spec']} vs current: {oa}")
        if oa["adopt"]:
            spec, partial = dict(ob["spec"]), "exclude"
            current = O.cv_eval(tr, spec, c.seeds)
        sel[bb] = {"spec": spec, "partial": partial, "cv": current, "decision_log": log}
        print(bb, "selected", spec, partial, round(current["pr_auc_mean"], 4))
    c.res["selected"] = sel


def stage_threshold_calibration(c: Ctx):
    out = {}
    th = c.Q["threshold"]
    for bb, tr in c.TR.items():
        s = c.res["selected"][bb]
        r = O.cv_eval(tr, s["spec"], c.seeds[:1], partial=s["partial"], keep_oof=True)
        oof = r["_oof"]
        ok = ~tr.partial & np.isfinite(oof)
        y, p, g = tr.y[ok], oof[ok], tr.groups[ok]
        pol = O.threshold_policies(y, p, th["target_recall"], th["target_precision"])
        fold_opt = O.cv_eval(tr, s["spec"], c.seeds, partial=s["partial"])["fold_opt_thresholds"]
        rng = (max(fold_opt) - min(fold_opt)) if fold_opt else None
        chosen = pol["oof_max_f1"] if rng is not None and rng <= th["stable_range"] else 0.5
        cal = {}
        for meth in ("none", "temperature", "platt", "isotonic"):
            q = O.cross_fit_calibration(p, y, g, meth) if meth != "none" else p
            okc = np.isfinite(q)
            cal[meth] = {"brier": round(float(np.mean((q[okc] - y[okc]) ** 2)), 4),
                         "ece": round(B.ece(q[okc], y[okc]), 4),
                         "ece_per_group_sd": round(float(np.std([B.ece(q[okc][g[okc] == k], y[okc][g[okc] == k])
                                                                  for k in np.unique(g[okc])])), 4)}
        best_cal = min(("temperature", "platt"), key=lambda m: cal[m]["brier"])
        if cal["isotonic"]["brier"] < cal[best_cal]["brier"]:
            best_cal = "isotonic"
        if cal["none"]["brier"] <= cal[best_cal]["brier"]:
            best_cal = "none"
        sens = []
        for t in np.linspace(0.05, 0.95, 19):
            sens.append(O.point_metrics(y, p, t))
        out[bb] = {"policies_on_train_oof": pol, "per_policy_train_oof": {k: O.point_metrics(y, p, v) for k, v in pol.items()},
                   "fold_opt_thresholds": fold_opt, "fold_opt_range": rng, "chosen_threshold": chosen,
                   "threshold_rule": "OOF-max-F1 if per-fold optima range <= %.2f else 0.5" % th["stable_range"],
                   "calibration_cross_fitted_train": cal, "chosen_calibration": best_cal, "sensitivity": sens}
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ts = [x["threshold"] for x in sens]
        for k in ("precision", "recall", "macro_f1", "fpr"):
            ax[0].plot(ts, [x[k] for x in sens], label=k)
        ax[0].axvline(chosen, color="k", ls="--", lw=0.8)
        ax[0].set_xlabel("threshold"), ax[0].legend(fontsize=7), ax[0].set_title(f"{bb}: threshold sensitivity (train OOF)")
        for meth in ("none", "platt", "isotonic"):
            q = O.cross_fit_calibration(p, y, g, meth) if meth != "none" else p
            okc = np.isfinite(q)
            bins = np.linspace(0, 1, 11)
            idx = np.digitize(q[okc], bins[1:-1])
            ax[1].plot([q[okc][idx == b].mean() for b in range(10) if (idx == b).any()],
                       [y[okc][idx == b].mean() for b in range(10) if (idx == b).any()], "o-", label=meth)
        ax[1].plot([0, 1], [0, 1], "k--", lw=0.8), ax[1].legend(fontsize=7), ax[1].set_title("reliability (cross-fitted)")
        fig.tight_layout()
        fig.savefig(c.figs / f"{bb}_threshold_calibration.png", dpi=120)
        plt.close(fig)
    c.res["threshold_calibration"] = out


def stage_confound(c: Ctx):
    out = {}
    with gzip.open(c.cfg.root / c.P["output_dir"] / "windows" / "train_5s.csv.gz", "rt", encoding="utf-8") as fh:
        man5 = {r["window_id"]: r for r in csv.DictReader(fh)}
    with gzip.open(c.cfg.root / c.P["output_dir"] / "windows" / "train_ast.csv.gz", "rt", encoding="utf-8") as fh:
        manA = {r["window_id"]: r for r in csv.DictReader(fh)}
    for bb, tr in c.TR.items():
        man = man5 if bb == "perch" else manA
        conf = ~tr.partial
        t = tr.subset(conf)
        rows = [{"day": t.day[i], "archive": t.recording[i].split(":")[1].split("/")[0],
                 "channel_method": man[t.ids[i]]["channel_method"], "source_sample_rate": man[t.ids[i]]["source_sample_rate"]}
                for i in range(len(t.y))]
        Xm, names = CF.metadata_features(rows)
        loud = np.array([[float(man[w]["rms_dbfs"]), float(man[w]["peak_dbfs"])] for w in t.ids], np.float32)
        spec = ref_spec(c.Q)
        meta_r = O.cv_eval(O.SrkwData(Xm, t.y, t.groups, t.split, t.ids, t.recording, t.day, t.partial, t.coverage,
                                      t.overlap), spec, c.seeds)
        loud_r = O.cv_eval(O.SrkwData(loud, t.y, t.groups, t.split, t.ids, t.recording, t.day, t.partial, t.coverage,
                                      t.overlap), spec, c.seeds)
        emb_r = O.cv_eval(t, spec, c.seeds, keep_oof=True)
        # recording-centred embeddings (all windows of each dev recording are used for the mean)
        d = c.data[bb]
        Xc_all = CF.recording_centered(d["layers"][c.layer[bb]], d["meta"]["recording_id"])
        Dc = O.srkw_data(d, c.layer[bb], c.tcfg, c.days, X=Xc_all)
        tc = Dc.subset((Dc.split == "train") & ~Dc.partial)
        cen_r = O.cv_eval(tc, spec, c.seeds, keep_oof=True)
        out[bb] = {
            "label_prevalence_by_day": CF.label_prevalence_by(t.y, t.day),
            "label_prevalence_by_archive": CF.label_prevalence_by(t.y, np.array([r["archive"] for r in rows])),
            "metadata_only": {"features": names, "pr_auc_mean": round(meta_r["pr_auc_mean"], 4),
                              "per_seed": meta_r["pr_auc_per_seed"]},
            "loudness_only_rms_peak": {"pr_auc_mean": round(loud_r["pr_auc_mean"], 4), "per_seed": loud_r["pr_auc_per_seed"]},
            "embedding_reference": {"pr_auc_mean": round(emb_r["pr_auc_mean"], 4), "per_seed": emb_r["pr_auc_per_seed"]},
            "recording_centred_embedding": {"pr_auc_mean": round(cen_r["pr_auc_mean"], 4), "per_seed": cen_r["pr_auc_per_seed"]},
            "chance_pr_auc": round(float(t.y.mean()), 4),
            "oof_score_variance_explained_by_recording": CF.score_variance_by_recording(emb_r["_oof"], t.y, t.recording),
            "oof_score_variance_explained_by_recording_centred": CF.score_variance_by_recording(cen_r["_oof"], tc.y, tc.recording),
            "random_vs_grouped": random_vs_grouped(t.X, t.y, t.groups, 5, c.seeds[0], C=1.0),
        }
        print(bb, "confound", {k: v.get("pr_auc_mean") for k, v in out[bb].items() if isinstance(v, dict) and "pr_auc_mean" in v})
    c.res["confound"] = out


def stage_crossday(c: Ctx):
    out = {}
    for bb in ("perch", "ast"):
        dv = c.D[bb]
        dv = dv.subset(~dv.partial)
        R = {}
        for name, spec, partial in (("reference", ref_spec(c.Q), "exclude"),
                                    ("selected", c.res["selected"][bb]["spec"], c.res["selected"][bb]["partial"])):
            R[name] = {}
            for held in sorted(set(dv.day)):
                trm, tem = dv.day != held, dv.day == held
                full = c.D[bb]
                trrows = (full.day != held) & (full.partial == False) if partial == "exclude" else (full.day != held)  # noqa: E712
                w = O.partial_weights(full, partial)[trrows]
                m = O.Model(spec).fit(full.X[trrows], full.y[trrows], full.groups[trrows], w)
                s = m.predict_proba(dv.X[tem])
                R[name][f"heldout_{held}"] = {**{k: round(v, 4) for k, v in O.point_metrics(dv.y[tem], s, 0.5, m.probabilistic).items()},
                                               "train_windows": int(trm.sum()), "test_windows": int(tem.sum()),
                                               "test_groups": int(len(np.unique(dv.groups[tem])))}
        out[bb] = R
    c.res["crossday"] = out


def stage_matched(c: Ctx):
    """Perch embeddings mean-pooled over each AST 10.24 s window vs AST, identical windows and groups."""
    dp, da = c.data["perch"], c.data["ast"]
    mp, ma = dp["meta"], da["meta"]
    by_rec = defaultdict(list)
    for i, r in enumerate(mp["recording_id"]):
        by_rec[r].append(i)
    starts = {}
    with gzip.open(c.cfg.root / c.P["output_dir"] / "windows" / "train_5s.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            starts[r["window_id"]] = (float(r["start_s"]), float(r["end_s"]))
    with gzip.open(c.cfg.root / c.P["output_dir"] / "windows" / "train_ast.csv.gz", "rt", encoding="utf-8") as fh:
        astw = {r["window_id"]: (float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(fh)}
    Xp = dp["layers"][c.layer["perch"]]
    pooled = np.zeros((len(ma["window_id"]), Xp.shape[1]), np.float32)
    n_in = np.zeros(len(ma["window_id"]), int)
    for j, (w, r) in enumerate(zip(ma["window_id"], ma["recording_id"])):
        a, b = astw[w]
        idx = [i for i in by_rec[r] if starts[mp["window_id"][i]][0] >= a - 1e-6 and starts[mp["window_id"][i]][1] <= b + 1e-6]
        if not idx:   # very short recordings: use any overlapping Perch window
            idx = [i for i in by_rec[r] if starts[mp["window_id"][i]][0] < b and starts[mp["window_id"][i]][1] > a]
        pooled[j] = Xp[idx].mean(0)
        n_in[j] = len(idx)
    Dp = O.srkw_data(da, c.layer["ast"], c.tcfg, c.days, X=pooled)   # AST windows, AST eligibility, Perch features
    Da = c.D["ast"]
    assert np.array_equal(Dp.ids, Da.ids)
    out = {"perch_windows_per_ast_window": {str(k): int(v) for k, v in zip(*np.unique(n_in, return_counts=True))}}
    val_scores = {}
    for name, dd in (("perch_pooled", Dp), ("ast", Da)):
        tr = dd.subset((dd.split == "train") & ~dd.partial)
        cv = O.cv_eval(tr, ref_spec(c.Q), c.seeds)
        m = O.Model(ref_spec(c.Q)).fit(tr.X, tr.y, tr.groups)
        va = dd.subset((dd.split == "val") & ~dd.partial)
        s = m.predict_proba(va.X)
        val_scores[name] = (va.y, s, va.groups)
        out[name] = {"cv_pr_auc_mean": round(cv["pr_auc_mean"], 4), "cv_per_seed": cv["pr_auc_per_seed"],
                     "val": {k: round(v, 4) for k, v in O.point_metrics(va.y, s, 0.5).items()},
                     "val_pr_auc_ci": B.group_bootstrap(lambda i, y=va.y, s=s: B.safe_ap(y[i], s[i]), va.groups,
                                                        c.Q["bootstrap"]["n"], c.Q["bootstrap"]["seed"])}
    y, s1, g = val_scores["perch_pooled"]
    _, s2, _ = val_scores["ast"]
    out["paired_val_pr_auc_delta_perch_minus_ast"] = {
        "delta": round(B.safe_ap(y, s1) - B.safe_ap(y, s2), 4),
        "ci95": B.group_bootstrap(lambda i: B.safe_ap(y[i], s1[i]) - B.safe_ap(y[i], s2[i]), g,
                                  c.Q["bootstrap"]["n"], c.Q["bootstrap"]["seed"]).get("ci95"),
        "val_groups": int(len(np.unique(g)))}
    out["method"] = ("evaluation unit = AST 10.24 s window with AST label status; Perch = mean of the Perch 5 s "
                     "embeddings lying inside it; same reference classifier (standardised balanced L2 logistic "
                     "regression C=1) for both")
    c.res["matched"] = out
    print("matched", {k: out[k]["cv_pr_auc_mean"] for k in ("perch_pooled", "ast")}, out["paired_val_pr_auc_delta_perch_minus_ast"])


def stage_vessel(c: Ctx):
    out = {}
    tcfg = c.T["tasks"]["vessel_recording"]
    for bb in ("perch", "ast"):
        d = c.data[bb]
        m = d["meta"]
        X = d["layers"][c.layer[bb]]
        tab = [t for t in recording_table(m, tcfg) if t["status"] in ("positive", "negative")]
        rid = np.array([t["recording_id"] for t in tab])
        y = np.array([1 if t["label"] == "vessel" else 0 for t in tab])
        g = np.array([t["group_id"] for t in tab])
        sp = np.array([t["split"] for t in tab])
        R = {}
        for agg in ("mean", "median"):
            F = np.stack([(np.mean if agg == "mean" else np.median)(X[m["recording_id"] == r], 0) for r in rid])
            R[f"embedding_{agg}"] = _rec_eval(F, y, g, sp, c)
        # naive MIL: every window inherits its bag label for training; recording score = aggregate of window scores
        rec_of = m["recording_id"]
        widx = np.isin(rec_of, rid)
        wy = np.array([y[list(rid).index(r)] for r in rec_of[widx]])
        wg = m["group_id"][widx].astype(str)
        wsp = m["split"][widx].astype(str)
        WX = X[widx]
        wr = rec_of[widx]
        for agg in ("mean", "max", "top10"):
            R[f"naive_mil_{agg}"] = _mil_eval(WX, wy, wg, wsp, wr, rid, y, g, sp, agg, c)
        # recording-chain-only baseline
        chain = []
        for r in rid:
            rr = c.recs[r]
            chain.append([float(rr["sample_rate"]), float(rr["channels"]), float(rr["recording_date"][:4]),
                          float(np.mean(m["max_overlap_s"][m["recording_id"] == r] * 0))])
        R["recording_chain_only(sample_rate,channels,year)"] = _rec_eval(np.array(chain, np.float32)[:, :3], y, g, sp, c)
        R["counts"] = {"train_pos": int(((sp == "train") & (y == 1)).sum()), "train_neg": int(((sp == "train") & (y == 0)).sum()),
                       "val_pos": int(((sp == "val") & (y == 1)).sum()), "val_neg": int(((sp == "val") & (y == 0)).sum())}
        out[bb] = R
        print(bb, "vessel", {k: (v.get("cv_pr_auc_mean"), v.get("val", {}).get("pr_auc")) for k, v in R.items() if k != "counts"})
    c.res["vessel"] = out


def _rec_eval(F, y, g, sp, c):
    tr = sp == "train"
    dd = O.SrkwData(F[tr], y[tr], g[tr], sp[tr], np.arange(tr.sum()).astype(str), g[tr], g[tr], np.zeros(tr.sum(), bool),
                    np.ones(tr.sum()), np.ones(tr.sum()))
    spec = {"family": "logreg", "scaler": "standard", "penalty": "l2", "C": 0.1, "class_weight": "balanced"}
    cv = O.cv_eval(dd, spec, c.seeds)
    m = O.Model(spec).fit(F[tr], y[tr], g[tr])
    va = sp == "val"
    s = m.predict_proba(F[va])
    return {"cv_pr_auc_mean": round(cv["pr_auc_mean"], 4), "cv_per_seed": cv["pr_auc_per_seed"],
            "val": {k: round(v, 4) for k, v in O.point_metrics(y[va], s, 0.5).items()},
            "val_scores": {"vessel": [round(float(x), 3) for x in s[y[va] == 1]],
                           "max_other": round(float(s[y[va] == 0].max()), 3)}}


def _mil_eval(WX, wy, wg, wsp, wr, rid, y, g, sp, agg, c):
    def agg_fn(v):
        if agg == "mean":
            return float(v.mean())
        if agg == "max":
            return float(v.max())
        k = max(1, int(np.ceil(0.1 * len(v))))
        return float(np.sort(v)[-k:].mean())

    spec = {"family": "logreg", "scaler": "standard", "penalty": "l2", "C": 0.1, "class_weight": "balanced"}
    trw = wsp == "train"
    # grouped CV at recording level, windows follow their recording
    rtr = sp == "train"
    aps = []
    for seed in c.seeds:
        oof = np.full(len(rid), np.nan)
        for a, b in B.grouped_folds(y[rtr], g[rtr], 5, seed):
            held = set(rid[rtr][b])
            fit = trw & ~np.isin(wr, list(held))
            if len(np.unique(wy[fit])) < 2:
                continue
            m = O.Model(spec).fit(WX[fit], wy[fit], wg[fit])
            for r in held:
                oof[list(rid).index(r)] = agg_fn(m.predict_proba(WX[wr == r]))
        ok = rtr & np.isfinite(oof)
        aps.append(float(average_precision_score(y[ok], oof[ok])))
    m = O.Model(spec).fit(WX[trw], wy[trw], wg[trw])
    va = sp == "val"
    s = np.array([agg_fn(m.predict_proba(WX[wr == r])) for r in rid[va]])
    return {"cv_pr_auc_mean": round(float(np.mean(aps)), 4), "cv_per_seed": [round(a, 4) for a in aps],
            "val": {k: round(v, 4) for k, v in O.point_metrics(y[va], s, 0.5).items()}}


def stage_humpback(c: Ctx):
    out = {}
    tcfg = c.T["tasks"]["call_species"]
    for bb in ("perch", "ast"):
        d = c.data[bb]
        m = d["meta"]
        st, lab = window_statuses(m, "call_species", tcfg)
        keep = st == "positive"
        y = (lab[keep] == "baleen_whale").astype(int)
        sp = m["split"][keep]
        g = m["group_id"][keep]
        sr = np.array([float(c.recs[r]["sample_rate"]) for r in m["recording_id"][keep]])[:, None]
        X = d["layers"][c.layer[bb]][keep]
        res = {}
        for name, F in (("embedding", X), ("sample_rate_only", sr)):
            mdl = O.Model({"family": "logreg", "scaler": "standard", "penalty": "l2", "C": 0.1,
                           "class_weight": "balanced"}).fit(F[sp == "train"], y[sp == "train"])
            s = mdl.predict_proba(F[sp == "val"])
            res[name] = {k: round(v, 4) for k, v in O.point_metrics(y[sp == "val"], s, 0.5).items()}
        res["groups"] = {"train_humpback": int(len(np.unique(g[(sp == "train") & (y == 1)]))),
                         "val_humpback": int(len(np.unique(g[(sp == "val") & (y == 1)])))}
        out[bb] = res
    out["note"] = ("No search was run (one humpback group per split). A classifier using only the source sample rate "
                   "separates humpback (44.1 kHz) from SRKW (20 kHz) calls as well as the embeddings do, so these "
                   "numbers cannot be read as humpback-call recognition.")
    c.res["humpback"] = out


def stage_final_val(c: Ctx):
    """Single validation evaluation: Phase 4A baseline vs selected configuration, per backbone."""
    out = {}
    bn = c.Q["bootstrap"]
    for bb in ("perch", "ast"):
        D = c.D[bb]
        tr = D.subset(D.split == "train")
        va = D.subset((D.split == "val") & ~D.partial)
        s4a_thr = 0.37 if bb == "perch" else 0.18
        sel = c.res["selected"][bb]
        tc = c.res["threshold_calibration"][bb]
        R = {}
        scores = {}
        for name, spec, partial, thr, calm in (
                ("phase4a_baseline", ref_spec(c.Q), "exclude", s4a_thr, "none"),
                ("phase4b_selected", sel["spec"], sel["partial"], tc["chosen_threshold"], tc["chosen_calibration"])):
            w = O.partial_weights(tr, partial)
            m = O.Model(spec).fit(tr.X, tr.y, tr.groups, w)
            p = m.predict_proba(va.X)
            if calm != "none":
                r = O.cv_eval(tr, spec, c.seeds[:1], partial=partial, keep_oof=True)
                ok = ~tr.partial & np.isfinite(r["_oof"])
                p = O.Calibrator(calm).fit(r["_oof"][ok], tr.y[ok]).transform(p)
            scores[name] = p
            met = O.point_metrics(va.y, p, thr, m.probabilistic)
            R[name] = {"spec": spec, "partial": partial, "threshold": thr, "calibration": calm,
                       "val": {k: round(v, 4) for k, v in met.items()},
                       "val_at_0.5": round(O.point_metrics(va.y, p, 0.5)["macro_f1"], 4),
                       "confusion": [[int(((va.y == 0) & (p < thr)).sum()), int(((va.y == 0) & (p >= thr)).sum())],
                                     [int(((va.y == 1) & (p < thr)).sum()), int(((va.y == 1) & (p >= thr)).sum())]],
                       "ci95": {"pr_auc": B.group_bootstrap(lambda i, p=p: B.safe_ap(va.y[i], p[i]), va.groups, bn["n"], bn["seed"]).get("ci95"),
                                "macro_f1": B.group_bootstrap(lambda i, p=p, t=thr: B.safe_f1(va.y[i], p[i] >= t), va.groups, bn["n"], bn["seed"]).get("ci95")}}
            if name == "phase4b_selected":
                joblib.dump({"model": m, "threshold": thr, "calibration": calm, "spec": spec, "partial": partial},
                            c.cfg.root / c.Q["model_dir"] / f"{bb}_srkw_selected.joblib")
        a, b = scores["phase4b_selected"], scores["phase4a_baseline"]
        R["paired_delta_pr_auc_selected_minus_baseline"] = {
            "delta": round(B.safe_ap(va.y, a) - B.safe_ap(va.y, b), 4),
            "ci95": B.group_bootstrap(lambda i: B.safe_ap(va.y[i], a[i]) - B.safe_ap(va.y[i], b[i]), va.groups,
                                      bn["n"], bn["seed"]).get("ci95")}
        R["val_groups"] = {"pos": int(len(np.unique(va.groups[va.y == 1]))), "neg": int(len(np.unique(va.groups[va.y == 0])))}
        # plots
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for name, p in scores.items():
            pr, rc, _ = precision_recall_curve(va.y, p)
            ax[0].plot(rc, pr, label=f"{name} AP={average_precision_score(va.y, p):.3f}")
        ax[0].legend(fontsize=7), ax[0].set_xlabel("recall"), ax[0].set_ylabel("precision"), ax[0].set_title(f"{bb} val PR")
        cm = np.array(R["phase4b_selected"]["confusion"])
        ax[1].imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax[1].text(j, i, str(cm[i, j]), ha="center", va="center")
        ax[1].set_xticks([0, 1], ["no call", "SRKW"]), ax[1].set_yticks([0, 1], ["no call", "SRKW"])
        ax[1].set_title(f"selected @ {R['phase4b_selected']['threshold']:.2f}")
        fig.tight_layout()
        fig.savefig(c.figs / f"{bb}_val_final.png", dpi=120)
        plt.close(fig)
        out[bb] = R
        print(bb, "VAL", {k: (R[k]["val"]["pr_auc"], R[k]["val"]["macro_f1"]) for k in ("phase4a_baseline", "phase4b_selected")},
              R["paired_delta_pr_auc_selected_minus_baseline"])
    c.res["final_val"] = out


STAGES = ["ablations", "optuna", "select", "threshold_calibration", "confound", "crossday", "matched", "vessel",
          "humpback", "final_val"]


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--stage", action="append", default=[])
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase4b")
    c = Ctx(cfg)
    for st in args.stage or STAGES:
        t0 = time.perf_counter()
        with ExperimentRun(cfg, f"p4b_{st}", tags={"phase": "4B", "stage": st}) as run:
            globals()[f"stage_{st}"](c)
            c.res.setdefault("timings_s", {})[st] = round(time.perf_counter() - t0, 1)
            c.save()
            run.log_params({"stage": st, "protocol": "configs/phase4b.yaml", "fold_seeds": c.seeds})
            run.log_artifact(c.path, "results")
        print(f"stage {st} done in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
