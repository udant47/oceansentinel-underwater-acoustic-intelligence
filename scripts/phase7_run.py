"""Phase 7: anomaly detection, acoustic novelty analysis and robustness (protocol: docs/anomaly/PROTOCOL.md).

Stages (default order = everything except final_test):
  audit            dataset / baseline eligibility report
  grid             detectors x baselines on validation (Perch and AST), selection
  thresholds       threshold policies for the selected detector (validation only)
  synthetic        controlled perturbation experiments (separate synthetic embeddings)
  analysis         PCA / UMAP, recording-identity, loudness and condition effects
  humpback_dev     classifier behaviour on train / val humpback recordings (no test data)
  temporal_dev     anomaly events on val / unknown_eval / unlabeled inference windows
  integration_dev  anomaly-aware interpretation of SRKW detections on validation
  freeze           frozen configuration + SHA-256
  figures          figures from validation / exploratory outputs
  final_test       test metrics, test anomaly events, test humpback false-alarm investigation (once, hash verified)
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
import pickle
import sys
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _common import base_parser, init  # noqa: E402

from oceansentinel.anomaly import baseline as BL  # noqa: E402
from oceansentinel.anomaly.detectors import (ConditionalDetector, KNNAnomaly, StandardizedEnsemble,  # noqa: E402
                                             build_detector, spec_key)
from oceansentinel.anomaly.evaluation import (auroc, binary_metrics, describe, group_bootstrap_auroc,  # noqa: E402
                                              percentile_threshold, robust_threshold, threshold_by_group)
from oceansentinel.anomaly.temporal import AnomalyEventParams, anomaly_events, overlaps  # noqa: E402
from oceansentinel.embed.analysis import load as load_store  # noqa: E402
from oceansentinel.embed.store import EmbeddingStore  # noqa: E402
from oceansentinel.events.matching import evaluate, merge_into_bouts  # noqa: E402
from oceansentinel.events.predictions import FrozenPredictor  # noqa: E402
from oceansentinel.events.segmentation import SegParams, segment_recording  # noqa: E402
from oceansentinel.train.data import load_dev  # noqa: E402
from oceansentinel.utils.tracking import ExperimentRun  # noqa: E402

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml", "configs/training.yaml",
           "configs/openset.yaml", "configs/events.yaml", "configs/anomaly.yaml"]
STAGES = ["audit", "grid", "thresholds", "synthetic", "analysis", "humpback_dev", "temporal_dev", "integration_dev",
          "freeze", "figures"]
EXPLORATORY = ("unknown_eval", "unlabeled")


def jdump(x):
    return json.dumps(x, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


class Ctx:
    def __init__(self, cfg):
        self.cfg, self.A, self.E, self.T = cfg, cfg.get("anomaly"), cfg.get("events"), cfg.get("training")
        self.root = cfg.root
        self.rep, self.out = self.root / self.A["reports_dir"], self.root / self.A["output_dir"]
        for p in (self.rep, self.out / "events", self.out / "figures", self.out / "window_scores"):
            p.mkdir(parents=True, exist_ok=True)
        self.recs = {r["recording_id"]: r for r in csv.DictReader((self.root / "data/manifests/recordings.csv").open(encoding="utf-8"))}
        self.anns = defaultdict(list)
        for a in csv.DictReader((self.root / "data/manifests/annotations.csv").open(encoding="utf-8")):
            self.anns[a["recording_id"]].append(a)
        self.path = self.rep / "phase7_results.json"
        self.res = json.loads(self.path.read_text()) if self.path.exists() else {}
        self._data = {}

    def save(self):
        self.path.write_text(jdump(self.res), encoding="utf-8")

    def layer(self, bb):
        return self.T["backbones"][bb]["layer"]

    def data(self, bb, splits=("train", "val", "unknown_eval", "unlabeled")):
        key = (bb, tuple(splits))
        if key not in self._data:
            d = load_dev(self.root / self.cfg.get("models.embeddings_dir") / bb, splits)
            self._data[key] = (d["layers"][self.layer(bb)], d["meta"])
        return self._data[key]

    def frozen(self):
        return json.loads((self.rep / "frozen_anomaly_config.json").read_text())


# ----------------------------------------------------------------------------- shared helpers

def eval_sets(meta, split):
    s = np.asarray(meta["split"], object)
    src, st = np.asarray(meta["source_dataset"], object), np.asarray(meta["label_status"], object)
    unc = BL._bool(meta["uncertain"])
    sel = s == split
    return {"normal": sel & (src == "orcasound_podcast") & (st == "negative") & ~unc,
            "srkw": sel & (src == "orcasound_podcast") & (st == "positive"),
            "hb_call": sel & (src == "orcasound_humpback") & (st == "positive") & ~unc,
            "hb_gap": sel & (src == "orcasound_humpback") & (st == "unannotated") & ~unc,
            "vessel": sel & (src == "orcasound_vessels") & (st == "weak"),
            "sperm": (s == "unknown_eval"), "mbari": (s == "unlabeled")}


def ref_for(baseline, X, meta, A):
    """(X_ref, ref_mask, conditions or None) for a baseline name."""
    base = "extended_background" if baseline.startswith("extended_") else baseline
    m = BL.reference_mask(meta, base)
    cond = None
    if baseline == "extended_robust":
        keep = BL.robust_trim(X[m], A["robust_trim_frac"])
        idx = np.where(m)[0][~keep]
        m = m.copy()
        m[idx] = False
    if baseline == "extended_conditional":
        cond = BL.condition_of(meta)[m]
    return X[m], m, cond


def fit_detector(spec, baseline, X, meta, A, groups=None):
    Xr, m, cond = ref_for(baseline, X, meta, A)
    if baseline == "extended_conditional":
        det = ConditionalDetector(lambda: build_detector(spec), A["conditional_min_n"]).fit(Xr, cond)
    elif spec["family"] == "autoencoder":
        det = build_detector(spec).fit(Xr, groups=np.asarray(meta["group_id"])[m])
    else:
        det = build_detector(spec).fit(Xr)
    return det, m


def score_with(det, X, meta, idx=None):
    idx = np.arange(len(X)) if idx is None else idx
    if isinstance(det, ConditionalDetector):
        return det.score(X[idx], BL.condition_of({"source_sample_rate": np.asarray(meta["source_sample_rate"])[idx]}))
    return det.score(X[idx])


def metric_row(s, E):
    r = {"auroc_srkw": auroc(s[E["normal"]], s[E["srkw"]]), "auroc_hb_within": auroc(s[E["hb_gap"]], s[E["hb_call"]]),
         "auroc_hb_cross": auroc(s[E["normal"]], s[E["hb_call"]]), "auroc_vessel": auroc(s[E["normal"]], s[E["vessel"]]),
         "auroc_hbgap_vs_normal": auroc(s[E["normal"]], s[E["hb_gap"]])}
    v = [r["auroc_srkw"], r["auroc_hb_within"]]
    r["primary"] = float(np.mean(v)) if None not in v else None
    thr = percentile_threshold(s[E["normal"]], 97.5)
    for k in ("srkw", "hb_call", "hb_gap", "vessel"):
        r[f"flag_{k}_at_p97.5"] = float((s[E[k]] >= thr).mean()) if E[k].any() else None
    return r


def specs_for(A):
    M = A["methods"]
    out = []
    for k, metric, agg, stdz in itertools.product(M["knn"]["k"], M["knn"]["metric"], M["knn"]["agg"], M["knn"]["standardize"]):
        if k == 1 and agg != "kth":
            continue
        out.append({"family": "knn", "k": k, "metric": metric, "agg": agg, "standardize": stdz})
    for p, cov in itertools.product(M["mahalanobis"]["pca_dims"], M["mahalanobis"]["covariance"]):
        out.append({"family": "mahalanobis", "pca_dims": p, "covariance": cov})
    for dms in M["pca_recon"]["dims"]:
        out.append({"family": "pca_recon", "dims": dms})
    for p, sd in itertools.product(M["iforest"]["pca_dims"], M["iforest"]["seeds"]):
        out.append({"family": "iforest", "n_estimators": M["iforest"]["n_estimators"][0], "pca_dims": p, "seed": sd})
    return out


def config_key(spec):
    s = {k: v for k, v in spec.items() if k != "seed"}
    return spec_key(s)


def write_rows(path: Path, rows, cols=None):
    cols = cols or list(rows[0].keys()) if rows else (cols or ["empty"])
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def manifest_rms(root, config="train_5s"):
    out = {}
    for r in read_rows(root / f"data/processed/windows/{config}.csv.gz"):
        out[r["window_id"]] = float(r["rms_dbfs"]) if r["rms_dbfs"] not in ("", "nan") else np.nan
    return out


def selected_detector(c, bb, X, meta):
    sel = c.res["grid"]["selected"]
    spec = dict(sel["spec"])
    det, m = fit_detector(spec, sel["baseline"], X, meta, c.A)
    return det, m, spec, sel["baseline"]


# ----------------------------------------------------------------------------- stage: audit

def stage_audit(c: Ctx):
    rep = {"note": "Counts from the HDF5 metadata (train_5s for Perch, train_ast for AST). Test rows: metadata only."}
    from oceansentinel.train.data import read_meta_only
    rms = manifest_rms(c.root)
    for bb in c.A["backbones"]:
        rep[bb] = {}
        for sp in ("train", "val", "test", "unknown_eval", "unlabeled"):
            m = read_meta_only(c.root / c.cfg.get("models.embeddings_dir") / bb / f"{sp}.h5")
            rep[bb][sp] = {"windows": int(m["_rows"]),
                           "by_source_status": {f"{a}:{b}": n for (a, b), n in Counter(zip(m["source_dataset"], m["label_status"])).items()},
                           "qc_status": dict(Counter(m["qc_status"])), "uncertain_flag": int(np.sum(BL._bool(m["uncertain"]))),
                           "conditions": dict(Counter(BL.condition_of(m)))}
    X, meta = c.data("perch")
    rep["baselines_perch"] = {}
    for b in c.A["baselines"]:
        Xr, mk, cond = ref_for(b, X, meta, c.A)
        rr = np.array([rms.get(w, np.nan) for w in np.asarray(meta["window_id"])[mk]])
        rep["baselines_perch"][b] = BL.composition(meta, mk, {
            "days": dict(Counter(c.recs[r]["recording_date"] for r in set(np.asarray(meta["recording_id"])[mk]))),
            "rms_dbfs_median": float(np.nanmedian(rr)), "rms_dbfs_p05_p95": [float(np.nanpercentile(rr, 5)), float(np.nanpercentile(rr, 95))]})
    E = eval_sets(meta, "val")
    rep["val_eval_sets_perch"] = {k: {"windows": int(v.sum()), "recordings": len(set(np.asarray(meta["recording_id"])[v])),
                                      "groups": len(set(np.asarray(meta["group_id"])[v]))} for k, v in E.items()}
    Xa, ma = c.data("ast")
    Ea = eval_sets(ma, "val")
    rep["val_eval_sets_ast"] = {k: int(v.sum()) for k, v in Ea.items()}
    rep["baselines_ast"] = {b: int(ref_for(b, Xa, ma, c.A)[1].sum()) for b in c.A["baselines"]}
    # Pod.Cast negative content check: how many are within 2.5 s of an annotated call or uncertain region
    c.res["audit"] = rep
    (c.rep / "dataset_eligibility.json").write_text(jdump(rep), encoding="utf-8")
    lines = ["# Phase 7 dataset eligibility (generated by scripts/phase7_run.py --stage audit)", "",
             "| Baseline (Perch, train only) | Windows | Recordings | Groups | Composition | Chains | Days |", "|---|---|---|---|---|---|---|"]
    for b, v in rep["baselines_perch"].items():
        lines.append(f"| {b} | {v['windows']} | {v['recordings']} | {v['groups']} | {v['by_source_status']} | {v['by_condition']} | {v['days']} |")
    lines += ["", "| Validation evaluation set (Perch) | Windows | Recordings | Groups |", "|---|---|---|---|"]
    for k, v in rep["val_eval_sets_perch"].items():
        lines.append(f"| {k} | {v['windows']} | {v['recordings']} | {v['groups']} |")
    (c.rep / "dataset_eligibility.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(jdump(rep["baselines_perch"]))
    print(jdump(rep["val_eval_sets_perch"]))


# ----------------------------------------------------------------------------- stage: grid

def model_mb(det):
    try:
        if isinstance(det, ConditionalDetector):
            return sum(len(pickle.dumps(d)) for d in [det.global_, *det.by_.values()]) / 1e6
        if det.family == "autoencoder":
            return sum(p.numel() * 4 for p in det.net.parameters()) / 1e6
        return len(pickle.dumps(det)) / 1e6
    except Exception:  # noqa: BLE001
        return None


def run_grid(c: Ctx, bb: str, specs, baselines, ae=True):
    X, meta = c.data(bb)
    E = eval_sets(meta, "val")
    val_idx = np.where(np.asarray(meta["split"]) == "val")[0]
    rows = []
    for b in baselines:
        for spec in specs:
            tracemalloc.start()
            t0 = time.perf_counter()
            det, m = fit_detector(spec, b, X, meta, c.A)
            t_fit = time.perf_counter() - t0
            t0 = time.perf_counter()
            s = np.full(len(X), np.nan)
            s[val_idx] = score_with(det, X, meta, val_idx)
            t_score = time.perf_counter() - t0
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            r = {"backbone": bb, "baseline": b, "family": spec["family"], "config": config_key(spec), "seed": spec.get("seed"),
                 "spec": spec, "n_ref": int(m.sum()), "fit_s": t_fit, "score_ms_per_1k": 1e6 * t_score / len(val_idx),
                 "peak_mem_mb": peak / 1e6, "model_mb": model_mb(det),
                 **metric_row(s, E)}
            if spec["family"] == "autoencoder":
                inner = det.by_.get("sr20000", det.global_) if isinstance(det, ConditionalDetector) else det
                r.update(ae_epochs=inner.epochs_run_, ae_holdout_mse=inner.best_holdout_mse_)
            rows.append(r)
        print(f"{bb} {b}: {len(specs)} configs", flush=True)
    return rows


def aggregate(rows):
    """Average over seeds per (backbone, baseline, config)."""
    g = defaultdict(list)
    for r in rows:
        g[(r["backbone"], r["baseline"], r["config"])].append(r)
    out = []
    for (bb, b, cfgk), rs in g.items():
        a = {"backbone": bb, "baseline": b, "config": cfgk, "family": rs[0]["family"], "spec": {k: v for k, v in rs[0]["spec"].items() if k != "seed"},
             "n_seeds": len(rs), "n_ref": rs[0]["n_ref"]}
        for k in rs[0]:
            if k.startswith(("auroc", "primary", "flag_", "fit_s", "score_ms", "peak_mem", "model_mb", "ae_")):
                v = [x[k] for x in rs if x[k] is not None]
                a[k] = float(np.mean(v)) if v else None
                if len(rs) > 1 and k in ("primary", "auroc_srkw", "auroc_hb_within") and v:
                    a[k + "_sd"] = float(np.std(v))
        out.append(a)
    return out


def select(agg, A, bb="perch"):
    S = A["selection"]
    cand = [r for r in agg if r["backbone"] == bb and r["primary"] is not None]
    best = max(r["primary"] for r in cand)
    near = [r for r in cand if r["primary"] >= best - S["tie_tolerance"]]
    lim = S.get("max_other_chain_background_flag")
    if lim is not None:   # protocol amendment 1 (docs/anomaly/PROTOCOL.md section 10)
        ok = [r for r in near if r.get("flag_hb_gap_at_p97.5") is None or r["flag_hb_gap_at_p97.5"] <= lim]
        near = ok or near
    fo, bo = S["family_order"], S["baseline_order"]

    def simple(r):
        sp = r["spec"]
        return (fo.index(r["family"]), bo.index(r["baseline"]), sp.get("k", 0), sp.get("pca_dims") or 9999, sp.get("dims", 0),
                0 if sp.get("standardize", True) else 1, ["kth", "mean", "median"].index(sp.get("agg", "kth")),
                0 if sp.get("metric", "cosine") == "cosine" else 1, -r["primary"])
    near.sort(key=simple)
    return near[0], best, near


def stage_grid(c: Ctx):
    A = c.A
    specs = specs_for(A)
    rows = []
    for bb in A["backbones"]:
        rows += run_grid(c, bb, specs, A["baselines"])
        aeM = A["methods"]["autoencoder"]
        ae_specs = [{"family": "autoencoder", "hidden": h, "bottleneck": z, "seed": sd}
                    for h, z, sd in itertools.product(aeM["hidden"], aeM["bottleneck"], aeM["seeds"])]
        rows += run_grid(c, bb, ae_specs, aeM["baselines"])
    agg = aggregate(rows)
    # ensemble of the best config of the two strongest families (Perch and AST separately, best baseline)
    for bb in A["backbones"]:
        fam_best = {}
        for r in agg:
            if r["backbone"] == bb and r["primary"] is not None and r["family"] != "autoencoder":
                if r["family"] not in fam_best or r["primary"] > fam_best[r["family"]]["primary"]:
                    fam_best[r["family"]] = r
        top = sorted(fam_best.values(), key=lambda r: -r["primary"])[:2]
        if len(top) == 2 and top[0]["baseline"] != "extended_conditional":
            b = top[0]["baseline"]
            X, meta = c.data(bb)
            E = eval_sets(meta, "val")
            val_idx = np.where(np.asarray(meta["split"]) == "val")[0]
            Xr, m, _ = ref_for(b, X, meta, A)
            t0 = time.perf_counter()
            ens = StandardizedEnsemble([build_detector(dict(t["spec"], **({"seed": 0} if t["family"] == "iforest" else {}))) for t in top]).fit(Xr)
            s = np.full(len(X), np.nan)
            s[val_idx] = ens.score(X[val_idx])
            agg.append({"backbone": bb, "baseline": b, "config": "ensemble(" + " + ".join(t["config"] for t in top) + ")",
                        "family": "ensemble", "spec": {"family": "ensemble", "members": [t["spec"] for t in top]},
                        "n_seeds": 1, "n_ref": int(m.sum()), "fit_s": time.perf_counter() - t0, **metric_row(s, E)})
    sel, best, near = select(agg, A, "perch")
    sel_ast, best_ast, _ = select(agg, A, "ast")
    write_rows(c.rep / "experiment_comparison.csv", [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in agg])
    write_rows(c.rep / "experiment_runs.csv.gz", [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows])
    fam = {}
    for bb in A["backbones"]:
        for f in ("knn", "mahalanobis", "pca_recon", "iforest", "autoencoder", "ensemble"):
            rs = [r for r in agg if r["backbone"] == bb and r["family"] == f and r["primary"] is not None]
            if rs:
                b_ = max(rs, key=lambda r: r["primary"])
                fam[f"{bb}:{f}"] = {k: b_.get(k) for k in ("baseline", "config", "primary", "primary_sd", "auroc_srkw", "auroc_hb_within",
                                                          "auroc_hb_cross", "auroc_vessel", "auroc_hbgap_vs_normal", "flag_srkw_at_p97.5",
                                                          "flag_hb_call_at_p97.5", "flag_vessel_at_p97.5", "fit_s", "score_ms_per_1k", "peak_mem_mb", "model_mb", "n_ref")}
    base_tab = {}
    for bb in A["backbones"]:
        for b in A["baselines"]:
            rs = [r for r in agg if r["backbone"] == bb and r["baseline"] == b and r["primary"] is not None]
            if rs:
                b_ = max(rs, key=lambda r: r["primary"])
                base_tab[f"{bb}:{b}"] = {k: b_.get(k) for k in ("config", "primary", "auroc_srkw", "auroc_hb_within", "auroc_hb_cross",
                                                               "auroc_vessel", "auroc_hbgap_vs_normal", "n_ref")}
    c.res["grid"] = {"n_runs": len(rows), "n_configs": len(agg), "selected": {k: sel[k] for k in ("baseline", "config", "family", "spec", "primary",
                     "auroc_srkw", "auroc_hb_within", "auroc_hb_cross", "auroc_vessel", "auroc_hbgap_vs_normal", "n_ref")},
                     "best_primary": best, "near_ties": [(r["baseline"], r["config"], r["primary"]) for r in near],
                     "selected_ast": {k: sel_ast[k] for k in ("baseline", "config", "family", "spec", "primary", "auroc_srkw", "auroc_hb_within",
                                                              "auroc_hb_cross", "auroc_vessel")},
                     "best_by_family": fam, "best_by_baseline": base_tab}
    print(jdump(c.res["grid"]["selected"]), "\nnear ties", len(near))
    print(jdump(fam))
    print(jdump(base_tab))


def stage_reselect(c: Ctx):
    """Re-apply the selection rule (protocol amendment 1) to the stored validation grid; no re-scoring."""
    agg = []
    for r in csv.DictReader((c.rep / "experiment_comparison.csv").open(encoding="utf-8")):
        d = {}
        for k, v in r.items():
            if k == "spec":
                d[k] = json.loads(v)
            elif k in ("backbone", "baseline", "config", "family"):
                d[k] = v
            else:
                try:
                    d[k] = float(v) if v not in ("", "None") else None
                except ValueError:
                    d[k] = v
        agg.append(d)
    g = c.res["grid"]
    g["selected_original"], g["selected_ast_original"] = g["selected"], g["selected_ast"]
    keys = ("baseline", "config", "family", "spec", "primary", "auroc_srkw", "auroc_hb_within", "auroc_hb_cross", "auroc_vessel",
            "auroc_hbgap_vs_normal", "flag_hb_gap_at_p97.5", "flag_vessel_at_p97.5", "flag_srkw_at_p97.5", "n_ref")
    for bb, key in (("perch", "selected"), ("ast", "selected_ast")):
        sel, best, near = select(agg, c.A, bb)
        sel["spec"] = {k: (int(v) if isinstance(v, float) and v.is_integer() and k in ("k", "pca_dims", "dims", "n_estimators") else v)
                       for k, v in sel["spec"].items()}
        g[key] = {k: sel.get(k) for k in keys}
        if bb == "perch":
            g["near_ties_after_amendment"] = [(r["baseline"], r["config"], r["primary"], r.get("flag_hb_gap_at_p97.5")) for r in near]
    g["amendment"] = c.A["selection"].get("max_other_chain_background_flag")
    print(jdump({k: g[k] for k in ("selected", "selected_ast", "selected_original", "near_ties_after_amendment")}))


# ----------------------------------------------------------------------------- stage: thresholds

def stage_thresholds(c: Ctx):
    out = {}
    for bb in c.A["backbones"]:
        X, meta = c.data(bb)
        sel = c.res["grid"]["selected" if bb == "perch" else "selected_ast"]
        det, m = fit_detector(dict(sel["spec"]), sel["baseline"], X, meta, c.A) if sel["family"] != "ensemble" else (None, None)
        if det is None:
            raise RuntimeError("ensemble selection: threshold stage expects a single detector")
        E = eval_sets(meta, "val")
        s = np.full(len(X), np.nan)
        idx = np.where(np.asarray(meta["split"]) != "train")[0]
        s[idx] = score_with(det, X, meta, idx)
        ref_scores = det.score(X[m], exclude_self=True) if not isinstance(det, ConditionalDetector) else \
            det.score(X[m], BL.condition_of({"source_sample_rate": np.asarray(meta["source_sample_rate"])[m]}), exclude_self=True)
        sn = s[E["normal"]]
        cands = {f"val_p{q:g}": percentile_threshold(sn, q) for q in c.A["thresholds"]["percentiles"]}
        cands["val_robust_z3"] = robust_threshold(sn, c.A["thresholds"]["robust_z"])
        cands["train_ref_p97.5"] = percentile_threshold(ref_scores, 97.5)
        gid = np.asarray(meta["group_id"])
        anom = E["srkw"] | E["hb_call"]
        tab = {}
        for name, t in cands.items():
            bm = binary_metrics(sn, s[anom], t)
            tab[name] = {"threshold": t, "fpr_normal": bm["fpr"], "precision_val": bm["precision"], "f1_val": bm["f1"],
                         **{f"det_{k}": float((s[E[k]] >= t).mean()) for k in ("srkw", "hb_call", "hb_gap", "vessel")},
                         **{f"flag_{k}": float((s[E[k]] >= t).mean()) for k in ("sperm", "mbari")},
                         "group_fpr_range": threshold_by_group(sn, gid[E["normal"]], 97.5)["fpr_at_pooled_range"] if name == "val_p97.5" else None}
            per_g = {g: float((sn[gid[E["normal"]] == g] >= t).mean()) for g in sorted(set(gid[E["normal"]]))}
            tab[name]["fpr_by_group"] = per_g
        stab = threshold_by_group(sn, gid[E["normal"]], 97.5)
        # bootstrap of the p97.5 threshold over val normal groups
        rng = np.random.default_rng(c.A["bootstrap"]["seed"])
        gs = sorted(set(gid[E["normal"]]))
        boots = []
        for _ in range(500):
            pick = rng.choice(gs, len(gs))
            boots.append(np.percentile(np.concatenate([sn[gid[E["normal"]] == g] for g in pick]), 97.5))
        ci = group_bootstrap_auroc(s[E["normal"]], gid[E["normal"]], s[E["srkw"]], gid[E["srkw"]], c.A["bootstrap"]["n"], c.A["bootstrap"]["seed"])
        ci_hb = group_bootstrap_auroc(s[E["hb_gap"]], gid[E["hb_gap"]], s[E["hb_call"]], gid[E["hb_call"]], 200, 0)
        out[bb] = {"selected": sel["config"], "baseline": sel["baseline"], "candidates": tab, "final": c.A["thresholds"]["final"],
                   "final_threshold": cands[c.A["thresholds"]["final"]], "per_group_p97.5": stab,
                   "p97.5_bootstrap_range": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                   "auroc_srkw_group_ci": ci, "auroc_hb_within_group_ci": ci_hb,
                   "metrics_val_at_final": binary_metrics(sn, s[anom], cands[c.A["thresholds"]["final"]])}
        np.save(c.out / "window_scores" / f"{bb}_dev_scores.npy", s)
    c.res["thresholds"] = out
    print(jdump({bb: {k: v for k, v in o.items() if k in ("final_threshold", "candidates", "p97.5_bootstrap_range", "auroc_srkw_group_ci")} for bb, o in out.items()}))


# ----------------------------------------------------------------------------- stage: synthetic

def stage_synthetic(c: Ctx):
    out = {}
    from oceansentinel.events.predictions import FrozenPredictor  # noqa: F401  (perch classifier below)
    import joblib
    for bb in c.A["backbones"]:
        f = c.root / c.A["synthetic_dir"] / f"{bb}.npz"
        if not f.exists():
            print(f"missing {f}")
            continue
        Z = np.load(f, allow_pickle=False)
        Xs = Z["X"].astype(np.float32)
        spec, ctype, wid = Z["spec"], Z["carrier_type"], Z["window_id"]
        X, meta = c.data(bb)
        sel = c.res["grid"]["selected" if bb == "perch" else "selected_ast"]
        det, m = fit_detector(dict(sel["spec"]), sel["baseline"], X, meta, c.A)
        thr = c.res["thresholds"][bb]["final_threshold"]
        if isinstance(det, ConditionalDetector):
            ss = det.score(Xs, np.array(["sr20000"] * len(Xs), object))      # all carriers are Pod.Cast (20 kHz chain)
        else:
            ss = det.score(Xs)
        # sanity: clean synthetic embedding vs stored validation embedding of the same window
        pos = {w: i for i, w in enumerate(np.asarray(meta["window_id"]))}
        cl = np.where(spec == "clean")[0]
        A_ = Xs[cl] / np.linalg.norm(Xs[cl], axis=1, keepdims=True)
        B_ = X[[pos[w] for w in wid[cl]]]
        B_ = B_ / np.linalg.norm(B_, axis=1, keepdims=True)
        cos = (A_ * B_).sum(1)
        sel_model = joblib.load(c.root / f"outputs/models/phase4b/{bb}_srkw_selected.joblib")["model"]
        if bb == "perch":
            T = float(joblib.load(c.root / "outputs/models/phase5/openset_policy.joblib")["temperature"])
            p = 1 / (1 + np.exp(-sel_model.logit(Xs) / T))
        else:
            p = sel_model.predict_proba(Xs)
        res = {"windows": int(len(Xs)), "clean_vs_stored_cosine_min": float(cos.min()), "clean_vs_stored_cosine_median": float(np.median(cos)),
               "threshold": thr, "by_spec": {}}
        for ct in ("background", "srkw"):
            clean = ss[(ctype == ct) & (spec == "clean")]
            for sp in sorted(set(spec[ctype == ct])):
                mk = (ctype == ct) & (spec == sp)
                res["by_spec"][f"{ct}|{sp}"] = {"n": int(mk.sum()), "score_median": float(np.median(ss[mk])),
                                               "flag_rate": float((ss[mk] >= thr).mean()),
                                               "auroc_vs_clean": auroc(clean, ss[mk]) if sp != "clean" else None,
                                               "p_srkw_mean": float(p[mk].mean()), "srkw_positive_rate": float((p[mk] >= 0.5).mean())}
        out[bb] = res
    c.res["synthetic"] = out
    for bb, r in out.items():
        print(bb, r["clean_vs_stored_cosine_min"], r["threshold"])
        for k, v in r["by_spec"].items():
            print(f"  {k:32s} flag {v['flag_rate']:.2f} auroc {v['auroc_vs_clean'] if v['auroc_vs_clean'] is None else round(v['auroc_vs_clean'],3)} p>=.5 {v['srkw_positive_rate']:.2f}")


# ----------------------------------------------------------------------------- stage: analysis

def stage_analysis(c: Ctx):
    from scipy.stats import spearmanr
    from sklearn.decomposition import PCA
    X, meta = c.data("perch")
    sel = c.res["grid"]["selected"]
    det, m = fit_detector(dict(sel["spec"]), sel["baseline"], X, meta, c.A)
    s = np.load(c.out / "window_scores" / "perch_dev_scores.npy")
    E = eval_sets(meta, "val")
    rid, gid = np.asarray(meta["recording_id"]), np.asarray(meta["group_id"])
    res = {}
    # recording identity: leave-one-out nearest neighbour inside the reference
    knn = KNNAnomaly(1, "cosine").fit(X[m])
    nb = knn.neighbours(X[m], 5, exclude_self=True)
    r_ref, g_ref = rid[m], gid[m]
    same_rec = float((r_ref[nb[:, 0]] == r_ref).mean())
    same_grp = float((g_ref[nb[:, 0]] == g_ref).mean())
    cnt = Counter(r_ref)
    chance_rec = float(sum((v / len(r_ref)) * ((v - 1) / (len(r_ref) - 1)) for v in cnt.values()))
    res["reference_nn_same_recording"] = {"observed": same_rec, "chance": chance_rec, "same_group": same_grp,
                                          "top5_same_recording": float((r_ref[nb] == r_ref[:, None]).mean())}
    # how much of the val-normal score variance is explained by recording (eta^2)
    sn, rn = s[E["normal"]], rid[E["normal"]]
    grand = sn.mean()
    ss_b = sum(len(sn[rn == r]) * (sn[rn == r].mean() - grand) ** 2 for r in set(rn))
    res["val_normal_eta2_recording"] = float(ss_b / ((sn - grand) ** 2).sum())
    res["val_normal_score_by_recording"] = {r[-30:]: float(np.median(sn[rn == r])) for r in sorted(set(rn))}
    # loudness
    rms = manifest_rms(c.root)
    w = np.asarray(meta["window_id"])
    for k in ("normal", "srkw", "hb_call", "hb_gap", "vessel", "mbari", "sperm"):
        rr = np.array([rms.get(x, np.nan) for x in w[E[k]]])
        ok = np.isfinite(rr)
        if ok.sum() > 10:
            rho = spearmanr(s[E[k]][ok], rr[ok])
            res.setdefault("score_vs_rms_spearman", {})[k] = {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": int(ok.sum()),
                                                               "rms_median": float(np.median(rr[ok]))}
    # recording day / condition summaries on val + exploratory
    cond = BL.condition_of(meta)
    res["score_by_set"] = {k: describe(s[E[k]], c.res["thresholds"]["perch"]["final_threshold"]) for k in E}
    res["score_by_condition_nontrain"] = {cc: describe(s[(cond == cc) & (np.asarray(meta["split"]) != "train")]) for cc in sorted(set(cond))}
    days = np.array([c.recs[r]["recording_date"] for r in rid])
    res["val_normal_by_day"] = {d: describe(s[E["normal"] & (days == d)]) for d in sorted(set(days[E["normal"]]))}
    res["val_srkw_by_day"] = {d: describe(s[E["srkw"] & (days == d)]) for d in sorted(set(days[E["srkw"]]))}
    # PCA / UMAP fitted on the reference only
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X[m])
    pca = PCA(50, random_state=0).fit(sc.transform(X[m]))
    res["pca_explained_variance_2"] = [float(v) for v in pca.explained_variance_ratio_[:2]]
    res["pca_explained_variance_50"] = float(pca.explained_variance_ratio_.sum())
    sets = {"reference (train)": m, "val normal": E["normal"], "val SRKW call": E["srkw"], "val humpback call": E["hb_call"],
            "val humpback gap": E["hb_gap"], "val vessel": E["vessel"], "sperm (exploratory)": E["sperm"], "MBARI (unlabelled)": E["mbari"]}
    P = pca.transform(sc.transform(X))
    emb2 = {"pca": P[:, :2]}
    try:
        import umap
        t0 = time.perf_counter()
        um = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit(P[m])
        emb2["umap"] = um.transform(P)
        res["umap_seconds"] = time.perf_counter() - t0
    except Exception as ex:  # noqa: BLE001
        res["umap_error"] = repr(ex)
    rng = np.random.default_rng(0)
    for name, Y in emb2.items():
        fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
        for lab, mk in sets.items():
            ii = np.where(mk)[0]
            if len(ii) > 600:
                ii = rng.choice(ii, 600, replace=False)
            ax[0].scatter(Y[ii, 0], Y[ii, 1], s=5, alpha=0.5, label=f"{lab} ({mk.sum()})")
        ax[0].legend(markerscale=3, fontsize=8)
        ax[0].set_title(f"{name.upper()} fitted on the {sel['baseline']} reference (train only)")
        ii = np.where(np.asarray(meta["split"]) != "train")[0]
        sc_ = ax[1].scatter(Y[ii, 0], Y[ii, 1], s=4, c=np.clip(s[ii], None, np.nanpercentile(s[ii], 99)), cmap="viridis")
        plt.colorbar(sc_, ax=ax[1], label="anomaly score")
        ax[1].set_title("non-train windows coloured by anomaly score")
        fig.suptitle("Clusters show embedding similarity, not species identity", fontsize=10)
        fig.tight_layout()
        fig.savefig(c.out / "figures" / f"{name}_embedding.png", dpi=110)
        plt.close(fig)
    # score distributions per set
    fig, ax = plt.subplots(figsize=(10, 5))
    thr = c.res["thresholds"]["perch"]["final_threshold"]
    for lab, mk in list(sets.items())[1:]:
        ax.hist(s[mk], bins=50, histtype="step", density=True, label=lab, lw=1.3)
    ax.axvline(thr, color="k", ls="--", label=f"threshold {thr:.3f}")
    ax.set_xlabel(f"anomaly score ({sel['config']}, {sel['baseline']})")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(c.out / "figures" / "score_distributions.png", dpi=110)
    plt.close(fig)
    # recording-level score boxplot (non-train)
    nt = np.where(np.asarray(meta["split"]) != "train")[0]
    recs = sorted(set(rid[nt]), key=lambda r: (np.asarray(meta["source_dataset"])[nt][rid[nt] == r][0], r))
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.boxplot([s[nt][rid[nt] == r] for r in recs], showfliers=False)
    ax.axhline(thr, color="k", ls="--")
    ax.set_xticks(range(1, len(recs) + 1), [c.recs[r]["source_dataset"].replace("orcasound_", "")[:8] + ":" + r[-6:] for r in recs], rotation=90, fontsize=6)
    ax.set_ylabel("anomaly score")
    ax.set_title("Recording-level score distributions (val, sperm exploratory, MBARI unlabelled)")
    fig.tight_layout()
    fig.savefig(c.out / "figures" / "recording_scores.png", dpi=110)
    plt.close(fig)
    c.res["analysis"] = res
    print(jdump({k: v for k, v in res.items() if k not in ("val_normal_score_by_recording", "score_by_condition_nontrain")}))


# ----------------------------------------------------------------------------- stage: humpback_dev

def classifier_on_store(c: Ctx, X, meta):
    pr = c.predictor()
    out = pr.predict(X)
    return out


def predictor(c: Ctx):
    days = {k: v["recording_date"] for k, v in c.recs.items()}
    return FrozenPredictor(c.root, c.root / c.cfg.get("models.embeddings_dir") / "perch", c.T["tasks"]["srkw_detection"], days)


Ctx.predictor = predictor


def humpback_window_table(c: Ctx, X, meta, s, splits, ast=None):
    out = predictor(c).predict(X)
    src, st, sp = np.asarray(meta["source_dataset"]), np.asarray(meta["label_status"]), np.asarray(meta["split"])
    res = {}
    for split in splits:
        for source in ("orcasound_humpback", "orcasound_vessels", "orcasound_podcast"):
            mk = (sp == split) & (src == source)
            if not mk.any():
                continue
            kp = mk & (out["state"] == "known_positive")
            r = {"windows": int(mk.sum()), "states": dict(Counter(out["state"][mk])),
                 "known_positive": int(kp.sum()), "known_positive_by_label_status": dict(Counter(st[kp])),
                 "p_srkw_median_known_positive": float(np.median(out["p_srkw"][kp])) if kp.any() else None,
                 "unfamiliarity_median_known_positive": float(np.median(out["unfamiliarity"][kp])) if kp.any() else None,
                 "anomaly_median_known_positive": float(np.median(s[kp])) if kp.any() else None,
                 "anomaly_median_all": float(np.median(s[mk]))}
            if source == "orcasound_humpback":
                for lab in ("positive", "unannotated"):
                    mm = mk & (st == lab)
                    r[f"srkw_positive_rate_{lab}"] = float((out["p_srkw"][mm] >= 0.5).mean()) if mm.any() else None
                    r[f"known_positive_rate_{lab}"] = float((out["state"][mm] == "known_positive").mean()) if mm.any() else None
            res[f"{split}:{source}"] = r
    return res, out


def stage_humpback_dev(c: Ctx):
    """Classifier behaviour on humpback / vessel recordings it never saw in training (train + val only)."""
    X, meta = c.data("perch")
    sel = c.res["grid"]["selected"]
    det, m = fit_detector(dict(sel["spec"]), sel["baseline"], X, meta, c.A)
    s = np.load(c.out / "window_scores" / "perch_dev_scores.npy")
    # train windows: score each recording leaving its own recording out of the reference (no self-matching)
    tr = np.where(np.asarray(meta["split"]) == "train")[0]
    rid = np.asarray(meta["recording_id"])
    for r in sorted(set(rid[tr])):
        mk_r = rid == r
        meta_lo = dict(meta)
        meta_lo["split"] = np.where(mk_r, "excluded", np.asarray(meta["split"])).astype(object)
        d2, _ = fit_detector(dict(sel["spec"]), sel["baseline"], X, meta_lo, c.A)
        s[np.where(mk_r)[0]] = score_with(d2, X, meta, np.where(mk_r)[0])
    np.save(c.out / "window_scores" / "perch_dev_scores_with_train_lro.npy", s)
    tab, out = humpback_window_table(c, X, meta, s, ("train", "val"))
    # AST classifier on the same recordings (train_ast windows)
    import joblib
    Xa, ma = c.data("ast")
    am = joblib.load(c.root / "outputs/models/phase4b/ast_srkw_selected.joblib")["model"]
    pa = am.predict_proba(Xa)
    ast_tab = {}
    for split in ("train", "val"):
        for source in ("orcasound_humpback", "orcasound_vessels"):
            mk = (np.asarray(ma["split"]) == split) & (np.asarray(ma["source_dataset"]) == source)
            ast_tab[f"{split}:{source}"] = {"windows": int(mk.sum()), "srkw_positive_rate": float((pa[mk] >= 0.5).mean())}
            for lab in ("positive", "unannotated"):
                mm = mk & (np.asarray(ma["label_status"]) == lab)
                if mm.any():
                    ast_tab[f"{split}:{source}"][f"srkw_positive_rate_{lab}"] = float((pa[mm] >= 0.5).mean())
    # which training SRKW recordings do humpback known-positive windows resemble?
    d = load_dev(c.root / c.cfg.get("models.embeddings_dir") / "perch", ("train",))
    from oceansentinel.train import optimize as O
    days = {k: v["recording_date"] for k, v in c.recs.items()}
    D = O.srkw_data(d, "embedding", c.T["tasks"]["srkw_detection"], days)
    tr_srkw = D.subset(~D.partial)
    k1 = KNNAnomaly(1, "cosine").fit(tr_srkw.X)
    hb_kp = np.where((np.asarray(meta["source_dataset"]) == "orcasound_humpback") & (out["state"] == "known_positive"))[0]
    nn_info = {}
    if len(hb_kp):
        nb = k1.neighbours(X[hb_kp], 1)[:, 0]
        ylab = np.asarray(tr_srkw.y)[nb]
        nn_info = {"n": int(len(hb_kp)), "nearest_train_window_is_srkw_call": float(np.mean(ylab == 1)),
                   "nearest_train_recording_days": dict(Counter(days[r] for r in np.asarray(tr_srkw.recording)[nb]))}
    c.res["humpback_dev"] = {"perch_windows": tab, "ast_windows": ast_tab, "nearest_reference_for_humpback_known_positive": nn_info,
                             "note": "train recordings scored with leave-recording-out anomaly references"}
    print(jdump(c.res["humpback_dev"]))


# ----------------------------------------------------------------------------- temporal helpers

def infer_windows(c: Ctx, split):
    p = c.root / c.A["infer_embeddings_dir"] / f"{split}.h5"
    with EmbeddingStore(p, "r") as st:
        b = st.read()
    meta = {k: np.asarray(v) for k, v in b.meta.items()}
    meta["recording_id"] = np.asarray(b.recording_id)
    meta["start_s"], meta["end_s"] = np.asarray(b.start_s), np.asarray(b.end_s)
    return b.embeddings.astype(np.float32), meta


def phase6_window_states(c: Ctx, split):
    rows = read_rows(c.root / c.E["output_dir"] / "window_predictions" / f"{split}.csv.gz")
    return {r["window_id"]: r for r in rows}


def gt_calls(c: Ctx, split):
    """Pod.Cast SRKW calls/bouts (Phase 6 definition) + humpback Raven calls for humpback recordings."""
    pod, hb, hours = {}, {}, {}
    for rid, r in c.recs.items():
        if r["split"] != split:
            continue
        calls = [(float(a["start_s"]), float(a["end_s"])) for a in c.anns.get(rid, []) if a["start_s"] and not a["exclusion_reason"]]
        if r["source_dataset"] == "orcasound_podcast" and r["annotation_scope"] == "srkw_call" and not r["exclusion_reason"]:
            pod[rid] = sorted((float(a["start_s"]), float(a["end_s"])) for a in c.anns.get(rid, [])
                              if a["start_s"] and a["mapped_label"] == "toothed_whale" and not a["exclusion_reason"])
            hours[rid] = float(r["duration_seconds"]) / 3600
        elif r["source_dataset"] == "orcasound_humpback":
            hb[rid] = sorted(calls)
    return pod, {k: merge_into_bouts(v, c.E["ground_truth"]["bout_gap_s"]) for k, v in pod.items()}, hb, hours


def temporal_eval(events, bouts, hours):
    """Overlap-based activity metrics on verified Pod.Cast recordings: bout hit rate, event precision (overlaps
    an annotated call bout), presumed false alarms per hour (time verified SRKW-free; other sounds possible)."""
    ev_by = defaultdict(list)
    for e in events:
        ev_by[e.recording_id].append((e.start_s, e.end_s))
    hits = tot = tp_e = n_e = 0
    for rid in hours:
        b, ev = bouts.get(rid, []), ev_by.get(rid, [])
        hits += sum(overlaps(x, ev) for x in b)
        tot += len(b)
        tp_e += sum(overlaps(e, b) for e in ev)
        n_e += len(ev)
    h = sum(hours.values())
    rec, prec = (hits / tot if tot else 0.0), (tp_e / n_e if n_e else 0.0)
    pred = {k: v for k, v in ev_by.items() if k in hours}
    iou01 = evaluate(pred, bouts, hours, 0.1)
    return {"bout_hit_rate": rec, "event_precision": prec, "f_overlap": 2 * rec * prec / (rec + prec) if rec + prec else 0.0,
            "events": n_e, "false_alarms": n_e - tp_e, "fa_per_hour": (n_e - tp_e) / h if h else None, "hours": h,
            "f1_iou0.1_vs_bouts": iou01["f1"]}


def score_infer(c: Ctx, det, split):
    X, meta = infer_windows(c, split)
    s = score_with(det, X, meta)
    return X, meta, s


def make_events(meta, s, prm):
    out = []
    rid = np.asarray(meta["recording_id"])
    for r in sorted(set(rid)):
        ii = np.where(rid == r)[0]
        ii = ii[np.argsort(meta["start_s"][ii])]
        out += anomaly_events(r, meta["start_s"][ii], s[ii], prm)
    return out


def annotate_events(c: Ctx, events, meta, s, split, det_thr):
    st = phase6_window_states(c, split)
    srkw_ev = defaultdict(list)
    ev6 = c.root / c.E["output_dir"] / "events" / f"{split}_events.csv.gz"
    if ev6.exists():
        for r in read_rows(ev6):
            srkw_ev[r["recording_id"]].append((float(r["start_s"]), float(r["end_s"])))
    unf = defaultdict(list)
    sg = c.root / c.E["output_dir"] / "events" / f"{split}_unfamiliar_segments.csv.gz"
    if sg.exists():
        for r in read_rows(sg):
            unf[r["recording_id"]].append((float(r["start_s"]), float(r["end_s"])))
    rid, wid = np.asarray(meta["recording_id"]), np.asarray(meta["window_id"])
    rows = []
    for k, e in enumerate(events):
        ii = np.where((rid == e.recording_id) & (meta["start_s"] >= e.raw_start_s - 1e-6) & (meta["end_s"] <= e.raw_end_s + 1e-6))[0]
        states = Counter(st[w]["state"] for w in wid[ii] if w in st)
        p = [float(st[w]["p_srkw"]) for w in wid[ii] if w in st]
        n = max(sum(states.values()), 1)
        row = e.to_row()
        row.update(event_id=f"{split}-anom-{k:04d}", split=split, source_dataset=c.recs[e.recording_id]["source_dataset"],
                   site_id=c.recs[e.recording_id]["site_id"], threshold=det_thr,
                   overlaps_srkw_event=overlaps((e.start_s, e.end_s), srkw_ev.get(e.recording_id, [])),
                   overlaps_unfamiliar_segment=overlaps((e.raw_start_s, e.raw_end_s), unf.get(e.recording_id, [])),
                   p_srkw_max=max(p) if p else None,
                   **{f"frac_{x}": states.get(x, 0) / n for x in ("known_positive", "known_negative", "low_confidence", "potentially_unfamiliar")},
                   interpretation="unusual relative to the training background baseline; not a species label")
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- stage: temporal_dev

def stage_temporal_dev(c: Ctx):
    X, meta = c.data("perch")
    det, m, spec, b = selected_detector(c, "perch", X, meta)
    thr = c.res["thresholds"]["perch"]["final_threshold"]
    TG = c.A["temporal"]
    Xv, mv, sv = score_infer(c, det, "val")
    pod, bouts, hb, hours = gt_calls(c, "val")
    grid = []
    for sm, mn, gap in itertools.product(TG["grid"]["smooth_windows"], TG["grid"]["min_windows"], TG["grid"]["max_gap_windows"]):
        prm = AnomalyEventParams(thr, sm, mn, gap, TG["boundary_shrink_s"])
        ev = make_events(mv, sv, prm)
        grid.append({"smooth_windows": sm, "min_windows": mn, "max_gap_windows": gap, **temporal_eval(ev, bouts, hours)})
    best = max(g["f_overlap"] for g in grid)
    near = [g for g in grid if g["f_overlap"] >= best - TG["tie_tolerance"]]
    near.sort(key=lambda g: (g["smooth_windows"], g["max_gap_windows"], -g["min_windows"]))
    ch = near[0]
    prm = AnomalyEventParams(thr, ch["smooth_windows"], ch["min_windows"], ch["max_gap_windows"], TG["boundary_shrink_s"])
    res = {"grid": grid, "chosen": ch, "params": vars(prm), "splits": {}}
    np.save(c.out / "window_scores" / "perch_infer_val.npy", sv)
    all_rows = []
    for split in ("val", *EXPLORATORY):
        Xs, ms, ss = (Xv, mv, sv) if split == "val" else score_infer(c, det, split)
        if split != "val":
            np.save(c.out / "window_scores" / f"perch_infer_{split}.npy", ss)
        ev = make_events(ms, ss, prm)
        rows = annotate_events(c, ev, ms, ss, split, thr)
        all_rows += rows
        src = np.asarray([c.recs[r]["source_dataset"] for r in ms["recording_id"]])
        rid = np.asarray(ms["recording_id"])
        info = {"windows": int(len(ss)), "flagged_windows": int((ss >= thr).sum()), "events": len(rows),
                "flagged_duration_s": float(sum(r["duration_s"] for r in rows)),
                "events_by_source": dict(Counter(r["source_dataset"] for r in rows)),
                "events_overlapping_srkw_events": int(sum(r["overlaps_srkw_event"] for r in rows)),
                "events_overlapping_unfamiliar": int(sum(r["overlaps_unfamiliar_segment"] for r in rows)),
                "recording_anomaly_rate": {r[-28:]: float((ss[rid == r] >= thr).mean()) for r in sorted(set(rid))},
                "by_source": {sname: describe(ss[src == sname], thr) for sname in sorted(set(src))}}
        if split == "val":
            info["pod_cast_activity"] = temporal_eval(ev, bouts, hours)
            cov, ncalls = 0, 0
            for r, calls in hb.items():
                evr = [(e.start_s, e.end_s) for e in ev if e.recording_id == r]
                cov += sum(overlaps(x, evr) for x in calls)
                ncalls += len(calls)
            info["humpback_calls_overlapped"] = {"calls": ncalls, "overlapped": cov, "rate": cov / ncalls if ncalls else None,
                                                 "note": "descriptive; humpback gaps are unannotated, so events outside calls are not false alarms"}
        if split == "unlabeled":
            # temporal pattern: anomaly rate per MBARI recording (month/year), descriptive only
            info["mbari_by_recording_date"] = {c.recs[r]["recording_date"]: float((ss[rid == r] >= thr).mean()) for r in sorted(set(rid))}
        res["splits"][split] = info
    write_rows(c.out / "events" / "anomaly_events_dev.csv", all_rows)
    (c.out / "events" / "anomaly_events_dev.json").write_text(jdump({"detector": c.res["grid"]["selected"]["config"], "baseline": b,
                                                                      "threshold": thr, "params": vars(prm), "events": all_rows}), encoding="utf-8")
    c.res["temporal_dev"] = res
    print(jdump({k: v for k, v in res.items() if k != "grid"}))
    for g in sorted(grid, key=lambda g: -g["f_overlap"])[:6]:
        print(g)


# ----------------------------------------------------------------------------- stage: integration_dev

def podcast_condition_detector(c: Ctx, X, meta):
    """Selected detector family refitted on podcast_background: 'deviates from the classifier's training
    condition'. Threshold = p97.5 of its scores on val Pod.Cast negatives."""
    spec = dict(c.res["grid"]["selected"]["spec"])
    det, m = fit_detector(spec, "podcast_background", X, meta, c.A)
    E = eval_sets(meta, "val")
    sn = det.score(X[E["normal"]])
    return det, percentile_threshold(sn, 97.5)


def recording_condition(c: Ctx, det, thr, X, meta, splits):
    rid, sp = np.asarray(meta["recording_id"]), np.asarray(meta["split"])
    out = {}
    for r in sorted(set(rid[np.isin(sp, splits)])):
        mk = rid == r
        f = float((det.score(X[mk]) >= thr).mean())
        out[r] = {"frac_anomalous": f, "source": c.recs[r]["source_dataset"], "split": c.recs[r]["split"],
                  "out_of_condition": f > c.A["integration"]["out_of_condition_fraction"]}
    return out


def integration_eval(c: Ctx, split, recs_info, s_inf, meta_inf, thr_sel):
    """Event-level effect of candidate anomaly-aware rules on SRKW events (Phase 6 frozen events)."""
    ev = read_rows(c.root / c.E["output_dir"] / "events" / f"{split}_events.csv.gz")
    pod, bouts, hb, hours = gt_calls(c, split)
    rid_i = np.asarray(meta_inf["recording_id"])
    rows = []
    for e in ev:
        r = e["recording_id"]
        a, b = float(e["raw_start_s"]), float(e["raw_end_s"])
        ii = np.where((rid_i == r) & (meta_inf["start_s"] >= a - 1e-6) & (meta_inf["end_s"] <= b + 1e-6))[0]
        rows.append({**e, "anom_mean": float(s_inf[ii].mean()) if len(ii) else np.nan,
                     "anom_frac": float((s_inf[ii] >= thr_sel).mean()) if len(ii) else np.nan,
                     "out_of_condition": bool(recs_info.get(r, {}).get("out_of_condition", False))})

    def scored(keep):
        pred = defaultdict(list)
        for e, k in zip(rows, keep):
            if k:
                pred[e["recording_id"]].append((float(e["start_s"]), float(e["end_s"])))
        r_ = evaluate(pred, bouts, hours, 0.3)
        nt = [e for e, k in zip(rows, keep) if k and c.recs[e["recording_id"]]["source_dataset"] != "orcasound_podcast"]
        return {"precision": r_["precision"], "recall": r_["recall"], "f1": r_["f1"], "fp": r_["fp"], "fp_per_hour": r_["fp_per_hour"],
                "events_on_nontarget_recordings": len(nt), "tp": r_["tp"]}
    base = scored([True] * len(rows))
    rules = {"A_suppress_out_of_condition": [not e["out_of_condition"] for e in rows],
             "B_require_anomalous_vs_background": [not (e["anom_frac"] < 0.5) for e in rows]}
    res = {"baseline_phase6": base, "rules": {}, "events": len(rows),
           "flags": {"out_of_condition_events": int(sum(e["out_of_condition"] for e in rows)),
                     "not_anomalous_events": int(sum(e["anom_frac"] < 0.5 for e in rows))}}
    for k, keep in rules.items():
        sc = scored(keep)
        res["rules"][k] = {**sc, "delta_f1": sc["f1"] - base["f1"], "delta_recall": sc["recall"] - base["recall"],
                           "delta_precision": sc["precision"] - base["precision"], "suppressed": int(len(keep) - sum(keep))}
    return res, rows


def stage_integration_dev(c: Ctx):
    X, meta = c.data("perch")
    det_c, thr_c = podcast_condition_detector(c, X, meta)
    recs_info = recording_condition(c, det_c, thr_c, X, meta, ("val",))   # train recordings are inside the reference
    det, m, spec, b = selected_detector(c, "perch", X, meta)
    thr = c.res["thresholds"]["perch"]["final_threshold"]
    sv = np.load(c.out / "window_scores" / "perch_infer_val.npy")
    _, mv = infer_windows(c, "val")
    res, rows = integration_eval(c, "val", recs_info, sv, mv, thr)
    # five-state window output on val inference windows (classifier state kept untouched)
    st = phase6_window_states(c, "val")
    combined = []
    for i, w in enumerate(np.asarray(mv["window_id"])):
        cls = st[w]["state"]
        flag = bool(sv[i] >= thr)
        combined.append({"window_id": w, "recording_id": mv["recording_id"][i], "start_s": float(mv["start_s"][i]), "end_s": float(mv["end_s"][i]),
                         "classifier_state": cls, "p_srkw": st[w]["p_srkw"], "unfamiliarity": st[w]["unfamiliarity"], "anomaly_score": float(sv[i]),
                         "anomaly_flag": flag, "combined_state": "anomalous_activity" if (flag and cls != "known_positive") else cls})
    write_rows(c.out / "window_scores" / "val_combined_states.csv.gz", combined)
    src = {r: c.recs[r]["source_dataset"] for r in set(mv["recording_id"])}
    tab = defaultdict(Counter)
    for r in combined:
        tab[src[r["recording_id"]]][r["combined_state"]] += 1
    cross = defaultdict(Counter)
    for r in combined:
        cross[r["classifier_state"]]["anomalous" if r["anomaly_flag"] else "not_anomalous"] += 1
    D = c.A["integration"]["deploy_rule"]
    deploy = {k: (v["delta_recall"] >= -D["max_recall_drop"] and v["delta_f1"] >= D["min_f1_gain"]) for k, v in res["rules"].items()}
    c.res["integration_dev"] = {"condition_threshold": thr_c, "recording_condition": {k[-40:]: v for k, v in recs_info.items()},
                                "out_of_condition_recordings": {s: sum(v["out_of_condition"] for v in recs_info.values() if v["source"] == s)
                                                                for s in sorted({v["source"] for v in recs_info.values()})},
                                "recordings_by_source": dict(Counter(v["source"] for v in recs_info.values())),
                                "val_events": res, "combined_states_by_source": {k: dict(v) for k, v in tab.items()},
                                "classifier_state_x_anomaly": {k: dict(v) for k, v in cross.items()}, "deploy": deploy}
    print(jdump({k: v for k, v in c.res["integration_dev"].items() if k != "recording_condition"}))


# ----------------------------------------------------------------------------- stage: freeze

def stage_freeze(c: Ctx):
    g, th, tm, it = c.res["grid"], c.res["thresholds"], c.res["temporal_dev"], c.res["integration_dev"]
    cfg = {"detector": g["selected"]["spec"], "baseline": g["selected"]["baseline"], "threshold": th["perch"]["final_threshold"],
           "threshold_policy": th["perch"]["final"], "ast_detector": g["selected_ast"]["spec"], "ast_baseline": g["selected_ast"]["baseline"],
           "ast_threshold": th["ast"]["final_threshold"], "temporal": tm["params"], "condition_threshold": it["condition_threshold"],
           "out_of_condition_fraction": c.A["integration"]["out_of_condition_fraction"], "deploy": it["deploy"],
           "robust_trim_frac": c.A["robust_trim_frac"], "selected_on": "validation only (test unused)",
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    body = {k: v for k, v in cfg.items() if k != "frozen_at"}
    cfg["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    (c.rep / "frozen_anomaly_config.json").write_text(jdump(cfg), encoding="utf-8")
    c.res["frozen"] = cfg
    print(jdump(cfg))


# ----------------------------------------------------------------------------- stage: final_test

def spectrogram_panel(c: Ctx, items, path):
    import soundfile as sf
    from scipy.signal import spectrogram
    fig, axes = plt.subplots(len(items), 1, figsize=(10, 2.6 * len(items)))
    axes = np.atleast_1d(axes)
    for ax, it in zip(axes, items):
        r = c.recs[it["recording_id"]]
        with sf.SoundFile(str(c.root / r["file_path"])) as f:
            sr = f.samplerate
            a = max(0, int((it["start_s"] - 1) * sr))
            f.seek(a)
            x = f.read(int((it["end_s"] - it["start_s"] + 2) * sr), dtype="float32", always_2d=True)[:, 0]
        fr, t, S = spectrogram(x, sr, nperseg=1024, noverlap=768)
        keep = fr <= 12000
        ax.pcolormesh(t + a / sr, fr[keep] / 1000, 10 * np.log10(S[keep] + 1e-12), shading="auto", cmap="magma")
        ax.axvspan(it["start_s"], it["end_s"], color="cyan", alpha=0.12)
        for s_, e_ in it.get("hb_calls", []):
            ax.axvspan(s_, e_, ymin=0.95, ymax=1.0, color="lime")
        ax.set_ylabel("kHz")
        ax.set_title(it["title"], fontsize=8)
    axes[-1].set_xlabel("time in recording (s); cyan = SRKW event, green bar = annotated humpback call")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def stage_final_test(c: Ctx):
    fz = c.frozen()
    body = {k: v for k, v in fz.items() if k not in ("frozen_at", "sha256")}
    if hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest() != fz["sha256"]:
        raise RuntimeError("frozen anomaly config hash mismatch")
    guard = c.out / "events" / "anomaly_events_test.csv"
    if guard.exists():
        raise RuntimeError("test anomaly evaluation already ran (single-run policy); refusing to rerun")
    res = {"config_sha256": fz["sha256"]}
    # ---- window-level test metrics (train_5s windows with labels), Perch and AST
    for bb, spec_k, base_k, thr_k in (("perch", "detector", "baseline", "threshold"), ("ast", "ast_detector", "ast_baseline", "ast_threshold")):
        d = load_dev(c.root / c.cfg.get("models.embeddings_dir") / bb, ("train", "test"), allow_test=True)
        X, meta = d["layers"][c.layer(bb)], d["meta"]
        tr = np.asarray(meta["split"]) == "train"            # baselines see training rows only
        det, _ = fit_detector(dict(fz[spec_k]), fz[base_k], X[tr], {k: np.asarray(v)[tr] for k, v in meta.items()}, c.A)
        E = eval_sets(meta, "test")
        te = np.where(np.asarray(meta["split"]) == "test")[0]
        s = np.full(len(X), np.nan)
        s[te] = score_with(det, X, meta, te)
        thr = fz[thr_k]
        gid = np.asarray(meta["group_id"])
        anom = E["srkw"] | E["hb_call"]
        res[bb] = {**{k: v for k, v in metric_row(s, E).items() if not k.startswith("flag_")}, "at_frozen_threshold": binary_metrics(s[E["normal"]], s[anom], thr),
                   "flag_rates": {k: float((s[E[k]] >= thr).mean()) for k in ("normal", "srkw", "hb_call", "hb_gap", "vessel") if E[k].any()},
                   "fpr_by_group": {g: float((s[E["normal"] & (gid == g)] >= thr).mean()) for g in sorted(set(gid[E["normal"]]))},
                   "eval_sets": {k: int(v.sum()) for k, v in E.items() if k not in ("sperm", "mbari")},
                   "auroc_srkw_group_ci": group_bootstrap_auroc(s[E["normal"]], gid[E["normal"]], s[E["srkw"]], gid[E["srkw"]],
                                                                c.A["bootstrap"]["n"], c.A["bootstrap"]["seed"])}
        if bb == "perch":
            Xp, mp, sp_ = X, meta, s
    # ---- temporal anomaly events on test inference windows
    Xd, md = c.data("perch")
    det, _, _, _ = selected_detector(c, "perch", Xd, md)
    prm = AnomalyEventParams(**fz["temporal"])
    Xt, mt = infer_windows(c, "test")
    st = score_with(det, Xt, mt)
    np.save(c.out / "window_scores" / "perch_infer_test.npy", st)
    ev = make_events(mt, st, prm)
    rows = annotate_events(c, ev, mt, st, "test", fz["threshold"])
    pod, bouts, hb, hours = gt_calls(c, "test")
    res["temporal"] = {"events": len(rows), "events_by_source": dict(Counter(r["source_dataset"] for r in rows)),
                       "pod_cast_activity": temporal_eval(ev, bouts, hours), "flagged_windows": int((st >= fz["threshold"]).sum()),
                       "windows": int(len(st))}
    cov = ncalls = 0
    for r, calls in hb.items():
        evr = [(e.start_s, e.end_s) for e in ev if e.recording_id == r]
        cov += sum(overlaps(x, evr) for x in calls)
        ncalls += len(calls)
    res["temporal"]["humpback_calls_overlapped"] = {"calls": ncalls, "overlapped": cov, "rate": cov / ncalls if ncalls else None}
    # ---- integration on test (frozen rules)
    det_c, thr_c = podcast_condition_detector(c, Xd, md)
    if abs(thr_c - fz["condition_threshold"]) > 1e-9:
        raise RuntimeError("condition threshold changed since freeze")
    recs_info = recording_condition(c, det_c, thr_c, Xp, mp, ("test",))
    integ, ev_rows = integration_eval(c, "test", recs_info, st, mt, fz["threshold"])
    res["integration"] = {"recording_condition": {k[-40:]: v for k, v in recs_info.items()}, "events": integ,
                          "deployed_rules": [k for k, v in fz["deploy"].items() if v]}
    # ---- humpback false-alarm investigation (test SRKW events on humpback / vessel recordings)
    wst = phase6_window_states(c, "test")
    import joblib
    da = load_dev(c.root / c.cfg.get("models.embeddings_dir") / "ast", ("test",), allow_test=True)
    am = joblib.load(c.root / "outputs/models/phase4b/ast_srkw_selected.joblib")["model"]
    pa = am.predict_proba(da["layers"][c.layer("ast")])
    from oceansentinel.train.data import read_meta_only
    ma = read_meta_only(c.root / c.cfg.get("models.embeddings_dir") / "ast" / "test.h5")   # same row order, with times
    if len(ma["recording_id"]) != len(pa):
        raise RuntimeError("AST test metadata / embedding length mismatch")
    det_pod = det_c
    rid_t = np.asarray(mt["recording_id"])
    s_pod = det_pod.score(Xt)
    hb_rows = []
    for e in ev_rows:
        src = c.recs[e["recording_id"]]["source_dataset"]
        if src == "orcasound_podcast":
            continue
        a, b = float(e["raw_start_s"]), float(e["raw_end_s"])
        ii = np.where((rid_t == e["recording_id"]) & (mt["start_s"] >= a - 1e-6) & (mt["end_s"] <= b + 1e-6))[0]
        calls = hb.get(e["recording_id"], [])
        ov_calls = [x for x in calls if min(x[1], b) - max(x[0], a) > 0]
        aa = np.where((np.asarray(ma["recording_id"]) == e["recording_id"]) & (np.asarray(ma["end_s"]) > a) & (np.asarray(ma["start_s"]) < b))[0]
        hb_rows.append({"recording_id": e["recording_id"], "source": src, "start_s": float(e["start_s"]), "end_s": float(e["end_s"]),
                        "n_windows": len(ii), "p_srkw_mean": float(e["p_mean"]), "p_srkw_max": float(e["p_max"]),
                        "unfamiliarity_mean": float(e["unf_mean"]), "unfamiliarity_max": float(e["unf_max"]),
                        "overlaps_unfamiliar": e["overlaps_unfamiliar"], "anomaly_selected_mean": float(st[ii].mean()),
                        "anomaly_vs_podcast_bg_mean": float(s_pod[ii].mean()), "out_of_condition_recording": e["out_of_condition"],
                        "overlapping_humpback_calls": len(ov_calls), "ast_windows": len(aa),
                        "ast_p_srkw_max": float(pa[aa].max()) if len(aa) else None})
    hb_ev = [r for r in hb_rows if r["source"] == "orcasound_humpback"]
    # all test humpback inference windows: where do known_positive states fall relative to annotated calls?
    hb_rec = [r for r in hb]
    kp_in_call = kp_total = 0
    for i in np.where(np.isin(rid_t, hb_rec))[0]:
        w = mt["window_id"][i]
        if wst[w]["state"] == "known_positive":
            kp_total += 1
            kp_in_call += overlaps((mt["start_s"][i], mt["end_s"][i]), hb[rid_t[i]])
    gaps = [b_["start_s"] for b_ in hb_ev]
    res["humpback_investigation"] = {
        "events": hb_rows, "n_humpback_events": len(hb_ev), "n_vessel_events": len(hb_rows) - len(hb_ev),
        "humpback_events_overlapping_annotated_calls": int(sum(r["overlapping_humpback_calls"] > 0 for r in hb_ev)),
        "humpback_events_out_of_condition_flag": int(sum(r["out_of_condition_recording"] for r in hb_ev)),
        "humpback_events_overlapping_unfamiliar": int(sum(str(r["overlaps_unfamiliar"]) == "True" for r in hb_ev)),
        "humpback_events_ast_positive": int(sum((r["ast_p_srkw_max"] or 0) >= 0.5 for r in hb_ev)),
        "known_positive_windows_humpback_recordings": kp_total, "known_positive_windows_overlapping_annotated_calls": kp_in_call,
        "event_start_times_s": sorted(gaps),
        "anomaly_vs_podcast_bg_median_events": float(np.median([r["anomaly_vs_podcast_bg_mean"] for r in hb_ev])) if hb_ev else None,
        "anomaly_vs_podcast_bg_median_pod_cast_events": float(np.median([float(np.mean(s_pod[np.where((rid_t == e["recording_id"]) & (mt["start_s"] >= float(e["raw_start_s"]) - 1e-6) & (mt["end_s"] <= float(e["raw_end_s"]) + 1e-6))[0]]))
                                                                         for e in ev_rows if c.recs[e["recording_id"]]["source_dataset"] == "orcasound_podcast"]))}
    # spectrograms: two humpback events overlapping calls (if any), one not, plus one vessel event
    pick = sorted(hb_ev, key=lambda r: -r["overlapping_humpback_calls"])[:2] + [r for r in hb_ev if r["overlapping_humpback_calls"] == 0][:1] + \
        [r for r in hb_rows if r["source"] == "orcasound_vessels"][:1]
    items = [{**r, "hb_calls": [x for x in hb.get(r["recording_id"], []) if x[1] > r["start_s"] - 1 and x[0] < r["end_s"] + 1],
              "title": f"{r['source']} {r['recording_id'][-30:]} {r['start_s']:.1f}-{r['end_s']:.1f}s  p={r['p_srkw_mean']:.2f}  unf={r['unfamiliarity_mean']:.2f}  "
                       f"anom(pod bg)={r['anomaly_vs_podcast_bg_mean']:.3f}  calls={r['overlapping_humpback_calls']}"} for r in pick]
    if items:
        spectrogram_panel(c, items, c.out / "figures" / "humpback_false_alarm_spectrograms.png")
    # timeline of the humpback test recording
    for r in hb_rec:
        ii = np.where(rid_t == r)[0]
        ii = ii[np.argsort(mt["start_s"][ii])]
        p = np.array([float(wst[w]["p_srkw"]) for w in mt["window_id"][ii]])
        fig, ax = plt.subplots(3, 1, figsize=(16, 7), sharex=True)
        ax[0].plot(mt["start_s"][ii] + 2.5, p, lw=0.6)
        ax[0].set_ylabel("p(SRKW)")
        ax[1].plot(mt["start_s"][ii] + 2.5, s_pod[ii], lw=0.6, label="vs podcast background")
        ax[1].plot(mt["start_s"][ii] + 2.5, st[ii], lw=0.6, label="selected detector")
        ax[1].axhline(fz["threshold"], color="k", ls="--", lw=0.8)
        ax[1].legend(fontsize=7)
        ax[1].set_ylabel("anomaly")
        for s_, e_ in hb[r]:
            ax[2].axvspan(s_, e_, ymin=0.55, ymax=0.95, color="green")
        for e in ev_rows:
            if e["recording_id"] == r:
                ax[2].axvspan(float(e["start_s"]), float(e["end_s"]), ymin=0.05, ymax=0.45, color="red")
        ax[2].set_yticks([0.25, 0.75], ["SRKW events", "humpback calls"])
        ax[2].set_xlabel("time (s)")
        fig.suptitle(f"Test humpback recording {r[-40:]}: classifier, anomaly scores, annotations", fontsize=9)
        fig.tight_layout()
        fig.savefig(c.out / "figures" / "humpback_test_timeline.png", dpi=110)
        plt.close(fig)
    write_rows(c.out / "events" / "anomaly_events_test.csv", rows)
    (c.out / "events" / "anomaly_events_test.json").write_text(jdump({"config_sha256": fz["sha256"], "events": rows}), encoding="utf-8")
    c.res["final_test"] = res
    print(jdump({k: v for k, v in res.items() if k != "humpback_investigation"}))
    print(jdump({k: v for k, v in res["humpback_investigation"].items() if k != "events"}))


# ----------------------------------------------------------------------------- stage: figures

def stage_figures(c: Ctx):
    import csv as _csv
    rows = list(_csv.DictReader((c.rep / "experiment_comparison.csv").open(encoding="utf-8")))
    fams = ["knn", "mahalanobis", "pca_recon", "iforest", "autoencoder", "ensemble"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for ax, bb in zip(axes, c.A["backbones"]):
        for k, b in enumerate(c.A["baselines"]):
            vals = []
            for f in fams:
                v = [float(r["primary"]) for r in rows if r["backbone"] == bb and r["baseline"] == b and r["family"] == f and r["primary"] not in ("", "None")]
                vals.append(max(v) if v else np.nan)
            ax.bar(np.arange(len(fams)) + (k - 2) * 0.16, vals, 0.16, label=b)
        ax.set_xticks(range(len(fams)), fams)
        ax.set_title(f"{bb}: best primary metric per family and baseline (val)")
        ax.set_ylim(0.4, 1.0)
        ax.axhline(0.5, color="grey", lw=0.6)
    axes[0].set_ylabel("mean AUROC (SRKW vs background, humpback call vs gap)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(c.out / "figures" / "method_baseline_comparison.png", dpi=110)
    plt.close(fig)
    if "synthetic" in c.res:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
        for ax, bb in zip(axes, c.A["backbones"]):
            r = c.res["synthetic"].get(bb)
            if not r:
                continue
            for sig in ("upsweep", "whistle", "clicks", "vessel"):
                snrs = [-10, 0, 5, 10, 20]
                ax.plot(snrs, [r["by_spec"][f"background|inject:{sig}@{s}"]["flag_rate"] for s in snrs], marker="o", label=f"inject {sig}")
            for nz in ("white", "vessel"):
                snrs = [0, 5, 10, 20]
                ax.plot(snrs, [r["by_spec"][f"background|noise:{nz}@{s}"]["flag_rate"] for s in snrs], ls="--", marker="x", label=f"background + {nz} noise")
            ax.axhline(r["by_spec"]["background|clean"]["flag_rate"], color="k", lw=0.8, label="clean background")
            ax.set_xlabel("signal-to-background SNR (injections) / background-to-noise SNR (noise) [dB]")
            ax.set_title(f"{bb}: flag rate at the frozen threshold (synthetic, val carriers)")
            ax.legend(fontsize=7)
        axes[0].set_ylabel("fraction flagged anomalous")
        fig.tight_layout()
        fig.savefig(c.out / "figures" / "synthetic_detection.png", dpi=110)
        plt.close(fig)


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--stage", action="append", default=[])
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase7")
    c = Ctx(cfg)
    for st in args.stage or STAGES:
        t0 = time.perf_counter()
        with ExperimentRun(cfg, f"p7_{st}", tags={"phase": "7", "stage": st}) as run:
            globals()[f"stage_{st}"](c)
            c.res.setdefault("timings_s", {})[st] = round(time.perf_counter() - t0, 1)
            c.save()
            run.log_params({"stage": st, "config": "configs/anomaly.yaml"})
            run.log_artifact(c.path, "results")
        print(f"stage {st}: {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
