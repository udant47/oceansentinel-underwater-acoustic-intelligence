"""Phase 5: confidence, unknown detection and open-set evaluation for the Phase 4B Perch SRKW detector.

Stages:
  develop     fit on train, select method/thresholds on val, confounds, exploratory scores (no test access)
  final_test  apply the frozen configuration once to the test split (explicit, separate stage)
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from _common import base_parser, init  # noqa: E402

from oceansentinel.embed.analysis import load as raw_load  # noqa: E402
from oceansentinel.train import baselines as B  # noqa: E402
from oceansentinel.train import optimize as O  # noqa: E402
from oceansentinel.train.confound import score_variance_by_recording  # noqa: E402
from oceansentinel.train.data import load_dev  # noqa: E402
from oceansentinel.train.eligibility import window_statuses  # noqa: E402
from oceansentinel.openset import scores as S  # noqa: E402
from oceansentinel.openset.policy import (STATES, RejectionPolicy, low_confidence_halfwidth,  # noqa: E402
                                          unfamiliar_threshold_from_known)
from oceansentinel.utils.tracking import ExperimentRun  # noqa: E402

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml", "configs/training.yaml",
           "configs/phase4b.yaml", "configs/openset.yaml"]


def select_rows(d, mask):
    return d["layers"]["embedding" if "embedding" in d["layers"] else next(iter(d["layers"]))][mask]


class Ctx:
    def __init__(self, cfg, allow_test=False):
        self.cfg = cfg
        self.Z, self.M, self.T, self.P = cfg.get("openset"), cfg.get("models"), cfg.get("training"), cfg.get("preprocess")
        self.rep = cfg.root / self.Z["reports_dir"]
        (self.rep / "figures").mkdir(parents=True, exist_ok=True)
        (cfg.root / self.Z["model_dir"]).mkdir(parents=True, exist_ok=True)
        self.recs = {r["recording_id"]: r for r in csv.DictReader((cfg.root / "data/manifests/recordings.csv").open(encoding="utf-8"))}
        self.days = {k: v["recording_date"] for k, v in self.recs.items()}
        self.emb = {bb: cfg.root / self.M["embeddings_dir"] / bb for bb in ("perch", "ast")}
        with gzip.open(cfg.root / self.P["output_dir"] / "windows" / "train_5s.csv.gz", "rt", encoding="utf-8") as fh:
            self.man5 = {r["window_id"]: r for r in csv.DictReader(fh)}
        self.path = self.rep / "phase5_results.json"
        self.res = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self):
        self.path.write_text(json.dumps(self.res, indent=1, default=str), encoding="utf-8")


def known_and_unknown(d, tcfg_srkw, tcfg_cs, days, layer):
    """Known = Pod.Cast windows eligible for SRKW detection (positive/negative); unknown = humpback confirmed calls."""
    m = d["meta"]
    st, _ = window_statuses(m, "srkw_detection", tcfg_srkw)
    known = np.isin(st, ["positive", "negative"])
    yk = (st == "positive").astype(int)
    cs, lab = window_statuses(m, "call_species", tcfg_cs)
    hb = (cs == "positive") & (lab == "baleen_whale")
    return known, yk, hb


def classifier(c: Ctx, dtrain):
    """Phase 4B selected Perch model (refit identically) + temperature fitted on train OOF predictions."""
    sel = joblib.load(c.cfg.root / "outputs/models/phase4b/perch_srkw_selected.joblib")
    D = O.srkw_data(dtrain, "embedding", c.T["tasks"]["srkw_detection"], c.days)
    tr = D.subset((D.split == "train") & ~D.partial)
    r = O.cv_eval(tr, sel["spec"], [1337], keep_oof=True)
    ok = np.isfinite(r["_oof"])
    cal = O.Calibrator("temperature").fit(r["_oof"][ok], tr.y[ok])
    model = sel["model"]
    p_tr_oof = cal.transform(r["_oof"][ok])
    return model, cal, tr, p_tr_oof, tr.y[ok]


def method_grid(Zc):
    grid = [("max_probability", {}), ("energy_binary", {})]
    for dims in Zc["methods"]["mahalanobis"]["pca_dims"]:
        grid.append(("mahalanobis", {"pca_dims": dims, "covariance": "ledoit_wolf"}))
    grid.append(("mahalanobis", {"pca_dims": None, "covariance": "ledoit_wolf"}))
    for k in Zc["methods"]["knn"]["k"]:
        grid.append(("knn", {"k": k, "metric": "cosine"}))
    return grid


def make_scorer(name, params, Xtr, ytr, model, cal):
    if name == "max_probability":
        return lambda X: S.max_probability_score(cal.transform(model.predict_proba(X)))
    if name == "energy_binary":
        return lambda X: S.energy_binary_score(model.logit(X) / cal.t)
    if name == "mahalanobis":
        mh = S.Mahalanobis(params["pca_dims"], params["covariance"]).fit(Xtr, ytr)
        f = lambda X: mh.score(X)  # noqa: E731
        f.meta = {"shrinkage": mh.shrinkage_, "condition_number": mh.condition_number_}
        return f
    if name == "knn":
        kn = S.KNNDistance(params["k"], params["metric"]).fit(Xtr)
        return lambda X: kn.score(X)
    raise KeyError(name)


def plot_dist(scores: dict, thr, path, title):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    allv = np.concatenate([v for v in scores.values() if len(v)])
    bins = np.linspace(np.percentile(allv, 0.5), np.percentile(allv, 99.5), 50)
    for k, v in scores.items():
        if len(v):
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.4, label=f"{k} (n={len(v)})")
    ax.axvline(thr, color="k", ls="--", lw=0.8, label="unfamiliar threshold")
    ax.set_title(title, fontsize=9), ax.legend(fontsize=6), ax.set_xlabel("unknown score (higher = less familiar)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def stage_develop(c: Ctx):
    Zc = c.Z
    tcs, tcc = c.T["tasks"]["srkw_detection"], c.T["tasks"]["call_species"]
    d = load_dev(c.emb["perch"])                             # train + val only
    m = d["meta"]
    X = d["layers"]["embedding"]
    known, yk, hb = known_and_unknown(d, tcs, tcc, c.days, "embedding")
    sp = m["split"]
    model, cal, tr, p_tr_oof, y_tr_oof = classifier(c, d)
    Xtr, ytr = tr.X, tr.y
    kv, uv = known & (sp == "val"), hb & (sp == "val")
    # chain-matched humpback val (same window ids, embedded through 20 kHz)
    cm = raw_load(c.cfg.root / Zc["chain_matched_dir"] / "perch", ("val",))
    cm_ids = {w: i for i, w in enumerate(cm["meta"]["window_id"])}
    uv_ids = m["window_id"][uv]
    Xcm_v = cm["layers"]["embedding"][[cm_ids[w] for w in uv_ids]]
    # exploratory sets
    ex = raw_load(c.emb["perch"], ("unknown_eval", "unlabeled"))
    sperm = ex["meta"]["split"] == "unknown_eval"
    mbari = ex["meta"]["split"] == "unlabeled"
    vessel_v = (m["label_status"] == "weak") & (sp == "val")
    hb_unann_v = (m["source_dataset"] == "orcasound_humpback") & (m["label_status"] == "unannotated") & (sp == "val")
    out = {"counts": {"train_known": int(len(ytr)), "train_known_groups": int(len(np.unique(tr.groups))),
                      "val_known": int(kv.sum()), "val_known_groups": int(len(np.unique(m["group_id"][kv]))),
                      "val_unknown_humpback_calls": int(uv.sum()),
                      "val_unknown_groups": int(len(np.unique(m["group_id"][uv]))),
                      "exploratory": {"sperm_windows": int(sperm.sum()), "mbari_windows": int(mbari.sum()),
                                      "vessel_val_windows": int(vessel_v.sum()), "humpback_unannotated_val": int(hb_unann_v.sum())}},
           "temperature": cal.t, "methods": {}}
    # --- method comparison on val ---
    best = None
    for name, params in method_grid(Zc):
        t0 = time.perf_counter()
        f = make_scorer(name, params, Xtr, ytr, model, cal)
        sk, su, sc = f(X[kv]), f(X[uv]), f(Xcm_v)
        thr = unfamiliar_threshold_from_known(sk, Zc["known_acceptance_target"])
        r = {"params": params, "val_original_chain": S.openset_metrics(sk, su, thr),
             "val_chain_matched": S.openset_metrics(sk, sc, thr), "seconds": round(time.perf_counter() - t0, 2)}
        if hasattr(f, "meta"):
            r["fit_meta"] = f.meta
        r["mean_auroc"] = float(np.mean([r["val_original_chain"]["auroc"], r["val_chain_matched"]["auroc"]]))
        key = f"{name}" + "".join(f"_{k}{v}" for k, v in params.items())
        out["methods"][key] = r
        simple = {"max_probability": 0, "energy_binary": 0, "knn": 1, "mahalanobis": 2}[name]
        if best is None or r["mean_auroc"] > best[0] + 0.01 or (abs(r["mean_auroc"] - best[0]) <= 0.01 and simple < best[3]):
            best = (r["mean_auroc"], key, (name, params), simple)
        print(key, "AUROC orig %.3f chain %.3f" % (r["val_original_chain"]["auroc"], r["val_chain_matched"]["auroc"]),
              "unk recall@thr %.3f / %.3f" % (r["val_original_chain"]["unknown_recall"], r["val_chain_matched"]["unknown_recall"]))
    name, params = best[2]
    out["selected_method"] = {"key": best[1], "name": name, "params": params,
                              "rule": "highest mean val AUROC over original and chain-matched humpback; within 0.01 "
                                      "the simpler method (probability < kNN < Mahalanobis)"}
    f = make_scorer(name, params, Xtr, ytr, model, cal)
    sk = f(X[kv])
    thr_u = unfamiliar_threshold_from_known(sk, Zc["known_acceptance_target"])
    w = low_confidence_halfwidth(p_tr_oof, y_tr_oof, Zc["low_confidence_error_coverage"])
    pol = RejectionPolicy(thr_u, w)
    joblib.dump({"policy": pol, "method": (name, params), "temperature": cal.t},
                c.cfg.root / Zc["model_dir"] / "openset_policy.joblib")
    out["policy"] = pol.to_dict()
    out["policy_threshold_sources"] = {"unfamiliar": "95th percentile of selected score on known val windows",
                                       "low_confidence": "half-width covering 50 % of train OOF errors (calibrated)"}
    # threshold stability: known-val bootstrap over groups of the 95th percentile
    gk = m["group_id"][kv]
    out["unfamiliar_threshold_group_bootstrap"] = B.group_bootstrap(lambda i: float(np.quantile(sk[i], 0.95)), gk,
                                                                    Zc["bootstrap"]["n"], Zc["bootstrap"]["seed"])
    # --- policy on val ---
    p_kv = cal.transform(model.predict_proba(X[kv]))
    states = {"known_val_srkw": pol.assign(p_kv[yk[kv] == 1], sk[yk[kv] == 1]),
              "known_val_no_call": pol.assign(p_kv[yk[kv] == 0], sk[yk[kv] == 0]),
              "humpback_val_original": pol.assign(cal.transform(model.predict_proba(X[uv])), f(X[uv])),
              "humpback_val_chain_matched": pol.assign(cal.transform(model.predict_proba(Xcm_v)), f(Xcm_v)),
              "sperm_exploratory": pol.assign(cal.transform(model.predict_proba(ex["layers"]["embedding"][sperm])),
                                              f(ex["layers"]["embedding"][sperm])),
              "mbari_exploratory": pol.assign(cal.transform(model.predict_proba(ex["layers"]["embedding"][mbari])),
                                              f(ex["layers"]["embedding"][mbari])),
              "vessel_val_exploratory": pol.assign(cal.transform(model.predict_proba(X[vessel_v])), f(X[vessel_v]))}
    out["val_policy_states"] = {k: {s: int((v == s).sum()) for s in STATES} for k, v in states.items()}
    acc = pol.assign(p_kv, sk)
    keep = np.isin(acc, ["known_positive", "known_negative"])
    out["val_known_classification_all"] = O.point_metrics(yk[kv], p_kv, 0.5)
    out["val_known_classification_accepted_only"] = O.point_metrics(yk[kv][keep], p_kv[keep], 0.5)
    out["val_known_coverage"] = float(keep.mean())
    # --- calibration on known val; probabilities on unknowns ---
    raw = model.predict_proba(X[kv])
    out["calibration_known_val"] = {"raw": {"brier": float(np.mean((raw - yk[kv]) ** 2)), "ece": B.ece(raw, yk[kv])},
                                    "temperature": {"brier": float(np.mean((p_kv - yk[kv]) ** 2)), "ece": B.ece(p_kv, yk[kv])}}
    p_hb = cal.transform(model.predict_proba(X[uv]))
    out["srkw_probability_on_unknowns"] = {
        "humpback_val_original": {"mean_p_srkw": float(p_hb.mean()), "frac_p>=0.5": float((p_hb >= 0.5).mean()),
                                  "frac_confident(|p-0.5|>0.4)": float((np.abs(p_hb - 0.5) > 0.4).mean())},
        "note": "probabilities calibrated on known Pod.Cast data say nothing about calibration on unknown classes"}
    # --- confounds (known val) ---
    rms = np.array([float(c.man5[w]["rms_dbfs"]) for w in m["window_id"][kv]])
    day = np.array([c.days[r] for r in m["recording_id"][kv]], dtype=object)
    out["confounds"] = {
        "score_variance_explained_by_recording_known_val": score_variance_by_recording(sk, yk[kv], m["recording_id"][kv]),
        "spearman_score_vs_rms_dbfs_known_val": float(_spearman(sk, rms)),
        "mean_score_by_day_known_val": {str(dd): float(sk[day == dd].mean()) for dd in np.unique(day)},
        "frac_flagged_by_day_known_val": {str(dd): float((sk[day == dd] >= thr_u).mean()) for dd in np.unique(day)},
        "train_vs_val_known_mean_score": {"train_insample": float(f(Xtr).mean()), "val": float(sk.mean())},
        "chain_effect": {"auroc_original": out["methods"][best[1]]["val_original_chain"]["auroc"],
                         "auroc_chain_matched": out["methods"][best[1]]["val_chain_matched"]["auroc"]},
    }
    # --- AST challenger (val, original chain only; no AST chain-matched embeddings) ---
    da = load_dev(c.emb["ast"])
    ka, yka, ha = known_and_unknown(da, tcs, tcc, c.days, "pooler")
    Xa = da["layers"]["pooler"]
    spa = da["meta"]["split"]
    Da = O.srkw_data(da, "pooler", tcs, c.days)
    tra = Da.subset((Da.split == "train") & ~Da.partial)
    ast_res = {}
    for nm, prm in (("knn", {"k": 10, "metric": "cosine"}), ("mahalanobis", {"pca_dims": 32, "covariance": "ledoit_wolf"})):
        sc_ = (S.KNNDistance(10).fit(tra.X) if nm == "knn" else S.Mahalanobis(32).fit(tra.X, tra.y))
        a_k, a_u = sc_.score(Xa[ka & (spa == "val")]), sc_.score(Xa[ha & (spa == "val")])
        ast_res[nm] = S.openset_metrics(a_k, a_u, unfamiliar_threshold_from_known(a_k, Zc["known_acceptance_target"]))
    out["ast_challenger_val_original_chain"] = ast_res
    # --- figures ---
    sel_scores = {"known val SRKW": sk[yk[kv] == 1], "known val no-call": sk[yk[kv] == 0],
                  "humpback val (44.1 kHz chain)": f(X[uv]), "humpback val (20 kHz chain)": f(Xcm_v),
                  "sperm (exploratory)": f(ex["layers"]["embedding"][sperm]),
                  "MBARI (exploratory)": f(ex["layers"]["embedding"][mbari]),
                  "vessel val (exploratory)": f(X[vessel_v])}
    out["score_summary"] = {k: {"median": float(np.median(v)), "frac_flagged": float((v >= thr_u).mean())}
                            for k, v in sel_scores.items()}
    plot_dist(sel_scores, thr_u, c.rep / "figures" / "score_distributions_val.png",
              f"Perch {best[1]}: unknown scores (fitted on train Pod.Cast only)")
    _roc_pr(sk, {"44.1 kHz chain": f(X[uv]), "20 kHz chain": f(Xcm_v)}, c.rep / "figures" / "roc_pr_val.png")
    _thr_sens(sk, {"humpback 44.1": f(X[uv]), "humpback 20 kHz": f(Xcm_v)}, thr_u, c.rep / "figures" / "threshold_sensitivity_val.png")
    c.res["develop"] = out


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def _roc_pr(sk, unk: dict, path):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for lab, su in unk.items():
        y = np.r_[np.zeros(len(sk)), np.ones(len(su))]
        s = np.r_[sk, su]
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        ax[0].plot(fpr, tpr, label=lab)
        ax[1].plot(r, p, label=lab)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[0].set_title("ROC (unknown = positive)"), ax[1].set_title("PR (unknown = positive)")
    for a in ax:
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _thr_sens(sk, unk: dict, thr, path):
    ts = np.quantile(sk, np.linspace(0.5, 0.995, 40))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(ts, [(sk < t).mean() for t in ts], label="known acceptance")
    for lab, su in unk.items():
        ax.plot(ts, [(su >= t).mean() for t in ts], label=f"unknown recall ({lab})")
    ax.axvline(thr, color="k", ls="--", lw=0.8)
    ax.set_xlabel("unfamiliar threshold"), ax.legend(fontsize=7), ax.set_title("threshold sensitivity (val)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def stage_final_test(c: Ctx):
    """Single application of the frozen method/thresholds to the test split."""
    frozen = joblib.load(c.cfg.root / c.Z["model_dir"] / "openset_policy.joblib")
    pol, (name, params) = frozen["policy"], frozen["method"]
    tcs, tcc = c.T["tasks"]["srkw_detection"], c.T["tasks"]["call_species"]
    d = load_dev(c.emb["perch"])
    model, cal, tr, _, _ = classifier(c, d)
    f = make_scorer(name, params, tr.X, tr.y, model, cal)
    dt = load_dev(c.emb["perch"], ("test",), allow_test=True)           # explicit, final-only access
    m = dt["meta"]
    X = dt["layers"]["embedding"]
    known, yk, hb = known_and_unknown(dt, tcs, tcc, c.days, "embedding")
    cm = raw_load(c.cfg.root / c.Z["chain_matched_dir"] / "perch", ("test",))
    ids = {w: i for i, w in enumerate(cm["meta"]["window_id"])}
    Xcm = cm["layers"]["embedding"][[ids[w] for w in m["window_id"][hb]]]
    sk, su, sc = f(X[known]), f(X[hb]), f(Xcm)
    p_k = cal.transform(model.predict_proba(X[known]))
    st = pol.assign(p_k, sk)
    keep = np.isin(st, ["known_positive", "known_negative"])
    gk = m["group_id"][known]
    out = {"frozen": {"method": [name, params], "policy": pol.to_dict()},
           "counts": {"known": int(known.sum()), "known_groups": int(len(np.unique(gk))), "unknown": int(hb.sum()),
                      "unknown_groups": int(len(np.unique(m["group_id"][hb])))},
           "openset_original_chain": S.openset_metrics(sk, su, pol.unfamiliar_threshold),
           "openset_chain_matched": S.openset_metrics(sk, sc, pol.unfamiliar_threshold),
           "known_acceptance_group_ci": B.group_bootstrap(lambda i: float((sk[i] < pol.unfamiliar_threshold).mean()),
                                                          gk, c.Z["bootstrap"]["n"], c.Z["bootstrap"]["seed"]),
           "states": {"known_srkw": {s: int((st[yk[known] == 1] == s).sum()) for s in STATES},
                      "known_no_call": {s: int((st[yk[known] == 0] == s).sum()) for s in STATES},
                      "humpback_original": {s: int((pol.assign(cal.transform(model.predict_proba(X[hb])), su) == s).sum()) for s in STATES},
                      "humpback_chain_matched": {s: int((pol.assign(cal.transform(model.predict_proba(Xcm)), sc) == s).sum()) for s in STATES}},
           "known_classification_all": O.point_metrics(yk[known], p_k, 0.5),
           "known_classification_accepted": O.point_metrics(yk[known][keep], p_k[keep], 0.5),
           "known_coverage": float(keep.mean())}
    plot_dist({"known test SRKW": sk[yk[known] == 1], "known test no-call": sk[yk[known] == 0],
               "humpback test (44.1 kHz)": su, "humpback test (20 kHz chain)": sc}, pol.unfamiliar_threshold,
              c.rep / "figures" / "score_distributions_test.png", "Test (frozen method and threshold)")
    c.res["final_test"] = out
    print(json.dumps({k: out[k] for k in ("openset_original_chain", "openset_chain_matched", "known_coverage")}, indent=1))


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--stage", action="append", default=[])
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase5")
    c = Ctx(cfg)
    for st in args.stage or ["develop"]:
        with ExperimentRun(cfg, f"p5_{st}", tags={"phase": "5", "stage": st}) as run:
            globals()[f"stage_{st}"](c)
            c.save()
            run.log_params({"stage": st, "backbone": "perch", "protocol": "configs/openset.yaml",
                            "seed": cfg.get("openset.seed")})
            run.log_artifact(c.path, "results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
