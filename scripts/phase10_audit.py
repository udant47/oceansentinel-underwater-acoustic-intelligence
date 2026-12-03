"""Phase 10 audit (read-only): data/split integrity, metric reproduction, pipeline validation, performance, storage.

  .venv\\Scripts\\python scripts/phase10_audit.py --stage data|metrics|pipeline|perf|storage

Never modifies data, models, splits, labels or earlier outputs. Writes JSON evidence to
outputs/reports/phase10/ and temporary audio to outputs/phase10_tmp/ (removable).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "outputs/reports/phase10"
TMP = ROOT / "outputs/phase10_tmp"
SPLITS = ("train", "val", "test", "unknown_eval", "unlabeled")


def jdump(x):
    return json.dumps(x, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def save(name, obj):
    REP.mkdir(parents=True, exist_ok=True)
    (REP / f"{name}.json").write_text(jdump(obj), encoding="utf-8")
    print(jdump(obj)[:6000])


def rows(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- B: data and splits

def stage_data():
    import soundfile as sf
    from oceansentinel.train.data import read_meta_only
    recs = rows(ROOT / "data/manifests/recordings.csv")
    anns = rows(ROOT / "data/manifests/annotations.csv")
    splits_csv = rows(ROOT / "data/manifests/splits.csv")
    out = {"recordings": len(recs)}
    ids = [r["recording_id"] for r in recs]
    out["duplicate_recording_ids"] = [k for k, v in Counter(ids).items() if v > 1]
    missing, unreadable, mism, dur_bad, hashes_bad = [], [], [], [], []
    t0 = time.perf_counter()
    for r in recs:
        p = ROOT / r["file_path"]
        if not p.exists():
            missing.append(r["recording_id"])
            continue
        try:
            info = sf.info(str(p))
        except Exception as ex:  # noqa: BLE001
            unreadable.append((r["recording_id"], repr(ex)))
            continue
        d = info.frames / info.samplerate
        if int(r["sample_rate"]) != info.samplerate or int(r["channels"]) != info.channels:
            mism.append((r["recording_id"], r["sample_rate"], info.samplerate, r["channels"], info.channels))
        if not float(r["duration_seconds"]) > 0 or abs(d - float(r["duration_seconds"])) > 0.05:
            dur_bad.append((r["recording_id"], r["duration_seconds"], round(d, 3)))
        if r.get("size_bytes") and int(r["size_bytes"]) != p.stat().st_size:
            hashes_bad.append((r["recording_id"], "size"))
    out.update(missing_files=missing, unreadable=unreadable, sr_or_channel_mismatch=mism, duration_mismatch=dur_bad,
               size_mismatch=hashes_bad, header_check_seconds=round(time.perf_counter() - t0, 1))
    # full sha256 check (the manifest stores one)
    t0 = time.perf_counter()
    sha_bad = []
    for r in recs:
        if not r.get("sha256"):
            continue
        h = hashlib.sha256()
        with open(ROOT / r["file_path"], "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != r["sha256"]:
            sha_bad.append(r["recording_id"])
    out.update(sha256_checked=sum(1 for r in recs if r.get("sha256")), sha256_mismatch=sha_bad,
               sha256_seconds=round(time.perf_counter() - t0, 1))
    # per split
    by = defaultdict(lambda: {"recordings": 0, "hours": 0.0, "sources": Counter(), "groups": set(), "days": set(), "sites": set()})
    for r in recs:
        b = by[r["split"]]
        b["recordings"] += 1
        b["hours"] += float(r["duration_seconds"]) / 3600
        b["sources"][r["source_dataset"]] += 1
        b["groups"].add(r["group_id"])
        b["days"].add(r["recording_date"])
        b["sites"].add(r["site_id"])
    out["per_split"] = {s: {"recordings": v["recordings"], "hours": round(v["hours"], 3), "sources": dict(v["sources"]),
                            "groups": len(v["groups"]), "days": sorted(v["days"]), "sites": sorted(v["sites"])} for s, v in by.items()}
    gsplit = defaultdict(set)
    for r in recs:
        gsplit[r["group_id"]].add(r["split"])
    out["groups_in_multiple_splits"] = [g for g, s in gsplit.items() if len(s) > 1]
    sc = {r["recording_id"]: r for r in splits_csv}
    out["splits_csv_rows"] = len(splits_csv)
    out["splits_csv_disagreements"] = [r["recording_id"] for r in recs if r["recording_id"] in sc and sc[r["recording_id"]].get("split") not in (None, r["split"])]
    out["splits_csv_columns"] = list(splits_csv[0].keys()) if splits_csv else []
    # annotations
    rid = set(ids)
    kinds = Counter()
    bad_ref, bad_iv, out_of_range = [], [], []
    durs = {r["recording_id"]: float(r["duration_seconds"]) for r in recs}
    per_split_ann = defaultdict(Counter)
    split_of = {r["recording_id"]: r["split"] for r in recs}
    for a in anns:
        if a["recording_id"] not in rid:
            bad_ref.append(a["recording_id"])
            continue
        if not a["start_s"]:
            k = "recording_level_weak"
        elif a["exclusion_reason"]:
            k = "uncertain_or_excluded"
        else:
            k = "verified_event"
        kinds[k] += 1
        per_split_ann[split_of[a["recording_id"]]][f"{k}:{a['mapped_label'] or a['original_label'] or '-'}"] += 1
        if a["start_s"]:
            s, e = float(a["start_s"]), float(a["end_s"])
            if not (np.isfinite(s) and np.isfinite(e)) or e <= s or s < 0:
                bad_iv.append((a["recording_id"], s, e))
            elif e > durs[a["recording_id"]] + 0.5:
                out_of_range.append((a["recording_id"], s, e, durs[a["recording_id"]]))
    out.update(annotation_rows=len(anns), annotation_kinds=dict(kinds), annotations_unknown_recording=bad_ref,
               annotations_invalid_interval=bad_iv, annotations_beyond_duration=out_of_range,
               annotations_per_split={k: dict(v) for k, v in per_split_ann.items()},
               licences={f"{a} / {b}": n for (a, b), n in Counter((r["source_dataset"], r["license"]) for r in recs).items()})
    # windows: manifests and embedding stores keep the recording's split
    wleak = {}
    for name in ("train_5s", "infer_5s", "train_ast", "infer_ast"):
        bad = 0
        n = 0
        for w in rows(ROOT / f"data/processed/windows/{name}.csv.gz"):
            n += 1
            if split_of.get(w["recording_id"]) != w["split"]:
                bad += 1
        wleak[name] = {"windows": n, "split_differs_from_recording": bad}
    out["window_manifests"] = wleak
    stores = {}
    for bb, d in (("perch", "data/embeddings/perch"), ("ast", "data/embeddings/ast"), ("panns_cnn14", "data/embeddings/panns_cnn14"),
                  ("perch_infer", "data/embeddings/infer/perch")):
        for s in SPLITS:
            p = ROOT / d / f"{s}.h5"
            if not p.exists():
                continue
            m = read_meta_only(p)
            stores[f"{bb}:{s}"] = {"rows": int(m["_rows"]), "wrong_split": int(sum(split_of[r] != s for r in m["recording_id"])),
                                   "duplicate_window_ids": int(len(m["window_id"]) - len(set(m["window_id"])))}
    out["embedding_stores"] = stores
    # model-selection provenance: which splits did each selection step read? (from saved configs/results)
    fz6 = json.loads((ROOT / "outputs/reports/phase6/frozen_event_config.json").read_text())
    fz7 = json.loads((ROOT / "outputs/reports/phase7/frozen_anomaly_config.json").read_text())
    out["selection_provenance"] = {"phase6": fz6.get("selected_on"), "phase7": fz7.get("selected_on"),
                                   "phase4a_loader": "train.data.load_dev raises TestSetAccessError for 'test' unless allow_test=True"}
    import re
    allow = []
    for f in sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "src").rglob("*.py")):
        for i, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if re.search(r"allow_test\s*=\s*True", line):
                allow.append(f"{f.relative_to(ROOT).as_posix()}:{i}")
    out["allow_test_true_call_sites"] = allow
    save("data_integrity", out)


# ----------------------------------------------------------------------------- D: metrics

def stage_metrics():
    import joblib
    from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                                 roc_auc_score)
    from oceansentinel.events.matching import evaluate, merge_into_bouts
    from oceansentinel.train import optimize as O
    from oceansentinel.train.data import load_dev
    from oceansentinel.utils.config import load_config
    cfg = load_config(None, overrides=["configs/training.yaml"])
    tcfg = cfg.get("training")["tasks"]["srkw_detection"]
    recs = {r["recording_id"]: r for r in rows(ROOT / "data/manifests/recordings.csv")}
    days = {k: v["recording_date"] for k, v in recs.items()}
    sel = joblib.load(ROOT / "outputs/models/phase4b/perch_srkw_selected.joblib")
    pol = joblib.load(ROOT / "outputs/models/phase5/openset_policy.joblib")
    T = float(pol["temperature"])
    p4b = json.loads((ROOT / "outputs/reports/phase4b/phase4b_results.json").read_text())
    p5 = json.loads((ROOT / "outputs/reports/phase5/phase5_results.json").read_text())
    p6 = json.loads((ROOT / "outputs/reports/phase6/phase6_results.json").read_text())
    p7 = json.loads((ROOT / "outputs/reports/phase7/phase7_results.json").read_text())
    out = {}

    def ece(p, y, bins=10):
        e = np.linspace(0, 1, bins + 1)
        tot = 0.0
        for a, b in zip(e[:-1], e[1:]):
            m = (p >= a) & ((p < b) if b < 1 else (p <= b))
            if m.any():
                tot += m.mean() * abs(p[m].mean() - y[m].mean())
        return float(tot)

    def cls_metrics(p, y):
        yh = (p >= 0.5).astype(int)
        pr, rc, f, sup = precision_recall_fscore_support(y, yh, labels=[0, 1], zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
        return {"n": int(len(y)), "positives": int(y.sum()), "accuracy": float((yh == y).mean()), "macro_precision": float(pr.mean()),
                "macro_recall": float(rc.mean()), "macro_f1": float(f1_score(y, yh, average="macro")),
                "precision_srkw": float(pr[1]), "recall_srkw": float(rc[1]), "precision_not_srkw": float(pr[0]), "recall_not_srkw": float(rc[0]),
                "fpr": float(fp / (fp + tn)), "confusion_[tn,fp,fn,tp]": [int(tn), int(fp), int(fn), int(tp)],
                "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)), "ece_10bin": ece(p, y),
                "brier": float(np.mean((p - y) ** 2))}

    for split, src in (("val", p4b["final_val"]["perch"]["phase4b_selected"]["val"]), ("test", p5["final_test"]["known_classification_all"])):
        d = load_dev(ROOT / "data/embeddings/perch", (split,), allow_test=(split == "test"))
        D = O.srkw_data(d, "embedding", tcfg, days)
        D = D.subset(~D.partial)
        p = 1 / (1 + np.exp(-sel["model"].logit(D.X) / T))
        m = cls_metrics(p, D.y)
        out[f"classification_{split}"] = {"recomputed": m, "reported": {k: src.get(k) for k in ("pr_auc", "roc_auc", "macro_f1", "precision", "recall", "fpr", "ece", "brier")},
                                          "groups": int(len(set(D.groups))), "recordings": int(len(set(D.recording)))}
    # open-set test: humpback calls (unknown) vs known Pod.Cast windows; Phase 5 kNN-1 on train Pod.Cast
    from oceansentinel.events.predictions import FrozenPredictor
    pred = FrozenPredictor(ROOT, ROOT / "data/embeddings/perch", tcfg, days)
    d = load_dev(ROOT / "data/embeddings/perch", ("test",), allow_test=True)
    m = d["meta"]
    X = d["layers"]["embedding"]
    D = O.srkw_data(d, "embedding", tcfg, days)
    known_ids = set(D.ids[~D.partial])
    st = np.asarray(m["label_status"])
    unc = np.asarray(m["uncertain"]).astype(bool)
    known = np.array([w in known_ids for w in m["window_id"]])
    unknown = (np.asarray(m["source_dataset"]) == "orcasound_humpback") & (st == "positive") & ~unc
    u = pred.knn.score(X)
    thr = pred.policy.unfamiliar_threshold
    y = np.r_[np.zeros(known.sum()), np.ones(unknown.sum())]
    s = np.r_[u[known], u[unknown]]
    out["openset_test"] = {"recomputed": {"n_known": int(known.sum()), "n_unknown": int(unknown.sum()), "auroc": float(roc_auc_score(y, s)),
                                          "aupr_unknown": float(average_precision_score(y, s)), "threshold": thr,
                                          "unknown_recall": float((u[unknown] >= thr).mean()), "known_false_rejection": float((u[known] >= thr).mean())},
                           "reported": {k: p5["final_test"]["openset_original_chain"][k] for k in ("n_known", "n_unknown", "auroc", "aupr_unknown", "unknown_recall", "known_false_rejection")}}
    # events: recompute from saved events + annotations with the frozen matching rule
    fz6 = json.loads((ROOT / "outputs/reports/phase6/frozen_event_config.json").read_text())
    anns = defaultdict(list)
    for a in rows(ROOT / "data/manifests/annotations.csv"):
        if a["start_s"] and a["mapped_label"] == "toothed_whale" and not a["exclusion_reason"]:
            anns[a["recording_id"]].append((float(a["start_s"]), float(a["end_s"])))
    for split, rep in (("val", p6["grid"]["chosen"]), ("test", p6["final_test"])):
        hours, gt = {}, {}
        for rid, r in recs.items():
            if r["split"] == split and r["source_dataset"] == "orcasound_podcast" and r["annotation_scope"] == "srkw_call" and not r["exclusion_reason"]:
                hours[rid] = float(r["duration_seconds"]) / 3600
                gt[rid] = merge_into_bouts(sorted(anns[rid]), fz6["ground_truth"]["bout_gap_s"])
        pred_ev = defaultdict(list)
        for e in rows(ROOT / f"outputs/phase6/events/{split}_events.csv.gz"):
            pred_ev[e["recording_id"]].append((float(e["start_s"]), float(e["end_s"])))
        res = {}
        for t in ("0.1", "0.3", "0.5"):
            r_ = evaluate(pred_ev, gt, hours, float(t))
            res[t] = {k: r_[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1", "fp_per_hour", "mean_iou")}
        dur = [b - a for v in pred_ev.values() for a, b in v]
        out[f"events_{split}"] = {"recomputed": res, "reported": {t: {k: rep["bouts"][t][k] for k in ("tp", "fp", "fn", "precision", "recall", "f1", "fp_per_hour")} for t in ("0.1", "0.3", "0.5")},
                                  "hours": sum(hours.values()), "bouts": sum(len(v) for v in gt.values()),
                                  "event_duration_s": {"n": len(dur), "median": float(np.median(dur)) if dur else None, "max": float(max(dur)) if dur else None}}
    # anomaly: recompute primary AUROCs on val (saved dev scores) and the infer-score reproduction
    from sklearn.metrics import roc_auc_score as auc
    d = load_dev(ROOT / "data/embeddings/perch", ("train", "val", "unknown_eval", "unlabeled"))   # order used when the scores were saved
    m = d["meta"]
    sdev = np.load(ROOT / "outputs/phase7/window_scores/perch_dev_scores.npy")
    src, st, unc, sp = (np.asarray(m["source_dataset"]), np.asarray(m["label_status"]), np.asarray(m["uncertain"]).astype(bool), np.asarray(m["split"]))
    v = sp == "val"
    normal = v & (src == "orcasound_podcast") & (st == "negative") & ~unc
    srkw = v & (src == "orcasound_podcast") & (st == "positive")
    hbc = v & (src == "orcasound_humpback") & (st == "positive") & ~unc
    hbg = v & (src == "orcasound_humpback") & (st == "unannotated") & ~unc
    a1 = auc(np.r_[np.zeros(normal.sum()), np.ones(srkw.sum())], np.r_[sdev[normal], sdev[srkw]])
    a2 = auc(np.r_[np.zeros(hbg.sum()), np.ones(hbc.sum())], np.r_[sdev[hbg], sdev[hbc]])
    fz7 = json.loads((ROOT / "outputs/reports/phase7/frozen_anomaly_config.json").read_text())
    out["anomaly_val"] = {"recomputed": {"auroc_srkw": float(a1), "auroc_hb_within": float(a2), "primary": float((a1 + a2) / 2),
                                         "val_background_flag_rate": float((sdev[normal] >= fz7["threshold"]).mean())},
                          "reported": {k: p7["grid"]["selected"][k] for k in ("auroc_srkw", "auroc_hb_within", "primary")},
                          "note": "saved Phase 7 dev scores; the detector itself was re-fitted and its window scores reproduced to 1.5e-5 in Phase 8"}
    # test: re-fit the frozen detector on its training reference and score the labelled test windows
    from oceansentinel.anomaly.baseline import reference_mask
    from oceansentinel.anomaly.detectors import KNNAnomaly
    dtr = load_dev(ROOT / "data/embeddings/perch", ("train",))
    det = KNNAnomaly(**{k: v for k, v in fz7["detector"].items() if k != "family"}).fit(
        dtr["layers"]["embedding"][reference_mask(dtr["meta"], fz7["baseline"])])
    dt = load_dev(ROOT / "data/embeddings/perch", ("test",), allow_test=True)
    mt = dt["meta"]
    st_ = det.score(dt["layers"]["embedding"])
    src, st, unc = np.asarray(mt["source_dataset"]), np.asarray(mt["label_status"]), np.asarray(mt["uncertain"]).astype(bool)
    nt = (src == "orcasound_podcast") & (st == "negative") & ~unc
    sk = (src == "orcasound_podcast") & (st == "positive")
    hc = (src == "orcasound_humpback") & (st == "positive") & ~unc
    hg = (src == "orcasound_humpback") & (st == "unannotated") & ~unc
    b1 = auc(np.r_[np.zeros(nt.sum()), np.ones(sk.sum())], np.r_[st_[nt], st_[sk]])
    b2 = auc(np.r_[np.zeros(hg.sum()), np.ones(hc.sum())], np.r_[st_[hg], st_[hc]])
    out["anomaly_test"] = {"recomputed": {"auroc_srkw": float(b1), "auroc_hb_within": float(b2), "primary": float((b1 + b2) / 2),
                                          "background_fpr": float((st_[nt] >= fz7["threshold"]).mean())},
                           "reported": {**{k: p7["final_test"]["perch"][k] for k in ("auroc_srkw", "auroc_hb_within", "primary")},
                                        "background_fpr": p7["final_test"]["perch"]["at_frozen_threshold"]["fpr"]}}
    # XAI: recompute the audited medians from the stored per-window arrays
    ex = json.loads((ROOT / "outputs/phase8/examples.json").read_text())
    summ = json.loads((ROOT / "outputs/phase8/attributions/perch_summary.json").read_text())["examples"]
    pos = [e["example_id"] for e in ex if summ[e["example_id"]]["p_reproduced"] >= 0.5]
    lm = {e: dict(np.load(ROOT / f"outputs/phase8/attributions_localmean/{e}.npz")) for e in pos}
    occ = np.array([lm[e]["del_occ_local_mean"][2] for e in pos])
    rnd = np.array([np.mean([lm[e][f"del_random{q}"][2] for q in range(3)]) for e in pos])
    p8 = json.loads((ROOT / "outputs/reports/phase8/phase8_results.json").read_text())["audit"]["corrected_local_mean_deletion"]
    out["xai"] = {"recomputed": {"n_windows": len(pos), "recordings": len({e2['recording_id'] for e2 in ex if e2['example_id'] in pos}),
                                 "median_p_after_top12.5": float(np.median(occ)), "median_p_after_random12.5": float(np.median(rnd)),
                                 "mean_paired_drop": float(np.mean(rnd - occ))},
                  "reported": {"median_p_after_top12.5": p8["occ_local_mean_12.5pct_p_median"], "median_p_after_random12.5": p8["random_12.5pct_p_median"],
                               "mean_paired_drop": p8["occ_local_mean_12.5pct_drop_vs_random"]["mean"]}}
    save("metric_reproduction", out)


# ----------------------------------------------------------------------------- C: pipeline cases

def stage_pipeline():
    import soundfile as sf
    from oceansentinel.dashboard import data as D
    from oceansentinel.dashboard.audio import read_segment, validate_upload
    from oceansentinel.dashboard.paths import Paths
    from oceansentinel.dashboard.services import FrozenPipeline, TFBridge
    from oceansentinel.data.windows import window_starts
    from oceansentinel.preprocess.pipeline import PeakRSS
    P = Paths(ROOT)
    TMP.mkdir(parents=True, exist_ok=True)
    rec = D.load_recordings(P)
    ann = D.load_annotations(P)
    win = D.load_windows(P)
    ev = D.load_events(P, win, ann)
    br = TFBridge(P, timeout_s=3600)
    t0 = time.perf_counter()
    pipe = FrozenPipeline(P)
    out = {"pipeline_load_s": round(time.perf_counter() - t0, 2)}

    def run_case(r, name):
        t = time.perf_counter()
        f = TMP / f"{name}.npz"
        res = br.run("embed", ROOT / r["file_path"], f, channel_method=r["channel_method"], recording_id=r["recording_id"])
        t_embed = time.perf_counter() - t
        with np.load(f) as z:
            E, st = z["embeddings"], z["start_s"]
        t = time.perf_counter()
        w = pipe.windows(E, st, r["recording_id"])
        t_cls = time.perf_counter() - t
        t = time.perf_counter()
        e = pipe.events(w)
        t_seg = time.perf_counter() - t
        ref = win[win["recording_id"] == r["recording_id"]].sort_values("start_s")
        exp_n = len(window_starts(float(r["duration_seconds"]), 5.0, 1.0))
        stored_ev = ev[ev["recording_id"] == r["recording_id"]]
        cmp_ev = {}
        for k in ("srkw_event", "unfamiliar_segment", "anomaly_event"):
            a = e[e["event_type"] == k][["start_s", "end_s"]].round(3).values.tolist()
            b = stored_ev[stored_ev["event_type"] == k][["start_s", "end_s"]].round(3).values.tolist()
            cmp_ev[k] = {"recomputed": len(a), "stored": len(b), "identical_intervals": sorted(a) == sorted(b)}
        f.unlink()
        return {"recording_id": r["recording_id"], "split": r["split"], "duration_s": float(r["duration_seconds"]),
                "windows": int(len(E)), "expected_windows": exp_n, "embedding_dim": int(E.shape[1]),
                "stored_windows": int(len(ref)), "times_match": bool(len(ref) == len(w) and np.allclose(ref["start_s"].values, w["start_s"].values)),
                "max_abs_dp": float(np.abs(ref["p_srkw"].values - w["p_srkw"].values).max()) if len(ref) == len(w) else None,
                "max_abs_d_unfamiliarity": float(np.abs(ref["unfamiliarity"].values - w["unfamiliarity"].values).max()) if len(ref) == len(w) else None,
                "max_abs_d_anomaly": float(np.abs(ref["anomaly_score"].values - w["anomaly_score"].values).max()) if len(ref) == len(w) else None,
                "state_agreement": float((ref["state"].values == w["state"].values).mean()) if len(ref) == len(w) else None,
                "anomaly_flag_agreement": float((ref["anomaly_flag"].values == w["anomaly_flag"].values).mean()) if len(ref) == len(w) else None,
                "events": cmp_ev, "embed_s": round(t_embed, 1), "worker_reported_s": res["seconds"],
                "classify_openset_anomaly_s": round(t_cls, 3), "segmentation_s": round(t_seg, 3)}

    val = rec[(rec["split"] == "val") & (rec["source_dataset"] == "orcasound_podcast")]
    srkw_ev = ev[(ev["event_type"] == "srkw_event") & (ev["split"] == "val")]["recording_id"].value_counts()
    cases = {"case1_normal_val": val.iloc[0], "case2_with_events": rec.set_index("recording_id").loc[srkw_ev.index[0]].reset_index().iloc[0] if False else None}
    r2 = rec[rec["recording_id"] == srkw_ev.index[0]].iloc[0]
    unf = win.groupby("recording_id")["state"].apply(lambda s: (s == "potentially_unfamiliar").mean())
    r3 = rec[(rec["recording_id"] == unf[[i for i in unf.index if rec.set_index('recording_id').loc[i, 'split'] == 'val']].idxmax())].iloc[0]
    an = win.groupby("recording_id")["anomaly_flag"].mean()
    r4 = rec[(rec["recording_id"] == an[[i for i in an.index if rec.set_index('recording_id').loc[i, 'split'] == 'val']].idxmax())].iloc[0]
    r5 = rec[rec["has_predictions"]].sort_values("duration_seconds").iloc[-1]
    r6 = rec[rec["split"] == "unlabeled"].iloc[0]
    for name, r in (("case1_normal_val", cases["case1_normal_val"]), ("case2_with_events", r2), ("case3_unfamiliar", r3),
                    ("case4_anomalous", r4), ("case6_unlabelled", r6)):
        out[name] = run_case(r, name)
        print(name, out[name]["windows"], out[name]["max_abs_dp"], out[name]["events"], flush=True)
        save("pipeline_validation", out)                             # keep partial evidence
    with PeakRSS() as mem:
        out["case5_long"] = run_case(r5, "case5_long")
    out["case5_long"]["dashboard_process_peak_rss_mb"] = round(mem.peak / 1e6, 1)
    save("pipeline_validation", out)
    # case 2 details: event windows -> event mapping, durations, annotation overlap
    e2 = ev[(ev["recording_id"] == r2["recording_id"]) & (ev["event_type"] == "srkw_event")]
    out["case2_with_events"]["event_detail"] = e2[["event_id", "start_s", "end_s", "raw_start_s", "raw_end_s", "duration_s", "confidence", "ground_truth_label"]].to_dict("records")
    out["case2_with_events"]["duration_consistent"] = bool(np.allclose(e2["duration_s"], e2["end_s"] - e2["start_s"]))
    # case 6: annotation status of the unlabelled recording
    out["case6_unlabelled"]["annotation_rows"] = ann[ann["recording_id"] == r6["recording_id"]][["kind", "mapped_label"]].to_dict("records")
    out["case6_unlabelled"]["events_ground_truth_labels"] = sorted(set(ev[ev["recording_id"] == r6["recording_id"]]["ground_truth_label"]))
    # case 5: segment reads stay bounded
    t = time.perf_counter()
    x, sr = read_segment(ROOT / r5["file_path"], 1400.0, 1460.0, r5["channel_method"])
    out["case5_long"]["segment_read_60s_s"] = round(time.perf_counter() - t, 3)
    out["case5_long"]["segment_samples"] = int(len(x))
    # case 7: uploads in several real formats (converted excerpts of an existing recording)
    x, sr = read_segment(ROOT / val.iloc[0]["file_path"], 0.0, 30.0, "first")
    up = {}
    for fmt, sub in (("wav", "PCM_16"), ("flac", "PCM_16"), ("ogg", "VORBIS")):
        f = TMP / f"excerpt.{fmt}"
        with sf.SoundFile(f, "w", sr, 1, subtype=sub) as fh:      # block writes: one-shot Vorbis writes overflow the stack on Windows
            for i in range(0, len(x), 4096):
                fh.write(x[i:i + 4096])
        try:
            info = validate_upload(f.name, f.read_bytes())
            t = time.perf_counter()
            o = TMP / f"up_{fmt}.npz"
            res = br.run("embed", f, o, channel_method="mean")
            with np.load(o) as z:
                w = pipe.windows(z["embeddings"], z["start_s"], f"upload:{fmt}")
            o.unlink()
            up[fmt] = {"valid": True, "sample_rate": info["sample_rate"], "windows": len(w), "seconds": round(time.perf_counter() - t, 1),
                       "max_abs_dp_vs_stored_first_26_windows": float(np.abs(w["p_srkw"].values[:26] - win[win["recording_id"] == val.iloc[0]["recording_id"]].sort_values("start_s")["p_srkw"].values[:26]).max())}
        except Exception as ex:  # noqa: BLE001
            up[fmt] = {"error": repr(ex)}
    # stereo 44.1 kHz excerpt from a humpback file (channel rule + resampling)
    hb = rec[(rec["source_dataset"] == "orcasound_humpback") & (rec["split"] == "val")].iloc[0]
    import soundfile as sf2
    with sf2.SoundFile(str(ROOT / hb["file_path"])) as fh:
        fh.seek(int(100 * fh.samplerate))
        st2 = fh.read(int(20 * fh.samplerate), dtype="float32", always_2d=True)
        sr2 = fh.samplerate
    f = TMP / "stereo.wav"
    sf.write(f, st2, sr2)
    info = validate_upload(f.name, f.read_bytes())
    o = TMP / "up_stereo.npz"
    res = br.run("embed", f, o, channel_method="mean")
    with np.load(o) as z:
        w = pipe.windows(z["embeddings"], z["start_s"], "upload:stereo")
    o.unlink()
    up["stereo_44k"] = {"channels": info["channels"], "sample_rate": info["sample_rate"], "windows": len(w)}
    for name, data, fn in (("corrupt", b"RIFF\x00\x00\x00\x00WAVEfmt garbage" * 20, "c.wav"), ("empty", b"", "e.wav"),
                           ("unsupported", b"abc", "x.mp4"), ("too_short", None, "s.wav")):
        if data is None:
            g = TMP / fn
            sf.write(g, x[: sr * 2], sr)
            data = g.read_bytes()
        try:
            validate_upload(fn, data)
            up[name] = {"rejected": False}
        except ValueError as ex:
            up[name] = {"rejected": True, "message": str(ex)}
    nob = TFBridge(Paths(TMP / "no_root"))
    up["tf_env_missing"] = {"available": nob.available()}
    out["case7_upload"] = up
    save("pipeline_validation", out)


# ----------------------------------------------------------------------------- F: performance

def stage_perf():
    from streamlit.testing.v1 import AppTest
    from oceansentinel.dashboard import data as D
    from oceansentinel.dashboard.paths import Paths
    from oceansentinel.dashboard.services import TFBridge
    P = Paths(ROOT)
    out = {}
    t = time.perf_counter()
    rec, ann = D.load_recordings(P), D.load_annotations(P)
    w = D.load_windows(P)
    e = D.load_events(P, w, ann)
    out["first_data_load_s"] = round(time.perf_counter() - t, 2)
    # app startup: launch the server and time until the health endpoint answers
    import urllib.request
    port = 8599
    t = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "src/oceansentinel/dashboard/app.py"), "--server.port", str(port),
                             "--server.headless", "true"], cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = False
    for _ in range(120):
        try:
            if urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=1).read() == b"ok":
                ok = True
                break
        except Exception:  # noqa: BLE001
            time.sleep(0.25)
    out["server_startup_to_health_s"] = round(time.perf_counter() - t, 2) if ok else None
    proc.terminate()
    proc.wait(timeout=20)
    pages = ["overview", "recordings", "timeline", "events", "anomaly", "xai", "analytics", "reports"]
    script = "from oceansentinel.dashboard import ui\nui.setup_page()\nfrom oceansentinel.dashboard.views import {p}\n{p}.render()\n"
    at_times = {}
    for p in pages:
        t = time.perf_counter()
        at = AppTest.from_string(script.format(p=p), default_timeout=300).run()
        at_times[p] = {"s": round(time.perf_counter() - t, 2), "errors": len(at.exception) + len(at.error)}
    out["page_render_headless_s"] = at_times
    # nearest-neighbour query
    from oceansentinel.anomaly.baseline import reference_mask
    from oceansentinel.anomaly.detectors import KNNAnomaly
    from oceansentinel.train.data import load_dev
    from oceansentinel.xai.explain import knn_neighbours
    fz = json.loads(P.p7_frozen.read_text())
    t = time.perf_counter()
    d = load_dev(P.train_store, ("train",))
    det = KNNAnomaly(**{k: v for k, v in fz["detector"].items() if k != "family"}).fit(d["layers"]["embedding"][reference_mask(d["meta"], fz["baseline"])])
    out["knn_reference_fit_s"] = round(time.perf_counter() - t, 2)
    import h5py
    with h5py.File(P.infer_store / "val.h5", "r") as f:
        q = f["embeddings"][100:101].astype(np.float32)
    t = time.perf_counter()
    for _ in range(20):
        knn_neighbours(det, q, 20)
    out["knn_query_ms"] = round((time.perf_counter() - t) / 20 * 1000, 2)
    # on-demand XAI (uncached key: a window start not used before)
    r = rec[(rec["split"] == "val") & (rec["source_dataset"] == "orcasound_podcast")].iloc[1]
    br = TFBridge(P)
    t = time.perf_counter()
    arr, meta = br.occlusion(ROOT / r["file_path"], 17.0, r["channel_method"], r["recording_id"])
    out["xai_on_demand_s"] = round(time.perf_counter() - t, 1)
    out["xai_worker_reported_s"] = meta["seconds"]
    t = time.perf_counter()
    br.occlusion(ROOT / r["file_path"], 17.0, r["channel_method"], r["recording_id"])
    out["xai_cached_s"] = round(time.perf_counter() - t, 3)
    # PDF export
    from oceansentinel.dashboard.audio import log_mel, read_segment
    from oceansentinel.dashboard.reports import events_csv, events_pdf
    f = e[e["event_type"] == "srkw_event"]
    t = time.perf_counter()
    csvb = events_csv(f, rec)
    out["csv_export_s"] = round(time.perf_counter() - t, 3)
    specs = []
    for ev in f.sort_values("confidence", ascending=False).head(3).itertuples():
        rr = rec.set_index("recording_id").loc[ev.recording_id]
        x, sr = read_segment(ROOT / rr["file_path"], max(0, ev.raw_start_s - 2), ev.raw_end_s + 2, rr["channel_method"])
        S, tt, c = log_mel(x, sr, fmax=min(sr / 2, 16000))
        specs.append({"S": S, "t": tt, "centres": c, "t0": max(0, ev.raw_start_s - 2), "title": ev.event_id})
    pdf = events_pdf(f, rec, {"filters": "SRKW events, all scored recordings"}, specs)
    out["pdf_export_s"] = round(time.perf_counter() - t, 2)
    out["pdf_kb"] = round(len(pdf) / 1e3)
    out["csv_rows"] = len(f)
    save("performance", out)


# ----------------------------------------------------------------------------- G: storage

def du(p: Path) -> tuple[int, int]:
    n = s = 0
    for dp, dn, fn in os.walk(p):
        for f in fn:
            try:
                s += os.path.getsize(os.path.join(dp, f))
                n += 1
            except OSError:
                pass
    return s, n


def stage_storage():
    out = {"top_level": {}, "second_level": {}}
    for c in sorted(ROOT.iterdir()):
        if c.is_dir():
            out["top_level"][c.name] = du(c)
        else:
            out["top_level"][c.name] = (c.stat().st_size, 1)
    for d in ("data", "outputs", "checkpoints", "data/embeddings", "data/raw", ".venv/Lib/site-packages", ".venv-tf/Lib/site-packages"):
        p = ROOT / d
        if p.exists():
            out["second_level"][d] = {c.name: du(c)[0] if c.is_dir() else c.stat().st_size for c in p.iterdir()}
    big = []
    skip = (ROOT / ".venv", ROOT / ".venv-tf")
    for dp, dn, fn in os.walk(ROOT):
        if any(Path(dp).is_relative_to(s) for s in skip):
            continue
        for f in fn:
            fp = Path(dp) / f
            try:
                big.append((fp.stat().st_size, fp.relative_to(ROOT).as_posix()))
            except OSError:
                pass
    big.sort(reverse=True)
    out["largest_files"] = big[:25]
    # duplicates among project files >= 1 MB (content hash)
    by_size = defaultdict(list)
    for s, f in big:
        if s >= 1_000_000:
            by_size[s].append(f)
    dups = []
    for s, fs in by_size.items():
        if len(fs) > 1:
            hs = defaultdict(list)
            for f in fs:
                h = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
                hs[h].append(f)
            dups += [{"size": s, "files": v} for v in hs.values() if len(v) > 1]
    out["duplicate_files_ge_1mb"] = dups
    try:
        pc = subprocess.run([sys.executable, "-m", "pip", "cache", "dir"], capture_output=True, text=True, timeout=60).stdout.strip()
        out["pip_cache"] = {"path": pc, "bytes": du(Path(pc))[0] if pc and Path(pc).exists() else None}
    except Exception as ex:  # noqa: BLE001
        out["pip_cache"] = {"error": repr(ex)}
    for env, py in (("venv", ROOT / ".venv/Scripts/python.exe"), ("venv_tf", ROOT / ".venv-tf/Scripts/python.exe")):
        r = subprocess.run([str(py), "-m", "pip", "check"], capture_output=True, text=True, timeout=300)
        out[f"pip_check_{env}"] = (r.stdout + r.stderr).strip()
        r = subprocess.run([str(py), "-m", "pip", "list", "--format=json"], capture_output=True, text=True, timeout=300)
        out[f"packages_{env}"] = {p["name"].lower(): p["version"] for p in json.loads(r.stdout)}
    save("storage", out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", action="append", required=True, choices=["data", "metrics", "pipeline", "perf", "storage"])
    a = p.parse_args()
    for s in a.stage:
        t = time.perf_counter()
        globals()[f"stage_{s}"]()
        print(f"stage {s}: {time.perf_counter() - t:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
