"""Phase 8: explainability (PyTorch / analysis environment).

Stages:
  select      choose example windows by the fixed criteria in configs/xai.yaml (seeded)
  openset     per-window open-set explanation records (val + test inference windows)
  anomaly     kNN nearest-reference explanations for selected anomalous windows
  events      per-event explanation records + error diagnosis (val + test)
  ast_ig      Integrated Gradients on the AST challenger (differentiable) for the confusion examples
  acoustics   call-level acoustic descriptors: humpback calls vs SRKW calls
  figures     all figures (reads outputs of scripts/phase8_perch.py)
  summary     faithfulness / stability tables

Perch attribution (CAM, occlusion, faithfulness) runs in the TensorFlow env: scripts/phase8_perch.py.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from _common import base_parser, init

from oceansentinel.utils.tracking import ExperimentRun

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml", "configs/training.yaml",
           "configs/openset.yaml", "configs/events.yaml", "configs/anomaly.yaml", "configs/xai.yaml"]


def jdump(x):
    return json.dumps(x, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def read_rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_rows(path: Path, rows, cols=None):
    cols = cols or (list(rows[0].keys()) if rows else ["empty"])
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


class Ctx:
    def __init__(self, cfg):
        self.cfg, self.X = cfg, cfg.get("xai")
        self.root = cfg.root
        self.out, self.rep = self.root / self.X["output_dir"], self.root / self.X["reports_dir"]
        for p in (self.out / "figures", self.out / "explanations", self.out / "attributions", self.rep):
            p.mkdir(parents=True, exist_ok=True)
        self.recs = {r["recording_id"]: r for r in csv.DictReader((self.root / "data/manifests/recordings.csv").open(encoding="utf-8"))}
        self.anns = defaultdict(list)
        for a in csv.DictReader((self.root / "data/manifests/annotations.csv").open(encoding="utf-8")):
            if a["start_s"]:
                self.anns[a["recording_id"]].append(a)
        self.path = self.rep / "phase8_results.json"
        self.res = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self):
        self.path.write_text(jdump(self.res), encoding="utf-8")

    def calls(self, rid, kind):
        out = []
        for a in self.anns.get(rid, []):
            iv = (float(a["start_s"]), float(a["end_s"]))
            if kind == "srkw" and a["mapped_label"] == "toothed_whale" and not a["exclusion_reason"]:
                out.append(iv)
            elif kind == "humpback" and a["mapped_label"] == "baleen_whale" and not a["exclusion_reason"]:
                out.append(iv)
            elif kind == "any":
                out.append(iv)
        return sorted(out)


def overlap(a, b, ivs):
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in ivs)


def window_table(c: Ctx, split: str):
    """Phase 6 window predictions + Phase 7 anomaly scores + infer-manifest QC for one split."""
    from oceansentinel.embed.store import EmbeddingStore
    st = {r["window_id"]: r for r in read_rows(c.root / "outputs/phase6/window_predictions" / f"{split}.csv.gz")}
    with EmbeddingStore(c.root / "data/embeddings/infer/perch" / f"{split}.h5", "r") as s:
        b = s.read()
    wids = np.asarray(b.meta["window_id"])
    anom = np.load(c.root / "outputs/phase7/window_scores" / f"perch_infer_{split}.npy")
    if len(anom) != len(wids):
        raise RuntimeError("Phase 7 scores are not aligned with the inference store")
    man = {r["window_id"]: r for r in read_rows(c.root / "data/processed/windows/infer_5s.csv.gz") if r["split"] == split}
    rows = []
    for i, w in enumerate(wids):
        r, m = st[w], man[w]
        rid, s0, s1 = r["recording_id"], float(r["start_s"]), float(r["end_s"])
        rows.append({"window_id": w, "recording_id": rid, "split": split, "source_dataset": r["source_dataset"],
                     "group_id": r["group_id"], "start_s": s0, "end_s": s1, "file_path": m["file_path"],
                     "channel_method": m["channel_method"], "duration_s": float(m["duration_s"]), "padded_s": float(m["padded_s"]),
                     "p_srkw": float(r["p_srkw"]), "state": r["state"], "predicted_class": r["predicted_class"],
                     "unfamiliarity": float(r["unfamiliarity"]), "anomaly_score": float(anom[i]),
                     "rms_dbfs": float(m["rms_dbfs"]) if m["rms_dbfs"] else None, "peak_dbfs": float(m["peak_dbfs"]) if m["peak_dbfs"] else None,
                     "qc_status": m["qc_status"], "srkw_overlap_s": overlap(s0, s1, c.calls(rid, "srkw")),
                     "humpback_overlap_s": overlap(s0, s1, c.calls(rid, "humpback")), "any_annotation_overlap_s": overlap(s0, s1, c.calls(rid, "any"))})
    return rows


# ----------------------------------------------------------------------------- select

def stage_select(c: Ctx):
    X = c.X
    mo = X["min_call_overlap_s"]
    rng = np.random.default_rng(X["seed"])
    crit = {
        "srkw_tp": lambda r: r["source_dataset"] == "orcasound_podcast" and r["state"] == "known_positive" and r["srkw_overlap_s"] >= mo,
        "srkw_fn": lambda r: r["source_dataset"] == "orcasound_podcast" and r["state"] == "known_negative" and r["srkw_overlap_s"] >= 1.0,
        "pod_fp": lambda r: r["source_dataset"] == "orcasound_podcast" and r["state"] == "known_positive" and r["any_annotation_overlap_s"] == 0,
        "background": lambda r: r["source_dataset"] == "orcasound_podcast" and r["state"] == "known_negative" and r["any_annotation_overlap_s"] == 0,
        "hb_call_pos": lambda r: r["source_dataset"] == "orcasound_humpback" and r["humpback_overlap_s"] >= mo and r["p_srkw"] >= 0.5,
        "hb_fp_call": lambda r: r["source_dataset"] == "orcasound_humpback" and r["state"] == "known_positive" and r["humpback_overlap_s"] >= mo,
        "hb_fp_gap": lambda r: r["source_dataset"] == "orcasound_humpback" and r["state"] == "known_positive" and r["any_annotation_overlap_s"] == 0,
        "hb_call_neg": lambda r: r["source_dataset"] == "orcasound_humpback" and r["state"] == "known_negative" and r["humpback_overlap_s"] >= mo,
        "hb_call_unfamiliar": lambda r: r["source_dataset"] == "orcasound_humpback" and r["state"] == "potentially_unfamiliar"
        and r["p_srkw"] >= 0.5 and r["humpback_overlap_s"] >= mo,
        "vessel_fp": lambda r: r["source_dataset"] == "orcasound_vessels" and r["state"] == "known_positive",
    }
    ex, pool = [], {}
    for split, want in X["examples"].items():
        rows = [r for r in window_table(c, split) if r["padded_s"] == 0 and r["duration_s"] == 5.0]
        for cat, n in want.items():
            cand = [r for r in rows if crit[cat](r)]
            pool[f"{split}:{cat}"] = len(cand)
            pick = rng.choice(len(cand), min(n, len(cand)), replace=False) if cand else []
            for i in sorted(pick):
                ex.append({**cand[i], "category": cat, "example_id": f"{split}-{cat}-{len(ex):03d}"})
    (c.out / "examples.json").write_text(jdump(ex), encoding="utf-8")
    c.res["select"] = {"pool_sizes": pool, "selected": dict(Counter(f"{e['split']}:{e['category']}" for e in ex)), "n": len(ex),
                       "criteria": "configs/xai.yaml examples; seeded random choice inside each category; no attribution seen"}
    print(jdump(c.res["select"]))


# ----------------------------------------------------------------------------- shared loaders

def infer_store(c: Ctx, split):
    from oceansentinel.embed.store import EmbeddingStore
    with EmbeddingStore(c.root / "data/embeddings/infer/perch" / f"{split}.h5", "r") as s:
        b = s.read()
    meta = {k: np.asarray(v) for k, v in b.meta.items()}
    meta["recording_id"], meta["start_s"], meta["end_s"] = np.asarray(b.recording_id), np.asarray(b.start_s), np.asarray(b.end_s)
    return b.embeddings.astype(np.float32), meta


def srkw_reference(c: Ctx):
    """The Phase 5 kNN-1 reference (train Pod.Cast confirmed windows), with metadata."""
    from oceansentinel.train import optimize as O
    from oceansentinel.train.data import load_dev
    d = load_dev(c.root / "data/embeddings/perch", ("train",))
    days = {k: v["recording_date"] for k, v in c.recs.items()}
    D = O.srkw_data(d, "embedding", c.cfg.get("training")["tasks"]["srkw_detection"], days)
    return D.subset(~D.partial)


# ----------------------------------------------------------------------------- open-set

def stage_openset(c: Ctx):
    import joblib
    from oceansentinel.events.predictions import FrozenPredictor
    from oceansentinel.xai.explain import openset_record
    days = {k: v["recording_date"] for k, v in c.recs.items()}
    pred = FrozenPredictor(c.root, c.root / "data/embeddings/perch", c.cfg.get("training")["tasks"]["srkw_detection"], days)
    pol = joblib.load(c.root / "outputs/models/phase5/openset_policy.joblib")
    policy = pol["policy"].to_dict()
    ref = srkw_reference(c)
    if len(ref.X) != pred.n_reference:
        raise RuntimeError("reference size differs from the Phase 5/6 predictor")
    out, summ = [], {}
    for split in ("val", "test"):
        X, meta = infer_store(c, split)
        r6 = {r["window_id"]: r for r in read_rows(c.root / "outputs/phase6/window_predictions" / f"{split}.csv.gz")}
        o = pred.predict(X)
        lg = pred.model.logit(X)
        Q = pred.knn._prep(X)
        nn = np.concatenate([np.argmax(Q[a:a + 2048] @ pred.knn.ref.T, 1) for a in range(0, len(Q), 2048)])
        mism = 0
        for i, w in enumerate(np.asarray(meta["window_id"])):
            rec = openset_record(float(o["p_srkw"][i]), float(lg[i]), float(o["unfamiliarity"][i]), policy, pred.temperature)
            if rec["state"] != r6[w]["state"]:
                mism += 1
            j = nn[i]
            out.append({"window_id": w, "split": split, "recording_id": meta["recording_id"][i], "source_dataset": r6[w]["source_dataset"],
                        "start_s": float(meta["start_s"][i]), "p_srkw": float(o["p_srkw"][i]), "logit": float(lg[i]),
                        "unfamiliarity": float(o["unfamiliarity"][i]), **rec,
                        "nearest_reference_window": ref.ids[j], "nearest_reference_recording": ref.recording[j],
                        "nearest_reference_label": "srkw_call" if ref.y[j] == 1 else "srkw_negative", "nearest_reference_day": ref.day[j]})
        rows = [r for r in out if r["split"] == split]
        summ[split] = {"windows": len(rows), "state_mismatch_vs_phase6": mism, "states": dict(Counter(r["state"] for r in rows)),
                       "unfamiliar_nearest_label": dict(Counter(r["nearest_reference_label"] for r in rows if r["state"] == "potentially_unfamiliar")),
                       "known_positive_nearest_label": dict(Counter(r["nearest_reference_label"] for r in rows if r["state"] == "known_positive")),
                       "near_threshold_unfamiliar_margin_lt_0.05": sum(1 for r in rows if -0.05 <= r["unfamiliarity_margin"] < 0)}
        by_src = defaultdict(Counter)
        for r in rows:
            if r["state"] == "known_positive":
                by_src[r["source_dataset"]]["known_positive"] += 1
                by_src[r["source_dataset"]]["margin_lt_0.05"] += int(r["unfamiliarity_margin"] > -0.05)
        summ[split]["known_positive_close_to_unfamiliar_threshold"] = {k: dict(v) for k, v in by_src.items()}
    write_rows(c.out / "explanations" / "openset_window_explanations.csv.gz", out)
    c.res["openset"] = {"policy": policy, "temperature": pred.temperature, "reference_windows": int(len(ref.X)), **summ}
    print(jdump(c.res["openset"]))


# ----------------------------------------------------------------------------- anomaly

def anomaly_detector(c: Ctx):
    from oceansentinel.anomaly.baseline import condition_of, reference_mask
    from oceansentinel.anomaly.detectors import KNNAnomaly
    from oceansentinel.train.data import load_dev
    fz = json.loads((c.root / "outputs/reports/phase7/frozen_anomaly_config.json").read_text())
    d = load_dev(c.root / "data/embeddings/perch", ("train",))
    X, meta = d["layers"]["embedding"], d["meta"]
    m = reference_mask(meta, fz["baseline"])
    spec = {k: v for k, v in fz["detector"].items() if k != "family"}
    det = KNNAnomaly(**spec).fit(X[m])
    rm = {k: np.asarray(v)[m] for k, v in meta.items()}
    rm["condition"] = condition_of(rm)
    return det, rm, fz


def stage_anomaly(c: Ctx):
    from oceansentinel.anomaly.baseline import condition_of
    from oceansentinel.xai.explain import anomaly_reason, knn_neighbours
    det, rm, fz = anomaly_detector(c)
    thr = fz["threshold"]
    k = c.X["anomaly_neighbours"]
    man = {r["window_id"]: r for r in read_rows(c.root / "data/processed/windows/train_5s.csv.gz") if r["split"] == "train"}
    rms_ref = np.array([float(man[w]["rms_dbfs"]) if man[w]["rms_dbfs"] else np.nan for w in rm["window_id"]])
    ref_cond, ref_sites = set(rm["condition"]), {c.recs[r]["site_id"] for r in set(rm["recording_id"])}
    res, examples, glob = {}, [], {}
    iman = {r["window_id"]: r for r in read_rows(c.root / "data/processed/windows/infer_5s.csv.gz")}
    for split in ("val", "test", "unknown_eval", "unlabeled"):
        X, meta = infer_store(c, split)
        s_saved = np.load(c.root / "outputs/phase7/window_scores" / f"perch_infer_{split}.npy")
        idx, dist = knn_neighbours(det, X, k)
        score = dist[:, -1]
        res[f"{split}_reproduction_max_abs_diff"] = float(np.abs(score - s_saved).max())
        cond = condition_of({"source_sample_rate": meta["source_sample_rate"]})
        flagged = np.where(score >= thr)[0]
        share = np.array([Counter(rm["recording_id"][idx[i]]).most_common(1)[0][1] / k for i in range(len(X))])
        same_cond = np.array([np.mean(rm["condition"][idx[i]] == cond[i]) for i in range(len(X))])
        src = np.array([c.recs[r]["source_dataset"] for r in meta["recording_id"]])
        glob[split] = {s_: {"windows": int((src == s_).sum()), "flagged": int(((src == s_) & (score >= thr)).sum()),
                            "median_top_recording_share_all": float(np.median(share[src == s_])),
                            "median_top_recording_share_flagged": float(np.median(share[(src == s_) & (score >= thr)])) if ((src == s_) & (score >= thr)).any() else None,
                            "median_same_condition_share": float(np.median(same_cond[src == s_]))} for s_ in sorted(set(src))}
        # predefined examples: the median-scoring and the highest-scoring flagged window per source
        for s_ in sorted(set(src)):
            fl = flagged[src[flagged] == s_]
            if not len(fl):
                continue
            o = fl[np.argsort(score[fl])]
            for tag, i in (("median_flagged", o[len(o) // 2]), ("max_flagged", o[-1])):
                w = meta["window_id"][i]
                q = {"window_id": w, "recording_id": meta["recording_id"][i], "start_s": float(meta["start_s"][i]), "condition": cond[i],
                     "site_id": c.recs[meta["recording_id"][i]]["site_id"], "rms_dbfs": float(iman[w]["rms_dbfs"]) if iman[w]["rms_dbfs"] else None,
                     "qc_status": iman[w]["qc_status"], "source_dataset": s_, "split": split, "file_path": iman[w]["file_path"]}
                neigh = [{"rank": r + 1, "distance": float(dist[i, r]), "window_id": rm["window_id"][j], "recording_id": rm["recording_id"][j],
                          "source_dataset": rm["source_dataset"][j], "label_status": rm["label_status"][j], "condition": rm["condition"][j],
                          "site_id": c.recs[rm["recording_id"][j]]["site_id"], "day": c.recs[rm["recording_id"][j]]["recording_date"],
                          "rms_dbfs": None if np.isnan(rms_ref[j]) else float(rms_ref[j]), "qc_status": man[rm["window_id"][j]]["qc_status"],
                          "start_s": float(man[rm["window_id"][j]]["start_s"]), "file_path": man[rm["window_id"][j]]["file_path"]}
                         for r, j in enumerate(idx[i])]
                examples.append({"example": f"{split}:{s_}:{tag}", "query": q, "neighbours": neigh,
                                 "explanation": anomaly_reason(q, neigh, thr, float(score[i]), ref_cond, ref_sites)})
    (c.out / "explanations" / "anomaly_examples.json").write_text(jdump(examples), encoding="utf-8")
    c.res["anomaly"] = {"detector": fz["detector"], "baseline": fz["baseline"], "threshold": thr, "reference_windows": int(len(rm["window_id"])),
                        "reference_conditions": sorted(ref_cond), **res, "neighbour_concentration": glob,
                        "examples": [{"example": e["example"], **{k_: e["explanation"][k_] for k_ in ("score", "likely_driver", "neighbour_top_recording_share",
                                                                                                   "neighbour_recordings", "level_diff_db_vs_neighbours", "neighbour_same_condition_share")}}
                                     for e in examples]}
    print(jdump(c.res["anomaly"]))


# ----------------------------------------------------------------------------- events

def stage_events(c: Ctx):
    from oceansentinel.events.matching import merge_into_bouts
    from oceansentinel.events.segmentation import SegParams
    from oceansentinel.xai.explain import explain_recording_events
    fz = json.loads((c.root / "outputs/reports/phase6/frozen_event_config.json").read_text())
    prm = SegParams(**fz["segmentation"])
    gap = fz["ground_truth"]["bout_gap_s"]
    res, allev, allmiss = {}, [], []
    for split in ("val", "test"):
        rows = window_table(c, split)
        by = defaultdict(list)
        for r in rows:
            by[r["recording_id"]].append(r)
        n6 = len(read_rows(c.root / "outputs/phase6/events" / f"{split}_events.csv.gz"))
        ev, miss, dropped = [], [], 0
        for rid, rs in sorted(by.items()):
            rs.sort(key=lambda r: r["start_s"])
            rec = c.recs[rid]
            target = rec["source_dataset"] == "orcasound_podcast" and rec["annotation_scope"] == "srkw_call" and not rec["exclusion_reason"]
            bouts = merge_into_bouts(c.calls(rid, "srkw"), gap) if target else None
            out = explain_recording_events(rid, np.array([r["start_s"] for r in rs]), np.array([r["state"] for r in rs], object),
                                           np.array([r["p_srkw"] for r in rs]), np.array([r["unfamiliarity"] for r in rs]), prm, bouts,
                                           fz["matching"]["primary_iou"])
            an = np.array([r["anomaly_score"] for r in rs])
            st = np.array([r["start_s"] for r in rs])
            for e in out["events"]:
                ii = (st >= e["raw_start_s"] - 1e-6) & (st + 5 <= e["raw_end_s"] + 1e-6)
                e.update(split=split, source_dataset=rec["source_dataset"], anomaly_mean=float(an[ii].mean()),
                         humpback_call_overlap_s=overlap(e["start_s"], e["end_s"], c.calls(rid, "humpback")))
            for m_ in out["missed_bouts"]:
                m_["split"] = split
            ev += out["events"]
            miss += out["missed_bouts"]
            dropped += out["dropped_short_runs"]
        res[split] = {"events": len(ev), "phase6_events": n6, "reproduced": len(ev) == n6, "dropped_short_runs": dropped,
                      "diagnosis": dict(Counter(e["diagnosis"].split(" (IoU")[0] for e in ev)),
                      "missed_bouts": len(miss), "missed_causes": dict(Counter(m_["cause"] for m_ in miss)),
                      "start_stopped_by": dict(Counter(e["start_stopped_by"] for e in ev)), "end_stopped_by": dict(Counter(e["end_stopped_by"] for e in ev))}
        allev += ev
        allmiss += miss
    write_rows(c.out / "explanations" / "event_explanations.csv", allev)
    write_rows(c.out / "explanations" / "missed_bout_explanations.csv", [{**m_, "window_states": json.dumps(m_["window_states"])} for m_ in allmiss])
    c.res["events"] = res
    print(jdump(res))


# ----------------------------------------------------------------------------- AST integrated gradients

def ast_fbank_for(c: Ctx, examples):
    from oceansentinel.embed.extract import _segments, channel_stats_from_phase2
    from oceansentinel.preprocess.adapters import get_adapter
    pre = c.cfg.get("preprocess")
    ad = get_adapter("ast", pre["backbones"])
    chst = channel_stats_from_phase2(c.root / pre["output_dir"] / "recordings_preprocessed.csv")
    out = {}
    for e in examples:
        dur = float(c.recs[e["recording_id"]]["duration_seconds"])
        s0 = min(max(0.0, e["start_s"] + 2.5 - 5.12), max(0.0, dur - 10.24))
        row = {**e, "start_s": str(s0), "duration_s": "10.24"}
        for seg_rows, x, seg_start, _, _ in _segments(c.root, [row], ad, chst.get(e["recording_id"]), 60.0):
            a = int(round((s0 - seg_start) * ad.sample_rate))
            w = x[a:a + int(round(10.24 * ad.sample_rate))]
            out[e["example_id"]] = (ad.prepare(w, ad.sample_rate, [(0.0, 10.24)], already_resampled=True).inputs[0], s0)
    return out


def stage_ast_ig(c: Ctx):
    import torch
    from oceansentinel.xai.ast_ig import ASTHead, noise_floor_baseline, patch_scores
    from oceansentinel.xai.faithfulness import order_from_map, random_orders, rank_similarity, step_sets
    cfgx = c.X["ast_ig"]
    dev = cfgx["device"] if torch.cuda.is_available() else "cpu"
    torch.manual_seed(c.X["seed"])
    ex = [e for e in json.loads((c.out / "examples.json").read_text())
          if (e["split"], e["category"]) in {("val", "srkw_tp"), ("val", "hb_call_pos"), ("test", "srkw_tp"), ("test", "hb_fp_call"), ("test", "background")}]
    fbs = ast_fbank_for(c, ex)
    head = ASTHead(c.root, dev)
    recs, maps = [], {}
    t0 = time.perf_counter()
    for e in ex:
        fb, s0 = fbs[e["example_id"]]
        lg = float(head.logit_np(fb[None])[0])
        with torch.no_grad():
            pooled = head.model(input_values=torch.tensor(fb[None], device=dev)).pooler_output.cpu().numpy()
        sk_lg = float(head.sk.m.decision_function(head.sk.sc.transform(pooled))[0])
        r = {"example_id": e["example_id"], "category": e["category"], "split": e["split"], "ast_window_start_s": s0, "ast_logit": lg,
             "ast_p_uncalibrated": float(1 / (1 + np.exp(-lg))), "torch_vs_sklearn_logit_diff": abs(lg - sk_lg)}
        for bname in cfgx["baselines"]:
            base = np.zeros_like(fb) if bname == "zero" else noise_floor_baseline(fb)
            attr, err = head.integrated_gradients(fb, base, cfgx["steps"], batch=cfgx.get("batch", 4))
            r[f"ig_{bname}_completeness_error"] = err
            r[f"ig_{bname}_delta"] = float(head.logit_np(np.stack([fb]))[0] - head.logit_np(np.stack([base]))[0])
            maps[f"{e['example_id']}|{bname}"] = patch_scores(attr, 16, 8).astype(np.float32)
            if bname == "noise_floor":
                maps[f"{e['example_id']}|full"] = attr.astype(np.float16)
        # deletion: replace top patches by the noise-floor baseline (in fbank space) vs random
        base = noise_floor_baseline(fb)
        P = maps[f"{e['example_id']}|noise_floor"]
        T, F = fb.shape
        def apply(cells):
            y = fb.copy()
            for k in cells:
                i, j = divmod(int(k), 8)
                y[i * (T // 16):(i + 1) * (T // 16), j * (F // 8):(j + 1) * (F // 8)] = base[i * (T // 16):(i + 1) * (T // 16), j * (F // 8):(j + 1) * (F // 8)]
            return y
        for name, order in [("ig", order_from_map(P))] + [(f"random{q}", o) for q, o in enumerate(random_orders(128, 3, 0))]:
            curve = head.logit_np(np.stack([apply(s) for s in step_sets(order, 16)]))
            r[f"del_{name}"] = (1 / (1 + np.exp(-curve))).tolist()
        recs.append(r)
        print(f"AST IG {len(recs)}/{len(ex)} {e['example_id']} logit {lg:.2f} {time.perf_counter() - t0:.0f}s", flush=True)
    # model randomisation (cascading): last 4 then all 12 encoder layers, on the first 6 positive examples
    pos = [r for r in recs if r["ast_logit"] > 0][:6]
    for n_layers in (4, 12):
        head.randomize_top_layers(n_layers, seed=n_layers)
        for r in pos:
            fb, _ = fbs[r["example_id"]]
            attr, _ = head.integrated_gradients(fb, noise_floor_baseline(fb), cfgx["steps"], batch=cfgx.get("batch", 4))
            r[f"randomized_{n_layers}_rank_corr"] = rank_similarity(patch_scores(attr, 16, 8), maps[f"{r['example_id']}|noise_floor"])
    np.savez_compressed(c.out / "attributions" / "ast_ig.npz", **{k.replace("|", "__"): v for k, v in maps.items()})
    write_rows(c.out / "explanations" / "ast_ig_records.csv", [{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()} for r in recs])
    from oceansentinel.xai.faithfulness import auc
    summ = {"examples": len(recs), "seconds": round(time.perf_counter() - t0, 1), "device": dev,
            "completeness_error_median": {b: float(np.median([r[f"ig_{b}_completeness_error"] for r in recs])) for b in cfgx["baselines"]},
            "completeness_rel_median": {b: float(np.median([r[f"ig_{b}_completeness_error"] / max(abs(r[f"ig_{b}_delta"]), 1e-6) for r in recs])) for b in cfgx["baselines"]},
            "baseline_agreement_rank_corr_median": float(np.median([rank_similarity(maps[f"{r['example_id']}|zero"], maps[f"{r['example_id']}|noise_floor"]) for r in recs])),
            "deletion_auc_ig_positive": float(np.median([auc(r["del_ig"]) for r in recs if r["ast_logit"] > 0])),
            "deletion_auc_random_positive": float(np.median([np.mean([auc(r[f"del_random{q}"]) for q in range(3)]) for r in recs if r["ast_logit"] > 0])),
            "randomization_rank_corr_median": {n: float(np.nanmedian([r.get(f"randomized_{n}_rank_corr", np.nan) for r in pos])) for n in (4, 12)},
            "by_category_positive_rate": {k: float(np.mean([r["ast_logit"] > 0 for r in recs if r["category"] == k])) for k in sorted({r["category"] for r in recs})}}
    c.res["ast_ig"] = summ
    print(jdump(summ))


# ----------------------------------------------------------------------------- acoustics

def stage_acoustics(c: Ctx):
    import soundfile as sf
    from oceansentinel.data.audio_io import resample
    from oceansentinel.xai.acoustics import call_descriptors
    rng = np.random.default_rng(c.X["seed"])
    tab = {}
    for split in ("val", "test"):
        for r in window_table(c, split):
            tab[(r["recording_id"], r["start_s"])] = r
    groups = defaultdict(list)
    for rid, rec in c.recs.items():
        if rec["split"] not in ("val", "test"):
            continue
        kind = {"orcasound_podcast": "srkw", "orcasound_humpback": "humpback"}.get(rec["source_dataset"])
        if not kind:
            continue
        for a, b in c.calls(rid, kind):
            ws = [v for (r_, s_), v in tab.items() if r_ == rid and s_ <= a and s_ + 5 >= b]
            if not ws:
                continue
            w = max(ws, key=lambda v: v["p_srkw"])          # most SRKW-like covering window
            label = f"{kind}:{rec['split']}:" + ("srkw_positive" if w["p_srkw"] >= 0.5 else "srkw_negative") + \
                (":unfamiliar" if w["state"] == "potentially_unfamiliar" else "")
            groups[label].append((rid, a, b, w))
    rows = []
    for label, calls in sorted(groups.items()):
        pick = [calls[i] for i in sorted(rng.choice(len(calls), min(120, len(calls)), replace=False))]
        for rid, a, b, w in pick:
            rec = c.recs[rid]
            with sf.SoundFile(str(c.root / rec["file_path"])) as f:
                sr = f.samplerate
                s0 = max(0.0, a - 1.2)
                f.seek(int(s0 * sr))
                x = f.read(int((b - a + 2.4) * sr), dtype="float32", always_2d=True)[:, 0]
            x = resample(x, sr, 32000)
            try:
                d = call_descriptors(x, 32000, (a, b), seg_start=s0)
            except ValueError:
                continue
            rows.append({"group": label, "recording_id": rid, "call_start_s": a, "call_end_s": b, "p_srkw_max_window": w["p_srkw"],
                         "state": w["state"], "unfamiliarity": w["unfamiliarity"], "chain_hz": rec["sample_rate"], **d})
    write_rows(c.out / "explanations" / "call_acoustics.csv", rows)
    summ = {}
    for g in sorted({r["group"] for r in rows}):
        rr = [r for r in rows if r["group"] == g]
        summ[g] = {"n": len(rr), **{k: [float(np.percentile([r[k] for r in rr if np.isfinite(r[k])], q)) for q in (25, 50, 75)]
                                    for k in ("duration_s", "dominant_hz", "sweep_hz", "centroid_hz", "bandwidth_hz", "harmonic_peaks", "snr_db")}}
    c.res["acoustics"] = {"groups": summ, "note": "IQR [p25, median, p75]; calls sampled up to 120 per group (seeded)"}
    print(jdump(c.res["acoustics"]))


# ----------------------------------------------------------------------------- summary (faithfulness etc.)

def load_localmean(c: Ctx):
    d = c.out / "attributions_localmean"
    return {f.stem: dict(np.load(f)) for f in d.glob("*.npz")} if d.exists() else {}


def load_attr(c: Ctx):
    ex = json.loads((c.out / "examples.json").read_text())
    summ = json.loads((c.out / "attributions" / "perch_summary.json").read_text())
    A = {}
    for e in ex:
        f = c.out / "attributions" / f"{e['example_id']}.npz"
        if f.exists():
            A[e["example_id"]] = dict(np.load(f))
    return ex, summ, A


def call_time_mask(c: Ctx, e, edges):
    """Boolean per time cell: does the cell overlap an annotated call of the window's own source type?"""
    kind = "srkw" if e["source_dataset"] == "orcasound_podcast" else "humpback"
    calls = c.calls(e["recording_id"], kind)
    return np.array([overlap(e["start_s"] + a, e["start_s"] + b, calls) > 0 for a, b in zip(edges[:-1], edges[1:])])


def stage_summary(c: Ctx):
    from oceansentinel.xai.faithfulness import auc, rank_similarity, topk_overlap
    from oceansentinel.xai.regions import cam_to_grid
    ex, summ, A = load_attr(c)
    LMS = load_localmean(c)
    edges = np.array(summ["grid"]["time_edges"])
    rows = []
    for e in ex:
        a = A.get(e["example_id"])
        if a is None:
            continue
        r = {"example_id": e["example_id"], "split": e["split"], "category": e["category"], "p": summ["examples"][e["example_id"]]["p_reproduced"]}
        for m in ("cam", "occlusion"):
            r[f"del_auc_{m}"] = auc(a[f"del_{m}"])
            r[f"ins_auc_{m}"] = auc(a[f"ins_{m}"])
        r["del_auc_random"] = float(np.mean([auc(a[k_]) for k_ in a if k_.startswith("del_random") and k_[10:].isdigit()]))
        r["ins_auc_random"] = float(np.mean([auc(a[k_]) for k_ in a if k_.startswith("ins_random") and k_[10:].isdigit()]))
        r["p_all_cells_filled"] = float(a["del_random0"][-1])
        camg = cam_to_grid(a["cam"], a["occ_noise_floor"].shape[1])
        r["cam_vs_occlusion_rank_corr"] = rank_similarity(camg, a["occ_noise_floor"])
        r["cam_vs_occlusion_top10_jaccard"] = topk_overlap(camg, a["occ_noise_floor"])
        r["randhead_rank_corr_cam"] = float(np.nanmean([rank_similarity(a["cam"], a[f"cam_randhead{s}"]) for s in range(3)]))
        r["randhead_rank_corr_occ"] = float(np.nanmean([rank_similarity(a["occ_noise_floor"], a[f"occ_randhead{s}"]) for s in range(3)]))
        for how in ("zero", "local_mean"):
            if f"occ_{how}" in a:
                r[f"fill_{how}_rank_corr_vs_noise_floor"] = rank_similarity(a[f"occ_{how}"], a["occ_noise_floor"])
                r[f"del_auc_own_{how}"] = auc(a[f"del_own_{how}"])
                r[f"del_auc_random_{how}"] = auc(a[f"del_random_{how}"])
                r[f"occ_{how}_mean_abs"] = float(np.abs(a[f"occ_{how}"]).mean())
        r["occ_noise_floor_mean_abs"] = float(np.abs(a["occ_noise_floor"]).mean())
        for key in [k for k in a if k.startswith("stab_cam_")]:
            sp = key.replace("stab_cam_", "")
            r[f"stab_cam_{sp}"] = rank_similarity(a["cam"], a[key])
            r[f"stab_occ_{sp}"] = rank_similarity(a["occ_noise_floor"], a[f"stab_occ_{sp}"])
        # attribution mass inside annotated calls (annotations used only to *evaluate*, never to compute maps)
        tm = call_time_mask(c, e, edges)
        if tm.any() and not tm.all():
            for m, M in (("cam", a["cam"]), ("occ", a["occ_noise_floor"])):
                pos = np.clip(M, 0, None).sum(1)
                r[f"{m}_pos_mass_in_call"] = float(pos[tm].sum() / pos.sum()) if pos.sum() > 0 else None
            r["call_cell_fraction"] = float(tm.mean())
        cp = np.clip(a["cam"], 0, None).sum(0)
        r.update({f"cam_pos_share_f{j}": float(cp[j] / cp.sum()) if cp.sum() > 0 else None for j in range(4)})
        ob = a["occ_band"]
        r.update({f"occ_band_{j}": float(ob[j]) for j in range(len(ob))})
        if e["example_id"] in LMS:
            lb = LMS[e["example_id"]]["occ_local_mean"].sum(0)
            r.update({f"lm_band_{j}": float(lb[j]) for j in range(len(lb))})
            pos_lm = np.clip(LMS[e["example_id"]]["occ_local_mean"], 0, None).sum(1)
            if tm.any() and not tm.all() and pos_lm.sum() > 0:
                r["lm_pos_mass_in_call"] = float(pos_lm[tm].sum() / pos_lm.sum())
        rows.append(r)
    write_rows(c.out / "explanations" / "perch_attribution_metrics.csv", rows)

    def med(rr, k):
        v = [x[k] for x in rr if x.get(k) is not None and np.isfinite(x[k])]
        return float(np.median(v)) if v else None
    pos = [r for r in rows if r["p"] >= 0.5]
    out = {"n_examples": len(rows), "n_positive": len(pos),
           "sanity": {"max_abs_p_diff_vs_phase6": max(v["abs_p_diff"] for v in summ["examples"].values()),
                      "max_cam_completeness_error": max(v["cam_completeness_error"] for v in summ["examples"].values()),
                      "max_roundtrip_logit_diff": max(v["roundtrip_abs_logit_diff"] for v in summ["examples"].values()),
                      "alignment_tones_ok": all(t["aligned"] for t in summ["alignment"]["tones"]),
                      "alignment_bursts_ok": all(t["aligned"] for t in summ["alignment"]["bursts"])},
           "faithfulness_positive": {k: med(pos, k) for k in ("del_auc_cam", "del_auc_occlusion", "del_auc_random", "ins_auc_cam", "ins_auc_occlusion",
                                                            "ins_auc_random", "p_all_cells_filled")},
           "faithfulness_wins_positive": {"cam_del_lt_random": float(np.mean([r["del_auc_cam"] < r["del_auc_random"] for r in pos])),
                                          "occ_del_lt_random": float(np.mean([r["del_auc_occlusion"] < r["del_auc_random"] for r in pos])),
                                          "cam_ins_gt_random": float(np.mean([r["ins_auc_cam"] > r["ins_auc_random"] for r in pos])),
                                          "occ_ins_gt_random": float(np.mean([r["ins_auc_occlusion"] > r["ins_auc_random"] for r in pos]))},
           "cam_vs_occlusion": {"rank_corr_median": med(rows, "cam_vs_occlusion_rank_corr"), "top10_jaccard_median": med(rows, "cam_vs_occlusion_top10_jaccard")},
           "randomization": {"cam_rank_corr_median": med(rows, "randhead_rank_corr_cam"), "occ_rank_corr_median": med(rows, "randhead_rank_corr_occ")},
           "fills_val": {how: {"rank_corr_vs_noise_floor": med(rows, f"fill_{how}_rank_corr_vs_noise_floor"),
                               "del_auc_own": med([r for r in pos if f"del_auc_own_{how}" in r], f"del_auc_own_{how}"),
                               "del_auc_random": med([r for r in pos if f"del_auc_random_{how}" in r], f"del_auc_random_{how}"),
                               "mean_abs_effect": med(rows, f"occ_{how}_mean_abs")} for how in ("zero", "local_mean")},
           "fill_noise_floor_val": {"del_auc_own": med([r for r in pos if r["split"] == "val"], "del_auc_occlusion"),
                                    "del_auc_random": med([r for r in pos if r["split"] == "val"], "del_auc_random"),
                                    "mean_abs_effect": med([r for r in rows if r["split"] == "val"], "occ_noise_floor_mean_abs")},
           "stability": {k: med(rows, k) for k in sorted({k for r in rows for k in r if k.startswith("stab_")})},
           "by_category": {}}
    for cat in sorted({(r["split"], r["category"]) for r in rows}):
        rr = [r for r in rows if (r["split"], r["category"]) == cat]
        out["by_category"][f"{cat[0]}:{cat[1]}"] = {"n": len(rr), "p_median": med(rr, "p"), "del_auc_cam": med(rr, "del_auc_cam"),
                                                     "del_auc_occlusion": med(rr, "del_auc_occlusion"), "del_auc_random": med(rr, "del_auc_random"),
                                                     "cam_pos_mass_in_call": med(rr, "cam_pos_mass_in_call"), "occ_pos_mass_in_call": med(rr, "occ_pos_mass_in_call"),
                                                     "call_cell_fraction": med(rr, "call_cell_fraction"),
                                                     "cam_pos_share_by_freq_cell": [med(rr, f"cam_pos_share_f{j}") for j in range(4)],
                                                     "occ_band_delta_logit": [med(rr, f"occ_band_{j}") for j in range(8)],
                                                     "lm_band_sum_delta_logit": [med(rr, f"lm_band_{j}") for j in range(8)],
                                                     "lm_pos_mass_in_call": med(rr, "lm_pos_mass_in_call")}
    out["runtime"] = {"perch_total_s": summ.get("total_seconds"), "perch_peak_rss_mb": summ.get("peak_rss_mb"),
                      "per_example_s_median": float(np.median([v["seconds"] for v in summ["examples"].values()]))}
    out["freq_edges_hz"] = summ["grid"]["freq_edges_hz"]
    c.res["summary"] = out
    print(jdump(out))


# ----------------------------------------------------------------------------- figures

HZ_TICKS = [100, 250, 500, 1000, 2000, 4000, 8000, 16000]


def _mel_bin(hz):
    from oceansentinel.xai.regions import mel
    return (mel(hz) - mel(60.0)) / (mel(16000.0) - mel(60.0)) * 127


def _spec_axes(ax, ylabel=True):
    ax.set_yticks([_mel_bin(h) for h in HZ_TICKS], [f"{h/1000:g}k" if h >= 1000 else str(h) for h in HZ_TICKS])
    if ylabel:
        ax.set_ylabel("Hz (Perch mel axis)")
    ax.set_xlabel("time in window (s)")


def _show_spec(ax, spec, title=""):
    ax.imshow(spec.astype(np.float32).T, origin="lower", aspect="auto", extent=[0, 5, 0, 128], cmap="magma")
    _spec_axes(ax)
    ax.set_title(title, fontsize=8)


def _show_map(ax, M, title, n_bins=128, cmap="RdBu_r"):
    v = float(np.abs(M).max()) or 1.0
    im = ax.imshow(M.T, origin="lower", aspect="auto", extent=[0, 5, 0, n_bins], cmap=cmap, vmin=-v, vmax=v)
    _spec_axes(ax)
    ax.set_title(title, fontsize=8)
    return im


def example_figure(c, e, a, rec, path, ann_kind, lm=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    _show_spec(ax[0], a["spectrogram"], f"{e['source_dataset'].replace('orcasound_', '')} {e['recording_id'][-28:]} @ {e['start_s']:.0f}s\n"
               f"p(SRKW)={rec['p_reproduced']:.3f}  unf={e['unfamiliarity']:.3f}  anomaly={e['anomaly_score']:.1f}  state={e['state']}")
    calls = c.calls(e["recording_id"], ann_kind)
    for x0, x1 in calls:
        a0, a1 = max(0, x0 - e["start_s"]), min(5, x1 - e["start_s"])
        if a1 > a0:
            ax[0].axvspan(a0, a1, ymin=0.97, ymax=1.0, color="lime")
    im = _show_map(ax[1], a["cam"], "Perch-CAM: logit contribution per spatial cell\n(exact: sum + bias = logit)")
    plt.colorbar(im, ax=ax[1], fraction=0.04, label="logit")
    M = lm["occ_local_mean"] if lm is not None else a["occ_noise_floor"]
    fill = "local-mean" if lm is not None else "noise-floor"
    im = _show_map(ax[2], M, f"STFT occlusion ({fill} fill):\nlogit drop when the cell is removed")
    plt.colorbar(im, ax=ax[2], fraction=0.04, label="logit drop")
    _show_spec(ax[3], a["spectrogram"], "overlay: top 12.5 % occlusion cells (cyan) = the cells deleted below")
    thr = np.sort(M.ravel())[-int(round(0.125 * M.size))]
    te = np.linspace(0, 5, M.shape[0] + 1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= thr:
                ax[3].add_patch(plt.Rectangle((te[i], j * 128 / M.shape[1]), te[1], 128 / M.shape[1], fill=False, ec="cyan", lw=1.2))
    D = lm if lm is not None else a
    p_after = float(D["del_occ_local_mean" if lm is not None else "del_occlusion"][2])
    p_rand = np.mean([D[k_][2] for k_ in D if k_.startswith("del_random") and k_[10:].isdigit()])
    ax[3].set_xlabel(f"time (s); p after deleting these cells: {p_after:.3f} (random cells: {p_rand:.3f}); {fill} fill", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def stage_figures(c: Ctx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    from scipy.signal import stft as _stft
    fdir = c.out / "figures"
    ex, summ, A = load_attr(c)
    LM = load_localmean(c)
    byid = {e["example_id"]: e for e in ex}
    thr_anom = json.loads((c.root / "outputs/reports/phase7/frozen_anomaly_config.json").read_text())["threshold"]
    thr_unf = c.res["openset"]["policy"]["unfamiliar_threshold"]
    # 1/2/7: first example (by id) of predefined categories
    picks = {"fig1_correct_srkw_test.png": ("test", "srkw_tp", "srkw"), "fig2_humpback_as_srkw_test.png": ("test", "hb_fp_call", "humpback"),
             "fig2b_humpback_gap_as_srkw_test.png": ("test", "hb_fp_gap", "humpback"), "fig2c_vessel_as_srkw_test.png": ("test", "vessel_fp", "humpback"),
             "fig2d_missed_srkw_test.png": ("test", "srkw_fn", "srkw"), "fig2e_humpback_correct_negative_test.png": ("test", "hb_call_neg", "humpback")}
    for name, (sp, cat, kind) in picks.items():
        cand = sorted(k for k, e in byid.items() if e["split"] == sp and e["category"] == cat and k in A)
        if cand:
            example_figure(c, byid[cand[0]], A[cand[0]], summ["examples"][cand[0]], fdir / name, kind, LM.get(cand[0]))
    # 7: occlusion maps gallery (all test srkw_tp and hb_fp_call, first 4 each) + fill comparison (first val positive)
    gal = [k for k in sorted(A) if byid[k]["split"] == "test" and byid[k]["category"] == "srkw_tp"][:4] + \
          [k for k in sorted(A) if byid[k]["split"] == "test" and byid[k]["category"] == "hb_fp_call"][:4]
    fig, ax = plt.subplots(2, len(gal), figsize=(3.2 * len(gal), 6.4))
    for j, k in enumerate(gal):
        _show_spec(ax[0, j], A[k]["spectrogram"], f"{byid[k]['category']} p={summ['examples'][k]['p_reproduced']:.2f}")
        _show_map(ax[1, j], LM[k]["occ_local_mean"] if k in LM else A[k]["occ_noise_floor"], "occlusion (local-mean fill)" if k in LM else "occlusion (noise floor)")
    fig.suptitle("Occlusion maps, test: SRKW calls (left) vs humpback calls predicted SRKW (right)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fdir / "fig7_occlusion_gallery.png", dpi=110)
    plt.close(fig)
    vk = [k for k in sorted(A) if byid[k]["split"] == "val" and "occ_zero" in A[k] and summ["examples"][k]["p_reproduced"] >= 0.5][0]
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    _show_spec(ax[0], A[vk]["spectrogram"], f"{vk}  p={summ['examples'][vk]['p_reproduced']:.3f}")
    for j, how in enumerate(("noise_floor", "local_mean", "zero")):
        _show_map(ax[j + 1], A[vk][f"occ_{how}"], f"occlusion fill = {how}")
    fig.tight_layout()
    fig.savefig(fdir / "fig7b_fill_comparison_val.png", dpi=110)
    plt.close(fig)
    # 3: SRKW vs humpback comparison (attribution profiles + acoustics)
    S = c.res.get("summary", {}).get("by_category", {})
    import csv as _csv
    ac = list(_csv.DictReader((c.out / "explanations" / "call_acoustics.csv").open(encoding="utf-8")))
    fig, ax = plt.subplots(2, 4, figsize=(19, 8))
    cats = ["test:srkw_tp", "test:hb_fp_call", "test:hb_call_neg", "test:hb_call_unfamiliar", "test:background"]
    fe = summ["grid"]["freq_edges_hz"]
    for cat in cats:
        if cat in S:
            ax[0, 0].plot(range(8), S[cat]["lm_band_sum_delta_logit"], marker="o", label=f"{cat} (n={S[cat]['n']})")
            ax[0, 1].plot(range(4), S[cat]["cam_pos_share_by_freq_cell"], marker="o", label=cat)
    ax[0, 0].set_xticks(range(8), [f"{fe[j]/1000:.1f}-{fe[j+1]/1000:.1f}k" for j in range(8)], rotation=45, fontsize=7)
    ax[0, 0].set_ylabel("median sum over time of single-cell logit drops")
    ax[0, 0].set_title("Band profile from local-mean cell occlusion (Perch, full pipeline)", fontsize=9)
    ax[0, 0].legend(fontsize=6)
    ax[0, 1].set_xticks(range(4), ["60-970", "970-2950", "2950-7100", "7100-16k"], fontsize=7)
    ax[0, 1].set_ylabel("share of positive CAM evidence")
    ax[0, 1].set_title("Perch-CAM positive evidence by spatial frequency cell", fontsize=9)
    for kk, (key, lab) in enumerate([("dominant_hz", "dominant frequency (Hz)"), ("sweep_hz", "frequency sweep p10-p90 (Hz)")]):
        groups = sorted({r["group"] for r in ac})
        ax[0, 2 + kk].boxplot([[float(r[key]) for r in ac if r["group"] == g] for g in groups], showfliers=False)
        ax[0, 2 + kk].set_xticks(range(1, len(groups) + 1), [g.replace(":", "\n") + f"\nn={sum(r['group'] == g for r in ac)}" for g in groups], fontsize=5)
        ax[0, 2 + kk].set_title(lab, fontsize=9)
    for kk, (key, lab) in enumerate([("duration_s", "annotated duration (s)"), ("bandwidth_hz", "spectral bandwidth (Hz)"),
                                     ("centroid_hz", "spectral centroid (Hz)"), ("snr_db", "call-band SNR (dB)")]):
        groups = sorted({r["group"] for r in ac})
        ax[1, kk].boxplot([[float(r[key]) for r in ac if r["group"] == g and r[key] not in ("", "nan")] for g in groups], showfliers=False)
        ax[1, kk].set_xticks(range(1, len(groups) + 1), [g.replace(":", "\n") + f"\nn={sum(r['group'] == g for r in ac)}" for g in groups], fontsize=5)
        ax[1, kk].set_title(lab, fontsize=9)
    fig.suptitle("SRKW vs humpback: model attribution profiles (top left) and call acoustics (descriptive, annotated calls)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fdir / "fig3_srkw_vs_humpback.png", dpi=110)
    plt.close(fig)
    # 4: anomaly example with nearest reference spectrograms (test humpback median flagged + MBARI median flagged)
    an = json.loads((c.out / "explanations" / "anomaly_examples.json").read_text())

    from oceansentinel.embed.extract import channel_stats_from_phase2
    from oceansentinel.preprocess import channels as ch
    chst = channel_stats_from_phase2(c.root / "data/processed/recordings_preprocessed.csv")
    chm = {r["recording_id"]: r["channel_method"] for r in read_rows_csv(c.root / "data/processed/recordings_preprocessed.csv")}
    path2rid = {v["file_path"]: k for k, v in c.recs.items()}

    def spec_at(path, start, dur=5.0):
        rid = path2rid[path]
        with sf.SoundFile(str(c.root / path)) as f:
            sr = f.samplerate
            f.seek(int(start * sr))
            x = ch.apply(f.read(int(dur * sr), dtype="float32", always_2d=True), chm[rid], chst.get(rid))   # model-input channel rule
        fr, t, Z = _stft(x, sr, nperseg=1024, noverlap=768)
        k = fr <= min(12000, sr / 2)
        return fr[k], t, 20 * np.log10(np.abs(Z[k]) + 1e-9)
    for tag in ("test:orcasound_humpback:median_flagged", "unlabeled:mbari_pacific_sound:median_flagged", "test:orcasound_podcast:median_flagged"):
        item = next((x for x in an if x["example"] == tag), None)
        if item is None:
            continue
        q, nb, xp = item["query"], item["neighbours"], item["explanation"]
        fig, ax = plt.subplots(1, 4, figsize=(19, 4))
        fr, t, Sd = spec_at(q["file_path"], q["start_s"])
        ax[0].pcolormesh(t, fr / 1000, Sd, shading="auto", cmap="magma")
        ax[0].set_title(f"QUERY {q['source_dataset']} {q['recording_id'][-26:]} @{q['start_s']:.0f}s\nscore {xp['score']:.1f} (thr {xp['threshold']:.1f}); "
                        f"rms {q['rms_dbfs']} dBFS; chain {q['condition']}", fontsize=7)
        for j in range(3):
            n = nb[j]
            fr, t, Sd = spec_at(n["file_path"], n["start_s"])
            ax[j + 1].pcolormesh(t, fr / 1000, Sd, shading="auto", cmap="magma")
            ax[j + 1].set_title(f"neighbour {n['rank']}: d={n['distance']:.1f}  {n['source_dataset'].replace('orcasound_', '')}:{n['label_status']}\n"
                                f"{n['recording_id'][-26:]} @{n['start_s']:.0f}s  {n['day']}  rms {n['rms_dbfs']} dBFS", fontsize=7)
        for a_ in ax:
            a_.set_ylabel("kHz")
            a_.set_xlabel("s")
        fig.suptitle(f"Why anomalous: {xp['likely_driver']}; 20-NN from {xp['neighbour_recordings']} recordings "
                     f"(top recording share {xp['neighbour_top_recording_share']:.2f}); 20th-NN distance = score. "
                     "High distance is not evidence of a new species.", fontsize=8)
        fig.tight_layout()
        fig.savefig(fdir / f"fig4_anomaly_{tag.split(':')[1]}_{tag.split(':')[0]}.png", dpi=110)
        plt.close(fig)
    # 5: open-set explanation scatter (test)
    osr = read_rows(c.out / "explanations" / "openset_window_explanations.csv.gz")
    pol = c.res["openset"]["policy"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for src, col in (("orcasound_podcast", "tab:blue"), ("orcasound_humpback", "tab:red"), ("orcasound_vessels", "tab:gray")):
        rr = [r for r in osr if r["split"] == "test" and r["source_dataset"] == src]
        ax[0].scatter([float(r["p_srkw"]) for r in rr], [float(r["unfamiliarity"]) for r in rr], s=3, alpha=0.35, c=col, label=src)
    ax[0].axhline(pol["unfamiliar_threshold"], color="k", ls="--", lw=0.8)
    ax[0].axvspan(0.5 - pol["low_conf_halfwidth"], 0.5 + pol["low_conf_halfwidth"], color="orange", alpha=0.12)
    ax[0].set_xlabel("p(SRKW) (temperature-scaled)")
    ax[0].set_ylabel("kNN-1 cosine distance to SRKW reference (unfamiliarity)")
    ax[0].set_title("Test windows: rule 1 above dashed line = unfamiliar; orange band = low-confidence; else known", fontsize=8)
    ax[0].legend(markerscale=4, fontsize=7)
    hb = [r for r in osr if r["split"] == "test" and r["source_dataset"] == "orcasound_humpback" and float(r["p_srkw"]) >= 0.5]
    ax[1].hist([float(r["unfamiliarity_margin"]) for r in hb], bins=60, color="tab:red")
    ax[1].axvline(0, color="k", ls="--")
    ax[1].set_xlabel("unfamiliarity - threshold (humpback test windows with p >= 0.5)")
    ax[1].set_title(f"{sum(float(r['unfamiliarity_margin']) < 0 for r in hb)} of {len(hb)} accepted as known (left of 0); "
                    "most are rejected as unfamiliar", fontsize=8)
    fig.tight_layout()
    fig.savefig(fdir / "fig5_openset_explanation.png", dpi=110)
    plt.close(fig)
    # 6: event timelines for the first event of each diagnosis (val + test)
    ev = list(_csv.DictReader((c.out / "explanations" / "event_explanations.csv").open(encoding="utf-8")))
    seen, chosen = set(), []
    for e in ev:
        d = e["diagnosis"].split(" (IoU")[0]
        if d not in seen:
            seen.add(d)
            chosen.append(e)
    rows_by = {}
    for sp in ("val", "test"):
        for r in window_table(c, sp):
            rows_by.setdefault(r["recording_id"], []).append(r)
    fz6 = json.loads((c.root / "outputs/reports/phase6/frozen_event_config.json").read_text())
    from oceansentinel.events.matching import merge_into_bouts
    fig, axes = plt.subplots(len(chosen), 1, figsize=(15, 2.9 * len(chosen)))
    colors = {"known_positive": "tab:red", "known_negative": "tab:blue", "low_confidence": "tab:orange", "potentially_unfamiliar": "tab:purple"}
    for ax, e in zip(np.atleast_1d(axes), chosen):
        rid = e["recording_id"]
        a, b = float(e["raw_start_s"]) - 12, float(e["raw_end_s"]) + 12
        rs = sorted((r for r in rows_by[rid] if a <= r["start_s"] <= b), key=lambda r: r["start_s"])
        t = np.array([r["start_s"] + 2.5 for r in rs])
        ax.plot(t, [r["p_srkw"] for r in rs], "k.-", lw=0.8, label="p(SRKW)")
        ax.plot(t, [r["unfamiliarity"] for r in rs], ".-", color="tab:purple", lw=0.8, label=f"unfamiliarity (thr {thr_unf:.3f})")
        ax.plot(t, [min(1.2, r["anomaly_score"] / thr_anom * 0.5) for r in rs], ".-", color="tab:green", lw=0.8, label=f"anomaly / {thr_anom:.2f} x 0.5")
        ax.axhline(0.5, color="k", lw=0.5, ls=":")
        ax.axhline(thr_unf, color="tab:purple", lw=0.5, ls=":")
        for r in rs:
            ax.axvspan(r["start_s"] + 2, r["start_s"] + 3, ymin=0, ymax=0.06, color=colors[r["state"]])
        kind = "srkw" if c.recs[rid]["source_dataset"] == "orcasound_podcast" else "humpback"
        for x0, x1 in c.calls(rid, kind):
            if x1 > a and x0 < b:
                ax.axvspan(x0, x1, ymin=0.92, ymax=0.97, color="lime")
        if kind == "srkw":
            for x0, x1 in merge_into_bouts(c.calls(rid, "srkw"), fz6["ground_truth"]["bout_gap_s"]):
                if x1 > a and x0 < b:
                    ax.axvspan(x0, x1, ymin=0.86, ymax=0.91, color="darkgreen")
        ax.axvspan(float(e["raw_start_s"]), float(e["raw_end_s"]), ymin=0.78, ymax=0.84, color="pink")
        ax.axvspan(float(e["start_s"]), float(e["end_s"]), ymin=0.78, ymax=0.84, color="red")
        ax.set_xlim(a, b)
        ax.set_ylim(0, 1.25)
        ax.set_title(f"{e['split']} {rid[-34:]}: {e['diagnosis']} | start stopped by: {e['start_stopped_by']} | "
                     f"end stopped by: {e['end_stopped_by']} | {e['n_positive']} positive windows", fontsize=8)
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper left", ncol=3)
    np.atleast_1d(axes)[-1].set_xlabel("time in recording (s); strip: window states at window centres; lime = calls, dark green = bouts, "
                                       "pink = raw event, red = refined event")
    fig.tight_layout()
    fig.savefig(fdir / "fig6_event_timelines.png", dpi=110)
    plt.close(fig)
    # 8: faithfulness comparison
    pos = [k for k in A if summ["examples"][k]["p_reproduced"] >= 0.5]
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.3))
    xs = np.linspace(0, 1, len(A[pos[0]]["del_cam"]))
    for m, col in (("cam", "tab:red"), ("occlusion", "tab:blue")):
        for kind, a_ in (("del", ax[0]), ("ins", ax[1])):
            Y = np.stack([A[k][f"{kind}_{m}"] for k in pos])
            a_.plot(xs, Y.mean(0), color=col, label=m)
            a_.fill_between(xs, np.percentile(Y, 25, 0), np.percentile(Y, 75, 0), color=col, alpha=0.15)
    for kind, a_ in (("del", ax[0]), ("ins", ax[1])):
        Y = np.stack([np.mean([A[k][k_] for k_ in A[k] if k_.startswith(f"{kind}_random") and k_[len(kind) + 7:].isdigit()], 0) for k in pos])
        a_.plot(xs, Y.mean(0), color="gray", ls="--", label="random order")
        a_.set_xlabel("fraction of cells removed" if kind == "del" else "fraction of cells restored")
        a_.set_ylabel("p(SRKW)")
        a_.set_title(f"{'Deletion' if kind == 'del' else 'Insertion'} (Perch, n={len(pos)} positive windows; mean, IQR)", fontsize=9)
        a_.legend(fontsize=7)
    Ssum = c.res.get("summary", {})
    st = Ssum.get("stability", {})
    lab = [k for k in st]
    ax[2].bar(range(len(lab)), [st[k] for k in lab], color="tab:green")
    rnd = Ssum.get("randomization", {})
    ax[2].bar([len(lab), len(lab) + 1], [rnd.get("cam_rank_corr_median"), rnd.get("occ_rank_corr_median")], color="tab:gray")
    ax[2].set_xticks(range(len(lab) + 2), [*[k.replace("stab_", "") for k in lab], "CAM rand.head", "occ rand.head"], rotation=45, fontsize=7)
    ax[2].set_ylabel("median Spearman vs original map")
    ax[2].set_title("Stability (green, high = stable) and head randomisation (grey, low = sensitive to model)", fontsize=8)
    ig = list(_csv.DictReader((c.out / "explanations" / "ast_ig_records.csv").open(encoding="utf-8")))
    igp = [r for r in ig if float(r["ast_logit"]) > 0]
    if igp:
        Y = np.stack([json.loads(r["del_ig"]) for r in igp])
        R = np.stack([np.mean([json.loads(r[f"del_random{q}"]) for q in range(3)], 0) for r in igp])
        xs2 = np.linspace(0, 1, Y.shape[1])
        ax[3].plot(xs2, Y.mean(0), color="tab:purple", label="AST IG order")
        ax[3].plot(xs2, R.mean(0), color="gray", ls="--", label="random order")
        ax[3].set_title(f"AST Integrated Gradients deletion (n={len(igp)})", fontsize=9)
        ax[3].set_xlabel("fraction of fbank patches replaced by noise floor")
        ax[3].set_ylabel("AST p (uncalibrated)")
        ax[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fdir / "fig8_faithfulness.png", dpi=110)
    plt.close(fig)
    # 9: AST IG examples
    Z = np.load(c.out / "attributions" / "ast_ig.npz")
    ids = [r["example_id"] for r in ig if r["category"] in ("srkw_tp", "hb_fp_call") and r["split"] == "test"]
    sel = [i for i in ids if "srkw_tp" in i][:2] + [i for i in ids if "hb_fp_call" in i][:2]
    if sel:
        fig, ax = plt.subplots(2, len(sel), figsize=(4.6 * len(sel), 7))
        for j, i in enumerate(sel):
            full = Z[f"{i}__full"].astype(np.float32)
            v = np.abs(full).max()
            ax[0, j].imshow(full.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, extent=[0, 10.24, 0, 128])
            r = next(x for x in ig if x["example_id"] == i)
            ax[0, j].set_title(f"{i}\nAST IG (noise-floor baseline), logit {float(r['ast_logit']):.2f}\ncompleteness err {float(r['ig_noise_floor_completeness_error']):.3f}", fontsize=7)
            ax[0, j].set_ylabel("AST mel bin (16 kHz)")
            M = Z[f"{i}__zero"]
            vv = np.abs(M).max()
            ax[1, j].imshow(M.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vv, vmax=vv, extent=[0, 10.24, 0, 128])
            ax[1, j].set_title("IG, zero baseline (16x8 patch sums)", fontsize=7)
            ax[1, j].set_xlabel("s (10.24 s AST window, centred on the 5 s Perch window)")
        fig.tight_layout()
        fig.savefig(fdir / "fig9_ast_integrated_gradients.png", dpi=110)
        plt.close(fig)
    print(sorted(p_.name for p_ in fdir.glob("*.png")))


# ----------------------------------------------------------------------------- audit (statistics and validity checks)

def stage_audit(c: Ctx):
    from oceansentinel.xai.faithfulness import auc, cluster_bootstrap
    ex, summ, A = load_attr(c)
    byid = {e["example_id"]: e for e in ex}
    aud = {}
    rnd = lambda a, kind: [k_ for k_ in a if k_.startswith(f"{kind}_random") and k_[len(kind) + 7:].isdigit()]  # noqa: E731
    pos = [k for k in A if summ["examples"][k]["p_reproduced"] >= 0.5]
    neg = [k for k in A if summ["examples"][k]["p_reproduced"] < 0.5]
    rec = [byid[k]["recording_id"] for k in pos]
    # 1) clustering of the evaluation windows
    starts = defaultdict(list)
    for k in A:
        starts[byid[k]["recording_id"]].append(byid[k]["start_s"])
    overl = sum(1 for v in starts.values() for i in range(len(v)) for j in range(i + 1, len(v)) if abs(v[i] - v[j]) < 5.0)
    aud["sample"] = {"positive_windows": len(pos), "positive_recordings": len(set(rec)), "positive_groups": len({byid[k]["group_id"] for k in pos}),
                     "largest_recording_share": Counter(rec).most_common(1)[0][1] / len(pos), "largest_recording": Counter(rec).most_common(1)[0][0][-40:],
                     "overlapping_window_pairs_all_examples": overl, "negative_windows": len(neg)}
    # 2) paired differences with recording-clustered bootstrap
    d = {}
    for m in ("occlusion", "cam"):
        dd = [np.mean([auc(A[k][r_]) for r_ in rnd(A[k], "del")]) - auc(A[k][f"del_{m}"]) for k in pos]
        di = [auc(A[k][f"ins_{m}"]) - np.mean([auc(A[k][r_]) for r_ in rnd(A[k], "ins")]) for k in pos]
        d[m] = {"deletion_auc_gain_vs_random": cluster_bootstrap(dd, rec), "insertion_auc_gain_vs_random": cluster_bootstrap(di, rec)}
        per_rec = defaultdict(list)
        for k, v in zip(pos, dd):
            per_rec[byid[k]["recording_id"]].append(v > 0)
        d[m]["recordings_where_majority_of_windows_beat_random_deletion"] = f"{sum(np.mean(v) > 0.5 for v in per_rec.values())}/{len(per_rec)}"
    aud["paired_faithfulness"] = d
    # 3) is the random control a 'no effect' control? does masking create SRKW evidence?
    p0 = np.array([summ["examples"][k]["p_reproduced"] for k in pos])
    r2 = np.array([np.mean([A[k][r_][2] for r_ in rnd(A[k], "del")]) for k in pos])
    aud["random_control"] = {"positive_windows_where_random_12.5pct_deletion_raises_p": float(np.mean(r2 > p0)),
                             "median_p_original": float(np.median(p0)), "median_p_after_random_12.5pct": float(np.median(r2)),
                             "share_of_negative_occlusion_cells_positive_windows": float(np.median([np.mean(A[k]["occ_noise_floor"] < 0) for k in pos]))}
    mx = [max(float(np.max(A[k][r_])) for r_ in rnd(A[k], "del") + rnd(A[k], "ins")) for k in neg]
    aud["artefact_check_negative_windows"] = {"n": len(neg), "baseline_p_median": float(np.median([summ["examples"][k]["p_reproduced"] for k in neg])),
                                              "max_p_reached_by_any_random_masking_median": float(np.median(mx)),
                                              "windows_pushed_over_0.5_by_some_random_masking": int(sum(v >= 0.5 for v in mx))}
    # 4) AST IG sample
    ig = read_rows_csv(c.out / "explanations" / "ast_ig_records.csv")
    igp = [r for r in ig if float(r["ast_logit"]) > 0]
    aud["ast_ig_sample"] = {"positive_windows": len(igp), "recordings": len({byid[r["example_id"]]["recording_id"] for r in igp}),
                            "torch_vs_sklearn_logit_max_diff": max(float(r["torch_vs_sklearn_logit_diff"]) for r in ig),
                            "deletion_auc_gain_vs_random": cluster_bootstrap(
                                [np.mean([auc(json.loads(r[f"del_random{q}"])) for q in range(3)]) - auc(json.loads(r["del_ig"])) for r in igp],
                                [byid[r["example_id"]]["recording_id"] for r in igp])}
    # 5) stability set
    st = [k for k in A if any(k_.startswith("stab_cam_") for k_ in A[k])]
    aud["stability_sample"] = {"windows": len(st), "recordings": len({byid[k]["recording_id"] for k in st}),
                               "gain_cam_identical": bool(all(np.allclose(A[k]["cam"], A[k]["stab_cam_gain_6"], atol=1e-5) for k in st)),
                               "note": "gain is removed by Perch's per-window peak normalisation, so +6 dB stability is trivially 1"}
    # 6) acoustics validity
    ac = read_rows_csv(c.out / "explanations" / "call_acoustics.csv")
    aud["acoustics"] = {"groups": dict(Counter(r["group"] for r in ac)), "groups_below_10": [g for g, n in Counter(r["group"] for r in ac).items() if n < 10],
                        "nan_snr": sum(1 for r in ac if r["snr_db"] in ("nan", "")),
                        "harmonic_peaks_zero_share_srkw": float(np.mean([float(r["harmonic_peaks"]) == 0 for r in ac if r["group"].startswith("srkw")])),
                        "note": "only human-verified, non-excluded annotations; calls fully inside one 5 s window; uncertain '?' labels excluded"}
    # 7) figure-2 example values from the stored outputs
    k2 = sorted(k for k in A if byid[k]["split"] == "test" and byid[k]["category"] == "hb_fp_call")[0]
    aud["fig2_example"] = {"example_id": k2, "start_s": byid[k2]["start_s"], "p_phase6": byid[k2]["p_srkw"], "p_reproduced": summ["examples"][k2]["p_reproduced"],
                           "unfamiliarity": byid[k2]["unfamiliarity"], "anomaly": byid[k2]["anomaly_score"], "state": byid[k2]["state"],
                           "p_after_top_12.5pct": float(A[k2]["del_occlusion"][2]),
                           "p_after_random_12.5pct_mean_of_stored_orders": float(np.mean([A[k2][r_][2] for r_ in rnd(A[k2], "del")]))}
    # 8) corrected faithfulness: local-mean fill, deletion of 12.5 % and 25 % of cells (artefact-free range)
    LM = load_localmean(c)
    if LM:
        lpos = [k for k in pos if k in LM]
        lneg = [k for k in neg if k in LM]
        rr = [byid[k]["recording_id"] for k in lpos]
        corr = {"n_positive": len(lpos), "n_recordings": len(set(rr))}
        for step, frac in ((2, "12.5pct"), (4, "25pct")):
            rand = np.array([np.mean([LM[k][r_][step] for r_ in rnd(LM[k], "del")]) for k in lpos])
            p0l = np.array([LM[k]["del_random0"][0] for k in lpos])
            corr[f"p_original_median"] = float(np.median(p0l))
            corr[f"random_{frac}_p_median"] = float(np.median(rand))
            for m in ("occ_local_mean", "occ_noise_floor", "cam"):
                pm = np.array([LM[k][f"del_{m}"][step] for k in lpos])
                corr[f"{m}_{frac}_p_median"] = float(np.median(pm))
                corr[f"{m}_{frac}_drop_vs_random"] = cluster_bootstrap(rand - pm, rr)
                corr[f"{m}_{frac}_windows_below_random"] = float(np.mean(pm < rand))
        mx = [max(float(np.max(LM[k][r_][:5])) for r_ in rnd(LM[k], "del")) for k in lneg]
        corr["artefact_negatives"] = {"n": len(lneg), "max_p_any_random_local_mean_mask_le_25pct_median": float(np.median(mx)),
                                      "windows_pushed_over_0.5": int(sum(v >= 0.5 for v in mx)),
                                      "max": float(max(mx))}
        aud["corrected_local_mean_deletion"] = corr
    c.res["audit"] = aud
    print(jdump(aud))


def read_rows_csv(path):
    import csv as _csv
    return list(_csv.DictReader(path.open(encoding="utf-8")))


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--stage", action="append", default=[])
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase8")
    c = Ctx(cfg)
    for st in args.stage:
        t0 = time.perf_counter()
        with ExperimentRun(cfg, f"p8_{st}", tags={"phase": "8", "stage": st}) as run:
            globals()[f"stage_{st}"](c)
            c.res.setdefault("timings_s", {})[st] = round(time.perf_counter() - t0, 1)
            c.save()
            run.log_params({"stage": st})
        print(f"stage {st}: {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
