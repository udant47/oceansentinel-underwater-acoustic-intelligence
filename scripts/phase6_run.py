"""Phase 6: window predictions -> SRKW events + unfamiliar segments, event-level evaluation.

Stages:
  predict_dev   frozen predictions for val / unknown_eval / unlabeled inference windows (+ reproduction check)
  grid          temporal parameter grid on val (recording-group aware), selection, stability
  freeze        write the frozen configuration and its SHA-256 hash
  final_test    test predictions + events + metrics, once, with the frozen configuration (hash verified)
  figures       report figures from val (and test summary)
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _common import base_parser, init  # noqa: E402

from oceansentinel.events.matching import evaluate, merge_into_bouts  # noqa: E402
from oceansentinel.events.predictions import COLUMNS, FrozenPredictor, predict_store  # noqa: E402
from oceansentinel.events.segmentation import (POS, SegParams, flag_overlaps, segment_recording,  # noqa: E402
                                               unfamiliar_segments)
from oceansentinel.train import baselines as B  # noqa: E402
from oceansentinel.utils.tracking import ExperimentRun  # noqa: E402

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml", "configs/training.yaml",
           "configs/openset.yaml", "configs/events.yaml"]


class Ctx:
    def __init__(self, cfg):
        self.cfg, self.E, self.T = cfg, cfg.get("events"), cfg.get("training")
        self.out = cfg.root / self.E["output_dir"]
        self.rep = cfg.root / self.E["reports_dir"]
        for p in (self.out / "window_predictions", self.out / "events", self.out / "figures", self.rep):
            p.mkdir(parents=True, exist_ok=True)
        self.recs = {r["recording_id"]: r for r in csv.DictReader((cfg.root / "data/manifests/recordings.csv").open(encoding="utf-8"))}
        self.anns = defaultdict(list)
        for a in csv.DictReader((cfg.root / "data/manifests/annotations.csv").open(encoding="utf-8")):
            self.anns[a["recording_id"]].append(a)
        self.path = self.rep / "phase6_results.json"
        self.res = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self):
        self.path.write_text(json.dumps(self.res, indent=1, default=str), encoding="utf-8")

    def predictor(self):
        days = {k: v["recording_date"] for k, v in self.recs.items()}
        return FrozenPredictor(self.cfg.root, self.cfg.root / self.cfg.get("models.embeddings_dir") / "perch",
                               self.T["tasks"]["srkw_detection"], days)


def write_rows(path: Path, rows, cols):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def by_recording(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["recording_id"]].append(r)
    res = {}
    for rid, rs in out.items():
        rs.sort(key=lambda r: float(r["start_s"]))
        st = np.array([float(r["start_s"]) for r in rs])
        if np.any(np.diff(st) <= 0):
            raise ValueError(f"{rid}: duplicate or unsorted window timestamps")
        res[rid] = {"start": st, "state": np.array([r["state"] for r in rs], dtype=object),
                    "p": np.array([float(r["p_srkw"]) for r in rs]), "unf": np.array([float(r["unfamiliarity"]) for r in rs]),
                    "group": rs[0]["group_id"], "source": rs[0]["source_dataset"]}
    return res


def ground_truth(c: Ctx, split: str):
    """Evaluated recordings = Pod.Cast recordings of ``split`` annotated for SRKW calls (lp1.0 eligible)."""
    gtc, ign, hours = {}, {}, {}
    for rid, r in c.recs.items():
        if r["split"] != split or r["source_dataset"] != "orcasound_podcast" or r["annotation_scope"] != "srkw_call" or r["exclusion_reason"]:
            continue
        hours[rid] = float(r["duration_seconds"]) / 3600
        calls, unc = [], []
        for a in c.anns.get(rid, []):
            if not a["start_s"]:
                continue
            iv = (float(a["start_s"]), float(a["end_s"]))
            if a["mapped_label"] == "toothed_whale" and not a["exclusion_reason"]:
                calls.append(iv)
            elif a["exclusion_reason"] or a["confidence"] == "human_uncertain":
                unc.append(iv)
        gtc[rid], ign[rid] = sorted(calls), sorted(unc)
    bouts = {k: merge_into_bouts(v, c.E["ground_truth"]["bout_gap_s"]) for k, v in gtc.items()}
    return gtc, bouts, ign, hours


def run_segmentation(recs, prm: SegParams):
    events, segs = [], []
    for rid, d in recs.items():
        ev = segment_recording(rid, d["start"], d["state"], d["p"], d["unf"], prm)
        sg = unfamiliar_segments(rid, d["start"], d["state"], d["unf"], prm.window_s)
        flag_overlaps(ev, sg)
        events += ev
        segs += sg
    return events, segs


def score(events, gt, ign, hours, thresholds, frac):
    pred = defaultdict(list)
    for e in events:
        pred[e.recording_id].append((e.start_s, e.end_s))
    return {str(t): evaluate(pred, gt, hours, t, ign, frac) for t in thresholds}


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not str(k).startswith("_")}
    return x


# ----------------------------------------------------------------------------- stages

def stage_predict_dev(c: Ctx):
    pr = c.predictor()
    emb = c.cfg.root / c.E["embeddings_dir"]
    counts = {}
    for split in c.E["splits_dev"]:
        rows = predict_store(pr, emb / f"{split}.h5")
        write_rows(c.out / "window_predictions" / f"{split}.csv.gz", rows, COLUMNS)
        counts[split] = {"windows": len(rows), "recordings": len({r["recording_id"] for r in rows}),
                         "states": dict(Counter(r["state"] for r in rows))}
    # reproduction check: the same frozen predictor on the Phase 3 val windows must give Phase 5's val states
    p5 = json.loads((c.cfg.root / "outputs/reports/phase5/phase5_results.json").read_text())["develop"]["val_policy_states"]
    rows = predict_store(pr, c.cfg.root / c.cfg.get("models.embeddings_dir") / "perch" / "val.h5")
    from oceansentinel.train.eligibility import window_status
    tcs = c.T["tasks"]["srkw_detection"]
    with gzip.open(c.cfg.root / "data/processed/windows/train_5s.csv.gz", "rt", encoding="utf-8") as fh:
        man = {r["window_id"]: r for r in csv.DictReader(fh)}
    got = Counter()
    for r in rows:
        st, _ = window_status(man[r["window_id"]], "srkw_detection", tcs)
        if st in ("positive", "negative"):
            got[("known_val_srkw" if st == "positive" else "known_val_no_call", r["state"])] += 1
    exp = {(k, s): v for k, d in p5.items() if k in ("known_val_srkw", "known_val_no_call") for s, v in d.items() if v}
    counts["phase5_reproduction"] = {"match": dict(got) == exp, "expected": {f"{a}|{b}": v for (a, b), v in exp.items()},
                                     "got": {f"{a}|{b}": v for (a, b), v in got.items()}}
    counts["knn_reference_windows"] = pr.n_reference
    counts["temperature"] = pr.temperature
    c.res["predict_dev"] = counts
    print(json.dumps(counts, indent=1)[:2000])


def grid_params(c: Ctx):
    g = c.E["grid"]
    for mp, lb, ng, sh, md in itertools.product(g["min_positive_windows"], g["max_lowconf_bridge"], g["max_negative_gap"],
                                                 g["boundary_shrink_s"], g["min_duration_s"]):
        yield SegParams(mp, lb, ng, sh, md, c.E["extend_with_lowconf_edges"], c.E["window_s"])


def complexity(p: SegParams) -> tuple:
    return (p.max_lowconf_bridge + p.max_negative_gap, -p.min_positive_windows, p.min_duration_s, p.boundary_shrink_s)


def stage_grid(c: Ctx):
    rows = read_rows(c.out / "window_predictions" / "val.csv.gz")
    recs = by_recording(rows)
    gtc, bouts, ign, hours = ground_truth(c, "val")
    recs_eval = {k: v for k, v in recs.items() if k in hours}
    missing = sorted(set(hours) - set(recs))
    thr = c.E["matching"]["iou_thresholds"]
    prim = str(c.E["matching"]["primary_iou"])
    frac = c.E["ground_truth"]["ignore_overlap_fraction"]
    results = []
    t0 = time.perf_counter()
    for prm in grid_params(c):
        ev, _ = run_segmentation(recs_eval, prm)
        sb = score(ev, bouts, ign, hours, thr, frac)
        sc = score(ev, gtc, ign, hours, thr, frac)
        results.append({"params": prm.__dict__, "key": prm.key(), "n_events": len(ev),
                        "bouts": {t: strip(v) for t, v in sb.items()}, "calls": {t: strip(v) for t, v in sc.items()}})
    grid_s = time.perf_counter() - t0
    best_f1 = max(r["bouts"][prim]["f1"] for r in results)
    tol = c.E["selection"]["tie_tolerance"]
    near = [r for r in results if r["bouts"][prim]["f1"] >= best_f1 - tol]
    near.sort(key=lambda r: (complexity(SegParams(**r["params"])), -r["bouts"][prim]["f1"]))
    chosen = near[0]
    # stability: leave-one-group-out on val groups (is the chosen config still within tolerance of the best?)
    group_of = {rid: recs[rid]["group"] for rid in recs_eval}
    groups = sorted(set(group_of.values()))
    logo = {}
    for g in groups:
        keep = {rid: h for rid, h in hours.items() if group_of.get(rid) != g}
        sub = {rid: recs_eval[rid] for rid in keep if rid in recs_eval}
        f1s = {}
        for r in results:
            prm = SegParams(**r["params"])
            ev, _ = run_segmentation(sub, prm)
            f1s[r["key"]] = score(ev, bouts, ign, keep, [float(prim)], frac)[prim]["f1"]
        best = max(f1s.values())
        logo[g] = {"chosen_f1": round(f1s[chosen["key"]], 4), "best_f1": round(best, 4),
                   "chosen_within_tolerance": f1s[chosen["key"]] >= best - tol,
                   "best_key": max(f1s, key=f1s.get)}
    # window-level reference on the same evaluated recordings (positives = windows overlapping a call >= 0.5 s)
    win = window_level_reference(c, rows, gtc, ign, hours)
    c.res["grid"] = {"n_configs": len(results), "seconds": round(grid_s, 1), "evaluated_recordings": len(hours),
                     "evaluated_hours": round(sum(hours.values()), 3), "gt_calls": sum(len(v) for v in gtc.values()),
                     "gt_bouts": sum(len(v) for v in bouts.values()), "uncertain_regions": sum(len(v) for v in ign.values()),
                     "val_groups": groups, "missing_predictions_for_recordings": missing,
                     "chosen": chosen, "best_f1_bouts_primary": best_f1, "near_ties": len(near),
                     "logo_stability": logo, "window_level_reference": win, "all": results}
    print("chosen", chosen["key"], json.dumps({k: round(chosen["bouts"][prim][k], 3) for k in ("precision", "recall", "f1", "fp_per_hour")}),
          "calls F1", round(chosen["calls"][prim]["f1"], 3), "LOGO", logo)


def window_level_reference(c, rows, gtc, ign, hours):
    """Window-level precision/recall of the same predictions on the evaluated recordings."""
    y, yhat = [], []
    for r in rows:
        rid = r["recording_id"]
        if rid not in hours:
            continue
        s, e = float(r["start_s"]), float(r["end_s"])
        ov = max([min(e, b) - max(s, a) for a, b in gtc[rid]] + [0.0])
        unc = any(min(e, b) - max(s, a) > 0 for a, b in ign[rid])
        if 0 < ov < 0.5 or (ov == 0 and unc):
            continue
        y.append(int(ov >= 0.5))
        yhat.append(int(r["state"] == POS))
    y, yhat = np.array(y), np.array(yhat)
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    return {"windows": int(len(y)), "precision": p, "recall": r_, "f1": 2 * p * r_ / (p + r_) if p + r_ else 0.0,
            "note": "inference-hop windows with >= 0.5 s call overlap = positive; ambiguous windows dropped; "
                    "positive prediction = state known_positive"}


def stage_freeze(c: Ctx):
    chosen = c.res["grid"]["chosen"]
    frozen = {"segmentation": chosen["params"], "matching": c.E["matching"], "ground_truth": c.E["ground_truth"],
              "classifier": "outputs/models/phase4b/perch_srkw_selected.joblib",
              "openset_policy": "outputs/models/phase5/openset_policy.joblib",
              "selected_on": "val only (test annotations unused)", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    blob = json.dumps(frozen, sort_keys=True).encode()
    h = hashlib.sha256(blob).hexdigest()
    (c.rep / "frozen_event_config.json").write_text(json.dumps({**frozen, "sha256": h}, indent=1), encoding="utf-8")
    c.res["frozen"] = {**frozen, "sha256": h}
    print("frozen", h)


def stage_final_test(c: Ctx):
    fz = json.loads((c.rep / "frozen_event_config.json").read_text())
    h = fz.pop("sha256")
    assert hashlib.sha256(json.dumps(fz, sort_keys=True).encode()).hexdigest() == h, "frozen config changed"
    if (c.out / "events" / "test_events.csv.gz").exists():
        raise RuntimeError("test events already exist: the event-level test evaluation runs once")
    pr = c.predictor()
    rows = predict_store(pr, c.cfg.root / c.E["embeddings_dir"] / "test.h5")
    write_rows(c.out / "window_predictions" / "test.csv.gz", rows, COLUMNS)
    recs = by_recording(rows)
    gtc, bouts, ign, hours = ground_truth(c, "test")
    prm = SegParams(**fz["segmentation"])
    ev_all, sg_all = run_segmentation(recs, prm)
    ev = [e for e in ev_all if e.recording_id in hours]
    thr = fz["matching"]["iou_thresholds"]
    frac = fz["ground_truth"]["ignore_overlap_fraction"]
    sb, sc = score(ev, bouts, ign, hours, thr, frac), score(ev, gtc, ign, hours, thr, frac)
    prim = str(fz["matching"]["primary_iou"])
    group_of = {rid: recs[rid]["group"] for rid in hours if rid in recs}
    per = sb[prim]["per_recording"]
    gids = np.array([group_of[r] for r in per])
    tps = np.array([per[r]["tp"] for r in per]); fps = np.array([per[r]["fp"] for r in per]); fns = np.array([per[r]["fn"] for r in per])

    def f1(i):
        t, p, n = tps[i].sum(), fps[i].sum(), fns[i].sum()
        return 2 * t / (2 * t + p + n) if (2 * t + p + n) else float("nan")

    ci = B.group_bootstrap(f1, gids, 2000, 7)
    _save_events(c, "test", ev_all, sg_all)
    c.res["final_test"] = {"config_sha256": h, "windows": len(rows), "recordings": len(recs),
                           "evaluated_recordings": len(hours), "hours": round(sum(hours.values()), 3),
                           "gt_bouts": sum(len(v) for v in bouts.values()), "gt_calls": sum(len(v) for v in gtc.values()),
                           "events_all_recordings": len(ev_all), "events_evaluated": len(ev),
                           "unfamiliar_segments": len(sg_all),
                           "bouts": {t: strip(v) for t, v in sb.items()}, "calls": {t: strip(v) for t, v in sc.items()},
                           "bouts_primary_f1_group_ci": ci, "test_groups": sorted(set(group_of.values())),
                           "window_level_reference": window_level_reference(c, rows, gtc, ign, hours),
                           "_onset": sb[prim]["_onset"], "_offset": sb[prim]["_offset"], "_iou": sb[prim]["_iou"]}
    print(json.dumps({k: (round(sb[k]["precision"], 3), round(sb[k]["recall"], 3), round(sb[k]["f1"], 3)) for k in sb}), ci)


def _save_events(c, split, ev, sg):
    write_rows(c.out / "events" / f"{split}_events.csv.gz", [e.to_row() for e in ev],
               list(ev[0].to_row().keys()) if ev else ["recording_id"])
    write_rows(c.out / "events" / f"{split}_unfamiliar_segments.csv.gz", [s.__dict__ for s in sg],
               list(sg[0].__dict__.keys()) if sg else ["recording_id"])


def stage_dev_events(c: Ctx):
    """Apply the frozen configuration to all dev splits and save event / unfamiliar-segment datasets."""
    fz = json.loads((c.rep / "frozen_event_config.json").read_text())
    prm = SegParams(**fz["segmentation"])
    out = {}
    for split in c.E["splits_dev"]:
        recs = by_recording(read_rows(c.out / "window_predictions" / f"{split}.csv.gz"))
        ev, sg = run_segmentation(recs, prm)
        _save_events(c, split, ev, sg)
        out[split] = {"recordings": len(recs), "events": len(ev), "unfamiliar_segments": len(sg),
                      "events_overlapping_unfamiliar": sum(e.stats["overlaps_unfamiliar"] for e in ev),
                      "unfamiliar_seconds": round(sum(s.end_s - s.start_s for s in sg), 1),
                      "events_by_source": dict(Counter(recs[e.recording_id]["source"] for e in ev)),
                      "segments_by_source": dict(Counter(recs[s.recording_id]["source"] for s in sg))}
    c.res["dev_events"] = out
    print(json.dumps(out, indent=1))


def stage_figures(c: Ctx):
    import matplotlib.patches as mpatches

    fz = json.loads((c.rep / "frozen_event_config.json").read_text())
    prm = SegParams(**fz["segmentation"])
    rows = read_rows(c.out / "window_predictions" / "val.csv.gz")
    recs = by_recording(rows)
    gtc, bouts, ign, hours = ground_truth(c, "val")
    ev, sg = run_segmentation({k: v for k, v in recs.items() if k in hours}, prm)
    prim = float(fz["matching"]["primary_iou"])
    figs = c.out / "figures"
    from oceansentinel.events.matching import match, iou
    # pick examples (val only)
    cases = {}
    for rid in hours:
        pe = [(e.start_s, e.end_s) for e in ev if e.recording_id == rid]
        m = match(pe, bouts[rid], prim)
        if m and "correct" not in cases:
            cases["correct"] = rid
        if len(m) < len(bouts[rid]) and "missed" not in cases:
            cases["missed"] = rid
        if len(m) < len(pe) and "false_positive" not in cases:
            cases["false_positive"] = rid
        if any(e.stats["overlaps_unfamiliar"] for e in ev if e.recording_id == rid) and "unfamiliar_overlap" not in cases:
            cases["unfamiliar_overlap"] = rid
    colors = {"known_positive": "#d62728", "known_negative": "#1f77b4", "low_confidence": "#ff7f0e",
              "potentially_unfamiliar": "#9467bd"}
    for name, rid in cases.items():
        d = recs[rid]
        fig, ax = plt.subplots(4, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 2, 0.6, 1.2]})
        x = d["start"] + 2.5
        ax[0].plot(x, d["p"], ".-", lw=0.8)
        ax[0].axhline(0.5, color="k", lw=0.6, ls="--")
        ax[0].axhspan(0.5 - 0.222, 0.5 + 0.222, color="orange", alpha=0.12, label="low-confidence band")
        ax[0].set_ylabel("p(SRKW)"), ax[0].legend(fontsize=7, loc="upper right")
        ax[1].plot(x, d["unf"], ".-", color="#9467bd", lw=0.8)
        ax[1].axhline(0.640, color="k", lw=0.6, ls="--", label="unfamiliar threshold 0.640")
        ax[1].set_ylabel("kNN distance"), ax[1].legend(fontsize=7, loc="upper right")
        for s, st in zip(d["start"], d["state"]):
            ax[2].add_patch(mpatches.Rectangle((s + 2, 0), 1, 1, color=colors[st]))
        ax[2].set_yticks([]), ax[2].set_ylabel("state")
        ax[2].legend(handles=[mpatches.Patch(color=v, label=k) for k, v in colors.items()], fontsize=6, ncol=4, loc="upper right")
        for a, b in gtc[rid]:
            ax[3].add_patch(mpatches.Rectangle((a, 0.7), b - a, 0.25, color="green"))
        for a, b in bouts[rid]:
            ax[3].add_patch(mpatches.Rectangle((a, 0.4), b - a, 0.25, color="darkgreen"))
        for e in ev:
            if e.recording_id == rid:
                ax[3].add_patch(mpatches.Rectangle((e.start_s, 0.1), e.end_s - e.start_s, 0.25, color="red"))
        for a, b in ign[rid]:
            ax[3].add_patch(mpatches.Rectangle((a, 0.7), b - a, 0.25, color="grey", alpha=0.5))
        ax[3].set_yticks([0.22, 0.52, 0.82], ["predicted events", "GT bouts", "GT calls / ? (grey)"], fontsize=7)
        ax[3].set_ylim(0, 1)
        ax[3].set_xlabel("time in recording (s)")
        ax[0].set_title(f"{name.replace('_', ' ')} example - {rid.split(':')[1]}", fontsize=9)
        fig.tight_layout()
        fig.savefig(figs / f"example_{name}.png", dpi=120)
        plt.close(fig)
    # grid PR comparison
    G = c.res["grid"]["all"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for t, mk in (("0.1", "o"), ("0.3", "s"), ("0.5", "^")):
        ax.scatter([r["bouts"][t]["recall"] for r in G], [r["bouts"][t]["precision"] for r in G], s=10, marker=mk, alpha=0.5, label=f"IoU>={t}")
    ch = c.res["grid"]["chosen"]
    ax.scatter([ch["bouts"]["0.3"]["recall"]], [ch["bouts"]["0.3"]["precision"]], s=120, facecolors="none", edgecolors="k", label="selected")
    ax.set_xlabel("event recall (val, bouts)"), ax.set_ylabel("event precision"), ax.legend(fontsize=7)
    ax.set_title("Temporal configurations (108) on val")
    fig.tight_layout()
    fig.savefig(figs / "grid_precision_recall.png", dpi=120)
    plt.close(fig)
    # IoU and onset/offset distributions (val, chosen) + test if available
    pe = defaultdict(list)
    for e in ev:
        pe[e.recording_id].append((e.start_s, e.end_s))
    r = evaluate(pe, bouts, hours, prim, ign, fz["ground_truth"]["ignore_overlap_fraction"])
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[0].hist(r["_iou"], bins=20, range=(0, 1)), ax[0].set_title("IoU of matched events (val)"), ax[0].set_xlabel("IoU")
    ax[1].hist(r["_onset"], bins=20), ax[1].set_title("onset error (s, pred - GT)")
    ax[2].hist(r["_offset"], bins=20), ax[2].set_title("offset error (s, pred - GT)")
    fig.tight_layout()
    fig.savefig(figs / "iou_onset_offset_val.png", dpi=120)
    plt.close(fig)
    # per-recording performance (val)
    per = r["per_recording"]
    ks = sorted(per, key=lambda k: -(per[k]["tp"] + per[k]["fn"]))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    xs = np.arange(len(ks))
    ax.bar(xs - 0.25, [per[k]["tp"] for k in ks], 0.25, label="TP")
    ax.bar(xs, [per[k]["fn"] for k in ks], 0.25, label="FN")
    ax.bar(xs + 0.25, [per[k]["fp"] for k in ks], 0.25, label="FP")
    ax.set_xticks(xs, [k.split("/")[-1][:18] for k in ks], rotation=70, fontsize=6)
    ax.set_ylabel("events"), ax.legend(fontsize=7), ax.set_title("Per-recording event outcomes (val, bouts, IoU>=0.3)")
    fig.tight_layout()
    fig.savefig(figs / "per_recording_val.png", dpi=120)
    plt.close(fig)
    c.res["figures"] = {"examples": cases, "files": sorted(p.name for p in figs.glob("*.png"))}


STAGES = ["predict_dev", "grid", "freeze", "dev_events", "figures"]


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--stage", action="append", default=[])
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase6")
    c = Ctx(cfg)
    for st in args.stage or STAGES:
        t0 = time.perf_counter()
        with ExperimentRun(cfg, f"p6_{st}", tags={"phase": "6", "stage": st}) as run:
            globals()[f"stage_{st}"](c)
            c.res.setdefault("timings_s", {})[st] = round(time.perf_counter() - t0, 1)
            c.save()
            run.log_params({"stage": st, "config": "configs/events.yaml"})
            run.log_artifact(c.path, "results")
        print(f"stage {st}: {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
