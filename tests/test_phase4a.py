"""Phase 4A tests: eligibility/label policy, test isolation, grouped evaluation, classifiers, thresholds,
metrics, bootstrap, reproducibility, experiment logging and HDF5 alignment (synthetic data only)."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from oceansentinel.embed.store import EmbeddingStore
from oceansentinel.train import baselines as B
from oceansentinel.train.data import TestSetAccessError, audit, load_dev
from oceansentinel.train.eligibility import recording_table, window_status, window_statuses
from oceansentinel.utils.config import load_config

REPO = Path(__file__).resolve().parents[1]
TASKS = load_config(root=REPO, overrides=["configs/training.yaml", "configs/datasets.yaml", "configs/preprocess.yaml",
                                          "configs/models.yaml"]).get("training.tasks")


def row(status="positive", labels="toothed_whale", src="orcasound_podcast", split="train", unc=False):
    return {"label_status": status, "labels": labels, "source_dataset": src, "split": split, "uncertain": unc}


# ---------------- eligibility / label policy ----------------

def test_srkw_detection_rules():
    t = TASKS["srkw_detection"]
    assert window_status(row(), "srkw_detection", t) == ("positive", "toothed_whale")
    assert window_status(row(unc=True), "srkw_detection", t)[0] == "positive"          # confirmed call stays positive
    assert window_status(row("negative", ""), "srkw_detection", t) == ("negative", "no_toothed_whale")
    assert window_status(row("negative", "", unc=True), "srkw_detection", t)[0] == "uncertain"   # never a negative
    assert window_status(row("partial", ""), "srkw_detection", t)[0] == "partial_positive"
    assert window_status(row("uncertain", ""), "srkw_detection", t)[0] == "uncertain"
    assert window_status(row("positive", "baleen_whale", "orcasound_humpback"), "srkw_detection", t)[0] == "not_applicable"
    assert window_status(row("unannotated", "", "orcasound_humpback"), "srkw_detection", t)[0] == "not_applicable"


def test_call_species_rules_and_unannotated_gaps():
    t = TASKS["call_species"]
    assert window_status(row("positive", "baleen_whale", "orcasound_humpback"), "call_species", t) == ("positive", "baleen_whale")
    assert window_status(row("unannotated", "", "orcasound_humpback"), "call_species", t)[0] == "unannotated"
    assert window_status(row("positive", "baleen_whale", "orcasound_humpback", unc=True), "call_species", t)[0] == "uncertain"
    assert window_status(row("negative", ""), "call_species", t)[0] == "not_applicable"   # SRKW negative is not a humpback negative
    assert window_status(row("positive", "baleen_whale|toothed_whale"), "call_species", t)[0] == "excluded"


def test_unknown_unlabeled_weak_and_unsupported():
    for task in ("srkw_detection", "call_species", "vessel_recording"):
        assert window_status(row("unknown_holdout", "sperm_whale_novel", "orcasound_sperm_whale", "unknown_eval"),
                             task, TASKS[task])[0] == "unknown_eval"
        assert window_status(row("unlabeled", "unlabeled", "mbari_pacific_sound", "unlabeled"), task,
                             TASKS[task])[0] == "unlabeled_exploratory"
    assert window_status(row("weak", "vessel", "orcasound_vessels"), "vessel_recording", TASKS["vessel_recording"])[0] == "weak"
    assert window_status(row("weak", "vessel", "orcasound_vessels"), "srkw_detection", TASKS["srkw_detection"])[0] == "not_applicable"
    assert window_status(row(), "humpback_detection", TASKS["humpback_detection"])[0] == "excluded"


def test_vessel_recording_bags():
    meta = {"recording_id": np.array(["v", "v", "p", "h", "s"], dtype=object),
            "label_status": np.array(["weak", "weak", "negative", "unannotated", "unknown_holdout"], dtype=object),
            "split": np.array(["train", "train", "train", "val", "unknown_eval"], dtype=object),
            "group_id": np.array(["g1", "g1", "g2", "g3", "g4"], dtype=object),
            "source_dataset": np.array(["orcasound_vessels"] * 2 + ["orcasound_podcast", "orcasound_humpback",
                                                                    "orcasound_sperm_whale"], dtype=object)}
    tab = {t["recording_id"]: t for t in recording_table(meta, TASKS["vessel_recording"])}
    assert (tab["v"]["status"], tab["v"]["label"], tab["v"]["n_windows"]) == ("positive", "vessel", 2)
    assert tab["p"]["label"] == "other" and "unverified" in tab["p"]["negative_reliability"]
    assert tab["s"]["status"] == "unknown_eval"


def test_window_statuses_vectorised_matches_scalar():
    meta = {k: np.array(v, dtype=object) for k, v in {
        "window_id": ["a", "b"], "label_status": ["positive", "negative"], "labels": ["toothed_whale", ""],
        "split": ["train", "val"], "source_dataset": ["orcasound_podcast"] * 2, "uncertain": [False, True]}.items()}
    st, lab = window_statuses(meta, "srkw_detection", TASKS["srkw_detection"])
    assert st.tolist() == ["positive", "uncertain"] and lab.tolist() == ["toothed_whale", ""]


# ---------------- test isolation ----------------

def test_test_split_cannot_be_loaded(tmp_path):
    with pytest.raises(TestSetAccessError):
        load_dev(tmp_path, ("train", "test"))
    assert load_dev(tmp_path, ("train",))["layers"] == {}


# ---------------- grouped folds ----------------

def _data(n_groups=12, per=20, seed=0, sep=2.0):
    rng = np.random.default_rng(seed)
    X, y, g = [], [], []
    for k in range(n_groups):
        lab = k % 2
        offset = rng.standard_normal(8) * 0.5          # group (recording) identity effect
        X.append(rng.standard_normal((per, 8)) + offset + lab * sep)
        y += [lab] * per
        g += [f"g{k}"] * per
    return np.concatenate(X), np.array(y), np.array(g)


def test_grouped_folds_never_split_groups():
    X, y, g = _data()
    folds = B.grouped_folds(y, g, 5, 1)
    for tr, te in folds:
        assert not set(g[tr]) & set(g[te])
    comp = B.fold_composition(y, g, folds)
    assert sum(c["heldout_windows"] for c in comp) == len(y)


# ---------------- classifiers / early stopping / class weights ----------------

@pytest.mark.parametrize("factory", [lambda: B.LogReg(0.1, "balanced"), lambda: B.SVMScore(0.01, "balanced"),
                                     lambda: B.TorchMLP(16, max_epochs=60, patience=5)])
def test_classifiers_learn_separable_data(factory):
    X, y, g = _data(sep=3.0)
    m = factory().fit(X, y, g)
    p = m.predict_proba(X)
    assert p.shape == (len(y), 2) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert (p.argmax(1) == y).mean() > 0.9


def test_mlp_early_stopping_and_reproducibility():
    X, y, g = _data(sep=0.3, seed=3)
    a = B.TorchMLP(32, max_epochs=300, patience=5, seed=1).fit(X, y, g)
    b = B.TorchMLP(32, max_epochs=300, patience=5, seed=1).fit(X, y, g)
    assert a.epochs_run < 300 and a.best_epoch <= a.epochs_run      # stopped early on the group-held-out split
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))      # same seed -> same model


def test_class_weights_balanced():
    from sklearn.utils.class_weight import compute_class_weight

    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=np.array([0] * 30 + [1] * 10))
    assert w[1] == pytest.approx(3 * w[0]) and w.mean() == pytest.approx(1.33, abs=0.01)


# ---------------- thresholds, metrics, bootstrap ----------------

def test_threshold_selection():
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.linspace(0, 0.3, 50), np.linspace(0.35, 1, 50)])
    t, f = B.best_threshold(y, s)
    assert 0.3 < t <= 0.35 + 1e-9 and f == 1.0
    t2, _ = B.best_threshold(y, np.where(y == 1, 0.999, 0.001))
    assert 0.05 <= t2 <= 0.95                                         # never outside the allowed range


def test_binary_metrics_values():
    y = np.array([0, 0, 1, 1])
    m = B.binary_metrics(y, np.array([0.1, 0.6, 0.7, 0.9]), 0.5)
    assert m["confusion"] == [[1, 1], [0, 2]] and m["per_class"]["pos"]["precision"] == pytest.approx(2 / 3)
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0 and 0 <= m["ece"] <= 1
    assert "ece" not in B.binary_metrics(y, np.array([0.1, 0.6, 0.7, 0.9]), 0.5, calibrated=False)


def test_group_bootstrap_resamples_groups_and_skips_single_class():
    y = np.array([0] * 10 + [1] * 10)
    g = np.array(["a"] * 10 + ["b"] * 10)
    s = np.where(y == 1, 0.9, 0.1)
    r = B.group_bootstrap(lambda i: B.safe_ap(y[i], s[i]), g, n=200)
    assert r["groups"] == 2 and (r["ci95"] is None or r["ci95"] == [1.0, 1.0])  # half the replicates lack a class
    many = np.repeat(np.arange(10), 4).astype(str)
    yy = np.tile([0, 1], 20)
    r2 = B.group_bootstrap(lambda i: float(yy[i].mean()), many, n=300, seed=1)
    assert r2["groups"] == 10 and r2["ci95"][0] <= 0.5 <= r2["ci95"][1]
    with pytest.raises(ValueError):
        B.safe_f1(np.zeros(3, int), np.zeros(3, bool))


# ---------------- end-to-end task runner ----------------

def _td(seed=0):
    X, y, g = _data(n_groups=16, seed=seed)
    split = np.where(np.isin(g, [f"g{k}" for k in range(12)]), "train", "val")
    return B.TaskData(X, np.where(y == 1, "pos", "neg"), g, split, np.array([f"w{i}" for i in range(len(y))]))


def test_run_binary_task_selection_and_reproducibility():
    cfg = load_config(root=REPO, overrides=["configs/training.yaml", "configs/datasets.yaml", "configs/preprocess.yaml",
                                            "configs/models.yaml"]).get("training")
    grid = B.model_grid(cfg["models"], ("logreg", "linear_svm"))
    a = B.run_binary_task(_td(), "pos", grid, cfg["cv"], {"n": 200, "seed": 1})
    b = B.run_binary_task(_td(), "pos", grid, cfg["cv"], {"n": 200, "seed": 1})
    assert a["selected"] == b["selected"] and a["val"]["macro_f1"] == b["val"]["macro_f1"]
    assert a["selected"]["model"] == "logreg"            # separable data: tie -> simplest family
    assert a["val"]["macro_f1"] > 0.9 and a["val_groups"] == 4


def test_run_binary_task_falls_back_when_cv_impossible():
    td = _td()
    ytr_groups = np.unique(td.groups[(td.split == "train") & (td.y == "pos")])
    keep = ~((td.split == "train") & (td.y == "pos") & ~np.isin(td.groups, ytr_groups[:1]))
    td = B.TaskData(td.X[keep], td.y[keep], td.groups[keep], td.split[keep], td.ids[keep])   # 1 positive train group
    cfg = load_config(root=REPO, overrides=["configs/training.yaml", "configs/datasets.yaml", "configs/preprocess.yaml",
                                            "configs/models.yaml"]).get("training")
    default = ("logreg", {"C": 0.1}, lambda: B.LogReg(0.1, "balanced"))
    r = B.run_binary_task(td, "pos", B.model_grid(cfg["models"], ("logreg",)), cfg["cv"], {"n": 100, "seed": 1},
                          default=default)
    assert r["selected"]["cv_possible"] is False and r["selected"]["threshold"] == 0.5


# ---------------- HDF5 alignment audit ----------------

def test_audit_detects_alignment_and_mismatch(tmp_path):
    cols = ["window_id", "recording_id", "start_s", "end_s", "labels", "label_status", "split", "group_id",
            "original_labels", "uncertain", "source_dataset"]
    rows = [dict(zip(cols, [f"r1#{i}", "r1", str(i * 2.5), str(i * 2.5 + 5), "", "negative", "train", "g1", "", "False",
                            "orcasound_podcast"])) for i in range(3)]
    wm = tmp_path / "w.csv.gz"
    with gzip.open(wm, "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    rc = tmp_path / "recordings.csv"
    rc.write_text("recording_id,split,group_id,recording_date,site_id\nr1,train,g1,2019-07-05,orcasound_lab\n")
    meta_cols = {c: "str" for c in ("window_id", "labels", "label_status", "split", "group_id", "original_labels",
                                    "source_dataset")} | {"uncertain": "bool"}
    emb = tmp_path / "emb"
    with EmbeddingStore(emb / "train.h5", "w", attrs={"backbone": "x", "embedding_dim": 2}, meta_columns=meta_cols) as st:
        st.append(np.zeros((3, 2)), "r1", [0, 2.5, 5], [5, 7.5, 10],
                  meta={c: [r[c] if c != "uncertain" else False for r in rows] for c in meta_cols})
    a = audit(tmp_path, emb, wm, rc, {"srkw_detection": TASKS["srkw_detection"]})
    assert a["checks"]["all_aligned"] is False and a["checks"]["missing_file"] == 4   # other splits absent
    assert a["checks"]["duplicate_window_ids"] == 0 and a["checks"]["manifest_windows_without_embedding"] == 0
    assert a["splits"]["train"]["tasks"]["srkw_detection"]["trainable_classes"] == {"no_toothed_whale": 3}
    rc.write_text("recording_id,split,group_id,recording_date,site_id\nr1,val,g1,2019-07-05,orcasound_lab\n")
    b = audit(tmp_path, emb, wm, rc, {"srkw_detection": TASKS["srkw_detection"]})
    assert b["checks"]["recording_split_or_group_mismatch"] == 3


# ---------------- experiment logging ----------------

def test_experiment_logging_records_phase4a_fields(cfg):
    from oceansentinel.utils.tracking import ExperimentRun

    with ExperimentRun(cfg, "p4a_unit", tags={"phase": "4A"}) as run:
        run.log_params({"backbone": "perch", "task": "srkw_detection", "policy": "lp1.0", "selected": {"model": "logreg"}})
        run.log_metrics({"val_macro_f1": 0.8}, split="val")
    rec = json.loads((run.dir / "run.json").read_text())
    assert rec["params"]["policy"] == "lp1.0" and rec["final_metrics"]["val/val_macro_f1"] == 0.8
    assert rec["seed"] == 42 and rec["status"] == "completed"
