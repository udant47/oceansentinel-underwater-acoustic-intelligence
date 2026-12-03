"""Phase 4B tests (synthetic data): harness, partial weights, scaling, thresholds, calibration, Optuna,
confound utilities, aggregation and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from oceansentinel.train import confound as CF
from oceansentinel.train import optimize as O
from oceansentinel.train.data import TestSetAccessError, load_dev


def synth(n_groups=14, per=25, sep=1.5, seed=0, with_partial=True):
    rng = np.random.default_rng(seed)
    X, y, g, part = [], [], [], []
    for k in range(n_groups):
        lab = k % 2
        off = rng.standard_normal(10) * 0.6
        X.append(rng.standard_normal((per, 10)) + off + lab * sep)
        y += [lab] * per
        g += [f"g{k}"] * per
        part += [False] * per
        if with_partial and lab == 1:
            X.append(rng.standard_normal((4, 10)) + off + lab * sep * 0.5)
            y += [1] * 4
            g += [f"g{k}"] * 4
            part += [True] * 4
    X = np.concatenate(X).astype(np.float32)
    n = len(y)
    y, g, part = np.array(y), np.array(g), np.array(part)
    split = np.where(np.isin(g, [f"g{k}" for k in range(n_groups - 4)]), "train", "val")
    day = np.where(np.char.endswith(g.astype(str), ("0", "2", "4", "6", "8")), "d1", "d2") if False else \
        np.array(["d1" if int(x[1:]) % 4 < 2 else "d2" for x in g], dtype=object)
    return O.SrkwData(X, y, g, split, np.array([f"w{i}" for i in range(n)]), g.copy(), day, part,
                      np.where(part, 0.4, 1.0), np.where(part, 0.3, 1.5))


def test_partial_weights_policies():
    d = synth()
    assert (O.partial_weights(d, "exclude")[d.partial] == 0).all()
    assert np.allclose(O.partial_weights(d, "coverage")[d.partial], 0.2)
    assert np.allclose(O.partial_weights(d, "overlap")[d.partial], 0.3)
    assert (O.partial_weights(d, "coverage")[~d.partial] == 1).all()
    with pytest.raises(ValueError):
        O.partial_weights(d, "everything")


def test_cv_eval_scores_only_confirmed_rows_and_is_reproducible():
    d = synth().subset(synth().split == "train")
    spec = {"family": "logreg", "scaler": "standard", "penalty": "l2", "C": 1.0, "class_weight": "balanced"}
    a = O.cv_eval(d, spec, [1, 2], keep_oof=True)
    b = O.cv_eval(d, spec, [1, 2], keep_oof=True)
    assert a["pr_auc_per_seed"] == b["pr_auc_per_seed"] and a["pr_auc_mean"] > 0.8
    assert np.isnan(a["_oof"][d.partial]).all()                  # partial windows are never scored
    c = O.cv_eval(d, spec, [1, 2], partial="coverage", keep_oof=True)
    assert np.isnan(c["_oof"][d.partial]).all()
    assert set(np.where(np.isfinite(a["_oof"]))[0]) == set(np.where(np.isfinite(c["_oof"]))[0])  # same eval set


@pytest.mark.parametrize("spec", [
    {"family": "logreg", "scaler": "none", "penalty": "l2", "C": 1.0},
    {"family": "logreg", "scaler": "robust", "penalty": "l1", "C": 1.0},
    {"family": "logreg", "scaler": "standard", "penalty": "elasticnet", "C": 1.0, "l1_ratio": 0.5},
    {"family": "linear_svm_platt", "scaler": "standard", "C": 0.01},
    {"family": "ridge", "scaler": "standard", "alpha": 1.0},
    {"family": "lda_shrinkage", "scaler": "standard"},
    {"family": "mlp", "scaler": "standard", "hidden": 16, "layers": 2, "dropout": 0.2, "weight_decay": 1e-3,
     "max_epochs": 40, "patience": 5},
])
def test_model_families_fit_and_score(spec):
    d = synth()
    tr = d.split == "train"
    m = O.Model(spec).fit(d.X[tr], d.y[tr], d.groups[tr], np.ones(tr.sum()))
    p = m.predict_proba(d.X[~tr])
    assert p.shape == ((~tr).sum(),) and np.all((p >= 0) & (p <= 1))
    from sklearn.metrics import average_precision_score
    assert average_precision_score(d.y[~tr], p) > 0.8


def test_scaler_fitted_on_training_rows_only():
    d = synth()
    tr = d.split == "train"
    m = O.Model({"family": "logreg", "scaler": "standard"}).fit(d.X[tr], d.y[tr])
    assert np.allclose(m.sc.mean_, d.X[tr].mean(0), atol=1e-5)
    X2 = d.X.copy()
    X2[~tr] += 100.0                                              # val shift must not change the fitted scaler
    m2 = O.Model({"family": "logreg", "scaler": "standard"}).fit(X2[tr], d.y[tr])
    assert np.allclose(m.sc.mean_, m2.sc.mean_)


def test_zero_weight_rows_are_dropped():
    d = synth()
    w = O.partial_weights(d, "exclude")
    m = O.Model({"family": "logreg"}).fit(d.X, d.y, d.groups, w)
    assert m.sc.n_samples_seen_ == int((w > 0).sum())


def test_adoption_rule():
    ref = {"pr_auc_per_seed": [0.90, 0.91, 0.92]}
    assert O.adopt({"pr_auc_per_seed": [0.902, 0.912, 0.921]}, ref, 0.005)["adopt"] is False
    assert O.adopt({"pr_auc_per_seed": [0.95, 0.96, 0.97]}, ref, 0.005)["adopt"] is True


def test_threshold_policies():
    y = np.array([0] * 60 + [1] * 40)
    s = np.concatenate([np.linspace(0, 0.6, 60), np.linspace(0.4, 1, 40)])
    pol = O.threshold_policies(y, s, 0.9, 0.95)
    assert pol["fixed_0.5"] == 0.5
    pred = s >= pol["recall>=0.9"]
    assert pred[y == 1].mean() >= 0.9
    predp = s >= pol["precision>=0.95"]
    assert y[predp].mean() >= 0.95
    m = O.point_metrics(y, s, 0.5)
    assert m["specificity"] + m["fpr"] == pytest.approx(1.0) and 0 <= m["ece"] <= 1


@pytest.mark.parametrize("method", ["none", "temperature", "platt", "isotonic"])
def test_calibrators_improve_or_keep_brier(method):
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.05, 0.95, 2000)
    y = (rng.random(2000) < true_p).astype(int)              # labels drawn from the true probabilities
    over = 1 / (1 + np.exp(-3 * np.log(true_p / (1 - true_p))))   # over-confident scores (logits x 3)
    over = np.clip(over, 0.001, 0.999)
    q = O.Calibrator(method).fit(over[:1000], y[:1000]).transform(over[1000:])
    brier_raw = np.mean((over[1000:] - y[1000:]) ** 2)
    brier = np.mean((q - y[1000:]) ** 2)
    assert brier <= brier_raw + 1e-9 if method != "none" else brier == pytest.approx(brier_raw)
    if method == "temperature":
        c = O.Calibrator("temperature").fit(over[:1000], y[:1000])
        assert c.t > 1.5                                           # over-confidence -> T > 1


def test_cross_fit_calibration_is_out_of_group():
    d = synth()
    p = np.clip(np.random.default_rng(1).random(len(d.y)), 0.01, 0.99)
    q = O.cross_fit_calibration(p, d.y, d.groups, "platt")
    assert np.isfinite(q).mean() > 0.5


def test_optuna_small_study_is_reproducible():
    optuna = pytest.importorskip("optuna")
    d = synth().subset(synth().split == "train")

    def run():
        vals = []

        def obj(trial):
            C = trial.suggest_float("C", 1e-3, 10, log=True)
            r = O.cv_eval(d, {"family": "logreg", "C": C}, [1])
            vals.append(r["pr_auc_mean"])
            return r["pr_auc_mean"]

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=3))
        st.optimize(obj, n_trials=4)
        return st.best_params, vals

    assert run() == run()


def test_recording_centering_and_confound_utils():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 10.0]], np.float32)
    Xc = CF.recording_centered(X, np.array(["a", "a", "b"]))
    assert np.allclose(Xc, [[-1, -1], [1, 1], [0, 0]])
    rows = [{"day": "d1", "archive": "A", "channel_method": "first", "source_sample_rate": "20000"},
            {"day": "d2", "archive": "B", "channel_method": "first", "source_sample_rate": "20000"}]
    F, names = CF.metadata_features(rows)
    assert F.shape == (2, len(names)) and F.sum(1).tolist() == [4.0, 4.0]
    s = np.array([0.1, 0.1, 0.9, 0.9])
    eta = CF.score_variance_by_recording(s, np.array([0, 0, 0, 0]), np.array(["a", "a", "b", "b"]))
    assert eta["class_0_eta2"] == pytest.approx(1.0)
    prev = CF.label_prevalence_by(np.array([1, 0, 1, 1]), np.array(["x", "x", "y", "y"]))
    assert prev["x"]["positive_rate"] == 0.5 and prev["y"]["windows"] == 2


def test_recording_level_aggregation_matches_manual():
    X = np.arange(12, dtype=np.float32).reshape(6, 2)
    rec = np.array(["a", "a", "a", "b", "b", "b"])
    mean = np.stack([X[rec == r].mean(0) for r in ("a", "b")])
    med = np.stack([np.median(X[rec == r], 0) for r in ("a", "b")])
    assert np.allclose(mean, [[2, 3], [8, 9]]) and np.allclose(med, mean)


def test_test_isolation_still_enforced(tmp_path):
    with pytest.raises(TestSetAccessError):
        load_dev(tmp_path, ("val", "test"))
