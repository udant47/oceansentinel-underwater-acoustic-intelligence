"""Phase 5 tests: open-set scores, covariance regularisation, kNN, thresholds, policy, unknown-data handling,
test isolation and reproducibility (synthetic data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oceansentinel.openset import scores as S
from oceansentinel.openset.policy import (STATES, RejectionPolicy, low_confidence_halfwidth,
                                          unfamiliar_threshold_from_known)
from oceansentinel.train.data import TestSetAccessError, load_dev
from oceansentinel.train.eligibility import window_status
from oceansentinel.utils.config import load_config

REPO = Path(__file__).resolve().parents[1]
TASKS = load_config(root=REPO, overrides=["configs/training.yaml", "configs/datasets.yaml", "configs/preprocess.yaml",
                                          "configs/models.yaml"]).get("training.tasks")


def blobs(seed=0, n=300, d=20, shift=0.0):
    rng = np.random.default_rng(seed)
    X0 = rng.standard_normal((n, d))
    X1 = rng.standard_normal((n, d)) + 1.5
    X = np.vstack([X0, X1]) + shift
    return X.astype(np.float32), np.r_[np.zeros(n), np.ones(n)].astype(int)


def test_max_probability_score_symmetry():
    s = S.max_probability_score(np.array([0.0, 0.5, 1.0, 0.2, 0.8]))
    assert np.allclose(s, [0, 0.5, 0, 0.2, 0.2])


def test_energy_binary_is_monotone_in_logit():
    z = np.linspace(-6, 6, 50)
    e = S.energy_binary_score(z)
    assert np.all(np.diff(e) < 0)        # ranks by 'SRKW-ness' only: unsuitable as an unknown score


@pytest.mark.parametrize("dims", [None, 5])
def test_mahalanobis_flags_shifted_data_and_matches_closed_form(dims):
    X, y = blobs()
    mh = S.Mahalanobis(pca_dims=dims, covariance="ledoit_wolf").fit(X, y)
    near = mh.score(blobs(seed=1)[0])
    far = mh.score(blobs(seed=1, shift=6.0)[0])
    assert np.median(far) > 5 * np.median(near)
    if dims is None:   # compare to direct computation with the fitted precision matrix
        Z = mh.sc.transform(X[:3])
        d = Z - mh.means_[0]
        assert np.allclose(mh.distances(X[:3])[:, 0], np.einsum("ij,jk,ik->i", d, mh.precision_, d))


def test_covariance_regularisation_when_dims_exceed_samples():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 100)).astype(np.float32)
    y = np.r_[np.zeros(20), np.ones(20)].astype(int)
    mh = S.Mahalanobis(pca_dims=None, covariance="ledoit_wolf").fit(X, y)
    assert 0 < mh.shrinkage_ <= 1 and np.isfinite(mh.condition_number_)
    assert np.isfinite(mh.score(X)).all()


def test_knn_distance_cosine_and_self_exclusion():
    X, _ = blobs(d=8)
    kn = S.KNNDistance(k=1).fit(X)
    assert np.allclose(kn.score(X), 0, atol=1e-5)                       # each point is its own neighbour
    assert (kn.score(X, exclude_self=True) > 1e-6).all()
    pattern = np.tile([6.0, -6.0], 4)                                   # a direction absent from training
    far = kn.score((np.random.default_rng(3).standard_normal((50, 8)) + pattern).astype(np.float32))
    assert np.median(far) > 1.5 * np.median(kn.score(blobs(seed=2, d=8)[0]))   # 600 points cover 8-D directions densely
    # documented limitation: cosine kNN ignores magnitude, so a pure scaling of known data is not flagged
    assert np.allclose(kn.score(X[:20] * 5 + kn.sc.mean_ * (1 - 5)), kn.score(X[:20]), atol=1e-4)
    with pytest.raises(ValueError):
        S.KNNDistance(k=10_000).fit(X).score(X)


def test_openset_metrics_values():
    known = np.array([0.1, 0.2, 0.3, 0.4])
    unknown = np.array([0.5, 0.6, 0.7, 0.35])
    m = S.openset_metrics(known, unknown, threshold=0.45)
    assert m["auroc"] == pytest.approx(15 / 16) and m["unknown_recall"] == 0.75 and m["known_acceptance"] == 1.0
    assert m["unknown_precision"] == 1.0 and 0 <= m["fpr_at_95tpr"] <= 1
    only = S.openset_metrics(known, np.array([]), threshold=0.45)
    assert "auroc" not in only                                          # no unknown labels -> no open-set metrics


def test_threshold_selection_uses_known_only():
    known = np.arange(100, dtype=float)
    assert unfamiliar_threshold_from_known(known, 0.95) == pytest.approx(94.05)
    with pytest.raises(ValueError):
        unfamiliar_threshold_from_known(known, 1.0)


def test_low_confidence_band():
    p = np.array([0.9, 0.55, 0.45, 0.1, 0.6, 0.3])
    y = np.array([1, 0, 1, 0, 0, 1])                                    # errors at 0.55, 0.45, 0.6, 0.3
    w = low_confidence_halfwidth(p, y, 0.5)
    assert w == pytest.approx(np.quantile([0.05, 0.05, 0.1, 0.2], 0.5))
    assert low_confidence_halfwidth(np.array([0.9, 0.1]), np.array([1, 0])) == 0.0


def test_policy_states_and_precedence():
    pol = RejectionPolicy(unfamiliar_threshold=5.0, low_conf_halfwidth=0.1)
    st = pol.assign(np.array([0.9, 0.1, 0.55, 0.95]), np.array([1.0, 1.0, 1.0, 9.0]))
    assert list(st) == ["known_positive", "known_negative", "low_confidence", "potentially_unfamiliar"]
    assert set(st) <= set(STATES) and pol.to_dict()["decision_threshold"] == 0.5


def test_reproducibility():
    X, y = blobs()
    a = S.Mahalanobis(32 if X.shape[1] > 32 else 10).fit(X, y).score(X[:20])
    b = S.Mahalanobis(32 if X.shape[1] > 32 else 10).fit(X, y).score(X[:20])
    assert np.array_equal(a, b)


def test_unknown_data_label_handling():
    def row(status, labels, src, split):
        return {"label_status": status, "labels": labels, "source_dataset": src, "split": split, "uncertain": False}
    sperm = row("unknown_holdout", "sperm_whale_novel", "orcasound_sperm_whale", "unknown_eval")
    mbari = row("unlabeled", "unlabeled", "mbari_pacific_sound", "unlabeled")
    for task in ("srkw_detection", "call_species"):
        assert window_status(sperm, task, TASKS[task])[0] == "unknown_eval"          # never a supervised label
        assert window_status(mbari, task, TASKS[task])[0] == "unlabeled_exploratory"
    hb = row("positive", "baleen_whale", "orcasound_humpback", "val")
    assert window_status(hb, "srkw_detection", TASKS["srkw_detection"])[0] == "not_applicable"   # unseen by detector
    assert window_status(hb, "call_species", TASKS["call_species"]) == ("positive", "baleen_whale")
    gap = row("unannotated", "", "orcasound_humpback", "val")
    assert window_status(gap, "call_species", TASKS["call_species"])[0] == "unannotated"        # not an unknown label


def test_test_set_isolation(tmp_path):
    with pytest.raises(TestSetAccessError):
        load_dev(tmp_path, ("test",))
    assert load_dev(tmp_path, ("test",), allow_test=True)["layers"] == {}


def test_group_integrity_of_reference_fit():
    """Scorers are fitted on the rows given; a different row set gives a different reference."""
    X, y = blobs()
    a = S.KNNDistance(1).fit(X[:300]).score(X[300:310])
    b = S.KNNDistance(1).fit(X).score(X[300:310])
    assert (a > b).all()      # the second reference contains the query points themselves
