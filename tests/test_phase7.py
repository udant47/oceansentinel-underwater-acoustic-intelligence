"""Phase 7 tests: anomaly detectors, baselines, thresholds, temporal grouping, isolation and integrity."""

from __future__ import annotations

import numpy as np
import pytest

from oceansentinel.anomaly.baseline import condition_of, composition, reference_mask, robust_trim
from oceansentinel.anomaly.detectors import (AutoencoderAnomaly, ConditionalDetector, IsolationForestAnomaly,
                                             KNNAnomaly, MahalanobisAnomaly, PCAReconstruction,
                                             StandardizedEnsemble, build_detector, check_embeddings, spec_key)
from oceansentinel.anomaly.evaluation import (auroc, binary_metrics, describe, group_bootstrap_auroc,
                                              percentile_threshold, robust_threshold, threshold_by_group)
from oceansentinel.anomaly.synthetic import default_specs, perturb
from oceansentinel.anomaly.temporal import AnomalyEventParams, anomaly_events, overlaps, smooth
from oceansentinel.train.data import TestSetAccessError


def blobs(n=300, d=24, shift=4.0, seed=0):
    """Embedding-like data: reference/normal live near a low-rank subspace, anomalies in a different one
    (separable by angle and by distance, also after standardisation)."""
    rng = np.random.default_rng(seed)
    W, W2 = rng.normal(size=(3, d)), rng.normal(size=(3, d))
    ref = rng.normal(size=(n, 3)) @ W + 0.3 * rng.normal(size=(n, d))
    normal = rng.normal(size=(n // 2, 3)) @ W + 0.3 * rng.normal(size=(n // 2, d))
    anom = rng.normal(size=(n // 2, 3)) @ W2 * shift / 2 + 0.3 * rng.normal(size=(n // 2, d))
    return ref, normal, anom


def meta(n, split="train", src="orcasound_podcast", status="negative", unc=False, sr=20000):
    return {"split": np.array([split] * n, object), "source_dataset": np.array([src] * n, object),
            "label_status": np.array([status] * n, object), "uncertain": np.array([unc] * n),
            "recording_id": np.array([f"r{i % 3}" for i in range(n)], object),
            "group_id": np.array([f"g{i % 3}" for i in range(n)], object), "source_sample_rate": np.full(n, sr, float)}


# ----------------------------------------------------------------------------- detectors

@pytest.mark.parametrize("det", [KNNAnomaly(5), KNNAnomaly(10, "euclidean", "mean"), KNNAnomaly(5, agg="median", standardize=False),
                                 IsolationForestAnomaly(100, seed=1), IsolationForestAnomaly(100, pca_dims=8),
                                 MahalanobisAnomaly(16), MahalanobisAnomaly(None, "oas"), PCAReconstruction(8)])
def test_detectors_separate_shifted_data(det):
    ref, normal, anom = blobs()
    det.fit(ref)
    assert auroc(det.score(normal), det.score(anom)) > (0.8 if det.family == "iforest" else 0.95)


def test_knn_matches_bruteforce_and_aggregations():
    rng = np.random.default_rng(1)
    ref, q = rng.normal(size=(50, 6)), rng.normal(size=(4, 6))
    d = KNNAnomaly(3, "euclidean", "kth", standardize=False).fit(ref)
    D = np.sqrt(((q[:, None] - ref[None]) ** 2).sum(-1))
    srt = np.sort(D, 1)
    assert np.allclose(d.score(q), srt[:, 2], atol=1e-4)
    assert np.allclose(KNNAnomaly(3, "euclidean", "mean", False).fit(ref).score(q), srt[:, :3].mean(1), atol=1e-4)
    assert np.allclose(KNNAnomaly(3, "euclidean", "median", False).fit(ref).score(q), srt[:, 1], atol=1e-4)
    # exclude_self on the reference: the query's own zero distance is skipped
    self_s = d.score(ref[:5], exclude_self=True)
    Dr = np.sort(np.sqrt(((ref[:5, None] - ref[None]) ** 2).sum(-1)), 1)
    assert np.allclose(self_s, Dr[:, 3], atol=1e-4)
    nb = d.neighbours(ref[:5], 2, exclude_self=True)
    assert all(i not in row for i, row in enumerate(nb))


def test_knn_k_too_large_and_invalid_config():
    with pytest.raises(ValueError):
        KNNAnomaly(10).fit(np.ones((5, 3)))
    with pytest.raises(ValueError):
        KNNAnomaly(5, metric="manhattan")


def test_iforest_seed_reproducible_and_contamination_does_not_change_scores():
    ref, normal, _ = blobs()
    a = IsolationForestAnomaly(50, seed=3).fit(ref).score(normal)
    b = IsolationForestAnomaly(50, seed=3).fit(ref).score(normal)
    c = IsolationForestAnomaly(50, seed=3, contamination=0.1).fit(ref).score(normal)
    assert np.allclose(a, b) and np.allclose(a, c)


def test_mahalanobis_reuses_phase5_and_is_class_agnostic():
    ref, normal, anom = blobs(d=10)
    m = MahalanobisAnomaly(None, "ledoit_wolf").fit(ref)
    assert m.m.classes_.tolist() == [0] and 0 <= m.shrinkage_ <= 1
    assert m.score(anom).mean() > m.score(normal).mean()


def test_autoencoder_trains_with_early_stopping_and_scores():
    pytest.importorskip("torch")
    ref, normal, anom = blobs(n=400, d=16)
    groups = np.array([f"g{i % 5}" for i in range(len(ref))])
    ae = AutoencoderAnomaly(hidden=32, bottleneck=4, epochs=60, patience=5, seed=0).fit(ref, groups=groups)
    assert ae.epochs_run_ <= 60 and np.isfinite(ae.best_holdout_mse_)
    s1 = ae.score(normal)
    assert auroc(s1, ae.score(anom)) > 0.9
    ae2 = AutoencoderAnomaly(hidden=32, bottleneck=4, epochs=60, patience=5, seed=0).fit(ref, groups=groups)
    assert np.allclose(s1, ae2.score(normal), atol=1e-5)          # reproducible with a fixed seed


def test_ensemble_and_conditional():
    ref, normal, anom = blobs()
    e = StandardizedEnsemble([KNNAnomaly(5), MahalanobisAnomaly(8)]).fit(ref)
    assert auroc(e.score(normal), e.score(anom)) > 0.95
    cond = np.array(["a"] * 150 + ["b"] * 150, object)
    ref2 = ref.copy()
    ref2[150:] += 10                                   # condition b lives elsewhere
    c = ConditionalDetector(lambda: KNNAnomaly(5), min_n=100).fit(ref2, cond)
    s_b = c.score(ref2[150:160] + 0.01, np.array(["b"] * 10, object))
    s_glob = KNNAnomaly(5).fit(ref2[:150]).score(ref2[150:160])
    assert s_b.mean() < s_glob.mean()
    c.score(normal[:3], np.array(["unseen"] * 3, object))
    assert c.last_unseen_.all()
    with pytest.raises(ValueError):
        c.score(normal[:3])


def test_build_detector_and_spec_key():
    d = build_detector({"family": "knn", "k": 5, "metric": "cosine", "agg": "mean"})
    assert isinstance(d, KNNAnomaly) and d.k == 5
    assert spec_key({"family": "knn", "k": 5, "agg": "mean"}) == "knn(agg=mean,k=5)"


# ----------------------------------------------------------------------------- input validation

def test_invalid_embeddings_rejected():
    with pytest.raises(ValueError):
        check_embeddings(np.ones(5))                       # 1-D
    with pytest.raises(ValueError):
        check_embeddings(np.ones((0, 4)))                  # empty / missing
    bad = np.ones((4, 3))
    bad[1, 2] = np.nan
    with pytest.raises(ValueError):
        check_embeddings(bad)                              # NaN
    det = KNNAnomaly(2).fit(np.random.default_rng(0).normal(size=(20, 3)))
    with pytest.raises(ValueError):
        det.score(np.ones((2, 4)))                         # wrong dimension
    with pytest.raises(ValueError):
        det.score(np.array([[np.inf, 0, 0]]))
    with pytest.raises(RuntimeError):
        KNNAnomaly(2).score(np.ones((2, 3)))               # not fitted


# ----------------------------------------------------------------------------- baselines and isolation

def test_reference_masks_training_only_and_rules():
    m = {k: np.concatenate([meta(6)[k], meta(4, split="val")[k], meta(3, status="positive")[k],
                            meta(2, src="orcasound_humpback", status="unannotated", sr=44100)[k],
                            meta(2, unc=True)[k], meta(2, src="orcasound_vessels", status="weak", sr=44100)[k],
                            meta(2, src="mbari_pacific_sound", status="unlabeled", split="unlabeled", sr=16000)[k],
                            meta(2, src="orcasound_sperm_whale", status="unknown_holdout", split="unknown_eval")[k]])
         for k in meta(1)}
    pb = reference_mask(m, "podcast_background")
    assert pb.sum() == 6 and (m["split"][pb] == "train").all()             # val, uncertain, positives excluded
    assert reference_mask(m, "extended_background").sum() == 8
    site = reference_mask(m, "site_all")
    assert site.sum() == 6 + 3 + 2 + 2
    for name in ("podcast_background", "extended_background", "site_all"):
        mk = reference_mask(m, name)
        assert not np.isin(m["source_dataset"][mk], ["mbari_pacific_sound", "orcasound_sperm_whale"]).any()
    assert list(condition_of(m)[:1]) == ["sr20000"]
    comp = composition(m, pb)
    assert comp["windows"] == 6 and comp["by_source_status"] == {"orcasound_podcast:negative": 6}
    with pytest.raises(KeyError):
        reference_mask(m, "everything")


def test_test_split_never_enters_a_baseline():
    m = meta(5, split="test")
    with pytest.raises(TestSetAccessError):
        reference_mask(m, "podcast_background")


def test_robust_trim_documented_fraction():
    ref, _, anom = blobs(n=200)
    X = np.vstack([ref, anom[:4]])
    keep = robust_trim(X, 0.02)
    assert keep.sum() == pytest.approx(len(X) * 0.98, abs=2)
    assert (~keep[-4:]).sum() >= 3                      # the planted far points are the ones trimmed
    assert robust_trim(X, 0.0).all()
    with pytest.raises(ValueError):
        robust_trim(X, 0.6)


# ----------------------------------------------------------------------------- metrics and thresholds

def test_binary_metrics_and_thresholds():
    n, a = np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.35, 0.8, 0.9])
    r = binary_metrics(n, a, threshold=0.35, top_k=(2,))
    assert (r["tp"], r["fp"], r["fn"]) == (3, 1, 0) and r["fpr"] == 0.25 and r["recall"] == 1.0
    assert r["precision"] == 0.75 and r["precision_at_2"] == 1.0
    assert r["auroc"] == pytest.approx(11 / 12)
    assert percentile_threshold(np.arange(101.0), 95) == 95.0
    assert robust_threshold(np.array([1.0, 1, 1, 1, 9]), 3) == 1.0
    with pytest.raises(ValueError):
        percentile_threshold(np.array([]), 95)
    tg = threshold_by_group(np.r_[np.arange(10.0), np.arange(10.0) + 5], np.array(["a"] * 10 + ["b"] * 10), 90)
    assert tg["per_group"]["b"]["fpr_at_pooled"] > tg["per_group"]["a"]["fpr_at_pooled"]


def test_group_bootstrap_and_describe():
    rng = np.random.default_rng(0)
    sn, sa = rng.normal(size=60), rng.normal(size=40) + 2
    gn, ga = np.array([f"g{i % 4}" for i in range(60)]), np.array([f"g{i % 2}" for i in range(40)])
    b = group_bootstrap_auroc(sn, gn, sa, ga, n=200)
    assert b["ci95"][0] < b["ci95"][1] and b["groups"] == 4 and b["replicates"] + b["skipped"] == 200
    d = describe(np.array([1.0, 2, 3]), threshold=2.5)
    assert d["flagged"] == 1 and "precision" not in d and "f1" not in d        # exploratory: no accuracy
    assert describe(np.array([]))["n"] == 0


def test_validation_threshold_uses_normal_scores_only():
    """A percentile threshold depends only on the normal set it is given, never on anomaly labels."""
    normal = np.random.default_rng(2).normal(size=500)
    t1 = percentile_threshold(normal, 97.5)
    t2 = percentile_threshold(normal.copy(), 97.5)
    assert t1 == t2 and (normal >= t1).mean() == pytest.approx(0.025, abs=0.003)


# ----------------------------------------------------------------------------- temporal grouping

def test_anomaly_events_grouping_gaps_min_and_boundaries():
    st = np.arange(10.0)
    sc = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 0], float)
    prm = AnomalyEventParams(threshold=0.5, min_windows=2, max_gap_windows=1, boundary_shrink_s=0.0)
    ev = anomaly_events("r", st, sc, prm)
    assert len(ev) == 1 and (ev[0].raw_start_s, ev[0].raw_end_s) == (1.0, 9.0) and ev[0].n_anomalous == 3
    ev0 = anomaly_events("r", st, sc, AnomalyEventParams(0.5, min_windows=1, max_gap_windows=0, boundary_shrink_s=0.0))
    assert len(ev0) == 3
    assert anomaly_events("r", np.array([]), np.array([]), prm) == []        # empty recording
    with pytest.raises(ValueError):
        anomaly_events("r", st, np.r_[sc[:-1], np.nan], prm)
    with pytest.raises(ValueError):
        anomaly_events("r", np.r_[st[:-1], 3.0], sc, prm)                   # unsorted timestamps
    assert overlaps((1, 3), [(2.5, 4)]) and not overlaps((1, 3), [(3, 4)])


def test_smoothing_and_recording_isolation():
    assert np.allclose(smooth(np.array([0, 9, 0, 0]), 3), [4.5, 0, 0, 0])
    with pytest.raises(ValueError):
        smooth(np.ones(4), 2)
    a = anomaly_events("a", np.arange(3.0), np.ones(3), AnomalyEventParams(0.5, min_windows=1))
    b = anomaly_events("b", np.arange(3.0), np.ones(3), AnomalyEventParams(0.5, min_windows=1))
    assert a[0].recording_id == "a" and b[0].recording_id == "b"


# ----------------------------------------------------------------------------- synthetic perturbations

def test_perturbations_snr_gain_lowpass():
    rng = np.random.default_rng(0)
    sr = 32000
    x = (0.05 * rng.standard_normal(sr)).astype(np.float32)
    y = perturb(x, sr, "inject:whistle@0", np.random.default_rng(1))
    added = y - x
    assert 10 * np.log10(np.mean(added ** 2) / np.mean(x ** 2)) == pytest.approx(0.0, abs=0.05)
    y = perturb(x, sr, "noise:white@10", np.random.default_rng(1))
    assert 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2)) == pytest.approx(10.0, abs=0.05)
    assert np.allclose(perturb(x, sr, "gain:20", rng), x * 10, atol=1e-6)
    lp = perturb(x, sr, "lowpass:4000", rng)
    f = np.abs(np.fft.rfft(lp))
    fr = np.fft.rfftfreq(len(lp), 1 / sr)
    assert f[fr > 5000].mean() < 0.05 * f[fr < 3000].mean()
    assert np.array_equal(perturb(x, sr, "clean", rng), x)
    with pytest.raises(ValueError):
        perturb(x, sr, "reverse:1", rng)
    sp = default_specs()
    assert "clean" in sp["background"] and not any(s.startswith("inject") for s in sp["srkw"])


def test_reproducibility_of_scores():
    ref, normal, _ = blobs(seed=5)
    for det in (KNNAnomaly(5), MahalanobisAnomaly(8), PCAReconstruction(4)):
        assert np.allclose(det.fit(ref).score(normal), type(det)(**det.params()).fit(ref).score(normal))


# ----------------------------------------------------------------------------- integrity on the real project data

from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PERCH = ROOT / "data/embeddings/perch"


@pytest.mark.skipif(not (PERCH / "train.h5").exists(), reason="Perch embeddings missing")
def test_real_baselines_are_train_only_and_group_disjoint_from_evaluation():
    from oceansentinel.train.data import read_meta_only
    tr, va = read_meta_only(PERCH / "train.h5"), read_meta_only(PERCH / "val.h5")
    va_groups = set(va["group_id"])
    for name in ("podcast_background", "extended_background", "site_all"):
        m = reference_mask(tr, name)
        assert m.sum() > 0
        assert not (set(tr["group_id"][m]) & va_groups)                # recording groups never shared
        assert set(tr["source_dataset"][m]) <= {"orcasound_podcast", "orcasound_humpback", "orcasound_vessels"}
    assert reference_mask(va, "extended_background").sum() == 0         # validation rows are never eligible


@pytest.mark.skipif(not (PERCH / "test.h5").exists(), reason="Perch embeddings missing")
def test_real_test_and_exploratory_rows_never_enter_baselines():
    from oceansentinel.train.data import read_meta_only
    te = read_meta_only(PERCH / "test.h5")
    with pytest.raises(TestSetAccessError):
        reference_mask(te, "podcast_background")
    for split in ("unknown_eval", "unlabeled"):                        # sperm (unverified) and MBARI (unlabelled)
        m = read_meta_only(PERCH / f"{split}.h5")
        assert reference_mask(m, "site_all").sum() == 0
        assert set(m["label_status"]) <= {"unknown_holdout", "unlabeled"}


def test_phase7_storage_within_operational_limit():
    """Phase 7 artifacts (synthetic embeddings, outputs, reports) stay small; project data under 10 GB."""
    from oceansentinel.utils.storage import dir_size_bytes
    p7 = sum(dir_size_bytes(ROOT / p)[0] for p in ("data/embeddings/_p7_synthetic", "outputs/phase7", "outputs/reports/phase7")
             if (ROOT / p).exists())
    assert p7 < 200e6
    data = dir_size_bytes(ROOT / "data")[0] if (ROOT / "data").exists() else 0
    assert data < 10e9
