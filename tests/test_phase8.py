"""Phase 8 tests: masking, attribution maps, faithfulness, open-set / anomaly / event explanations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oceansentinel.events.segmentation import LOW, NEG, POS, UNF, SegParams
from oceansentinel.xai.acoustics import call_descriptors
from oceansentinel.xai.explain import anomaly_reason, explain_recording_events, knn_neighbours, openset_record
from oceansentinel.xai.faithfulness import (auc, check_map, order_from_map, random_orders, rank_similarity, step_sets,
                                            topk_overlap)
from oceansentinel.xai.regions import Grid, STFTMasker, cam_to_grid, check_waveform, inv_mel, mel

ROOT = Path(__file__).resolve().parents[1]
SR = 32000


def tone(f, dur=5.0, sr=SR, amp=0.3, t0=0.0, t1=None):
    t = np.arange(int(dur * sr)) / sr
    x = np.zeros_like(t)
    t1 = dur if t1 is None else t1
    m = (t >= t0) & (t < t1)
    x[m] = amp * np.sin(2 * np.pi * f * t[m])
    return x.astype(np.float32)


# ----------------------------------------------------------------------------- spectrogram / masking

def test_grid_edges_time_and_frequency_alignment():
    g = Grid()
    assert np.allclose(g.time_edges()[[0, 1, -1]], [0, 0.3125, 5.0])
    fe = g.freq_edges()
    assert fe[0] == 0 and fe[-1] == pytest.approx(16000) and np.all(np.diff(fe) > 0)
    assert mel(inv_mel(1234.0)) == pytest.approx(1234.0)
    assert len(g.cells()) == 16 * 8


def test_stft_roundtrip_and_masks():
    rng = np.random.default_rng(0)
    # a transient tone (1.0-2.2 s) over noise: the noise floor is the noise, not the tone
    x = (tone(2000, t0=1.0, t1=2.2) + 0.01 * rng.standard_normal(5 * SR)).astype(np.float32)
    m = STFTMasker(x, SR)
    assert np.max(np.abs(m.roundtrip() - x)) < 1e-4                     # near-perfect reconstruction
    f0 = STFTMasker(x, SR)
    band = (f0.f >= 1800) & (f0.f <= 2200)
    inside, away = (f0.t > 1.2) & (f0.t < 1.8), (f0.t > 3) & (f0.t < 4)
    for how in ("zero", "noise_floor", "local_mean"):
        y = m.apply([((1.0, 2.0), (1500, 2500))], how)
        assert y.shape == x.shape and np.isfinite(y).all()
        f2 = STFTMasker(y, SR)
        assert f2.mag[np.ix_(band, inside)].mean() < 0.2 * f0.mag[np.ix_(band, inside)].mean()   # tone removed there
        assert np.allclose(f2.mag[np.ix_(band, away)], f0.mag[np.ix_(band, away)], rtol=0.05, atol=1e-3)  # untouched elsewhere
    # a tone present throughout IS the noise floor: noise-floor fill (by design) leaves stationary tones in place
    xs = tone(2000)
    ms = STFTMasker(xs, SR)
    ys = STFTMasker(ms.apply([((1.0, 2.0), (1500, 2500))], "noise_floor"), SR)
    assert ys.mag[np.ix_(band, inside)].mean() > 0.5 * ms.mag[np.ix_(band, inside)].mean()
    with pytest.raises(ValueError):
        m.fill(np.zeros(m.mag.shape, bool), "blur")


def test_invalid_audio_and_empty_inputs():
    with pytest.raises(ValueError):
        check_waveform(np.array([]))
    with pytest.raises(ValueError):
        check_waveform(np.array([0.0, np.nan]))
    with pytest.raises(ValueError):
        check_waveform(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        check_waveform(np.zeros(10), n=11)
    with pytest.raises(ValueError):
        check_map(np.array([]))
    with pytest.raises(ValueError):
        check_map(np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError):
        check_map(np.zeros((2, 2)), shape=(3, 2))


def test_cam_to_grid_preserves_mass():
    cam = np.arange(64.0).reshape(16, 4)
    g = cam_to_grid(cam, 8)
    assert g.shape == (16, 8) and g.sum() == pytest.approx(cam.sum()) and g[0, 0] == g[0, 1] == 0
    with pytest.raises(ValueError):
        cam_to_grid(cam, 6)


# ----------------------------------------------------------------------------- toy model for occlusion / faithfulness

def toy_model(x):
    """'Detector' = energy in 1.8-2.2 kHz during 2-3 s (a known ground-truth region)."""
    m = STFTMasker(x, SR)
    return float(m.mag[np.ix_((m.f >= 1800) & (m.f <= 2200), (m.t >= 2) & (m.t < 3))].mean())


def occlusion_map(x, grid):
    m = STFTMasker(x, SR)
    base = toy_model(x)
    return np.array([base - toy_model(m.apply([(tr, fr)], "noise_floor")) for _, _, tr, fr in grid.cells()]).reshape(16, 8)


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(1)
    x = (tone(2000, t0=2.0, t1=3.0) + tone(500, amp=0.2) + 0.005 * rng.standard_normal(5 * SR)).astype(np.float32)
    g = Grid()
    return x, g, occlusion_map(x, g)


def test_occlusion_finds_the_true_region_and_score_sign(toy):
    x, g, M = toy
    i, j = np.unravel_index(np.argmax(M), M.shape)
    te, fe = g.time_edges(), g.freq_edges()
    assert 2.0 <= te[i] < 3.0 and fe[j] <= 2000 < fe[j + 1]
    assert M[0, 0] == pytest.approx(0, abs=1e-6)                     # unrelated cell: no effect


def test_deletion_and_insertion_beat_random(toy):
    x, g, M = toy
    m, cells = STFTMasker(x, SR), g.cells()

    def curve(order, insertion=False):
        out = []
        for s in step_sets(order, 8):
            keep = np.setdiff1d(np.arange(len(cells)), s) if insertion else s
            out.append(toy_model(m.apply([(cells[k][2], cells[k][3]) for k in keep], "noise_floor")) if len(keep) else toy_model(x))
        return out
    o, r = order_from_map(M), random_orders(len(cells), 1, 0)[0]
    assert auc(curve(o)) < auc(curve(r))                              # deletion: faster drop
    assert auc(curve(o, True)) > auc(curve(r, True))                  # insertion: faster rise


def test_randomization_and_stability_measures(toy):
    x, g, M = toy
    assert rank_similarity(M, M) == pytest.approx(1.0)
    rnd = np.random.default_rng(3).permutation(M.ravel()).reshape(M.shape)
    assert abs(rank_similarity(M, rnd)) < 0.5                         # a randomised 'model' gives a different map
    xp = (x * 2.0).astype(np.float32)                                  # gain change: toy model is linear in magnitude
    assert topk_overlap(M, occlusion_map(xp, g), 0.05) == 1.0
    assert np.isnan(rank_similarity(np.ones((2, 2)), M[:2, :2]))
    with pytest.raises(ValueError):
        auc([1.0])


def test_orders_steps_reproducible():
    a = np.array([[0.1, 0.9], [0.5, 0.5]])
    assert order_from_map(a).tolist() == [1, 2, 3, 0]                 # stable ties
    assert [len(s) for s in step_sets(np.arange(8), 4)] == [0, 2, 4, 6, 8]
    assert all((p == q).all() for p, q in zip(random_orders(10, 2, 5), random_orders(10, 2, 5)))


# ----------------------------------------------------------------------------- Perch head (exact CAM)

@pytest.mark.skipif(not (ROOT / "outputs/models/phase4b/perch_srkw_selected.joblib").exists(), reason="Phase 4B model missing")
def test_perch_cam_completeness_and_head_equivalence():
    from oceansentinel.xai.perch import LinearHead
    head = LinearHead(ROOT)
    rng = np.random.default_rng(0)
    S = rng.normal(0, 0.3, size=(3, 16, 4, 1536)) + head.mu
    E = S.mean((1, 2))
    cam = head.cam(S)
    assert cam.shape == (3, 16, 4) and np.isfinite(cam).all()
    assert np.allclose(cam.sum((1, 2)) + head.b, head.logit(E), atol=1e-8)          # completeness (exact)
    lg_model = head.model.logit(E.astype(np.float32))
    ok = np.abs(head.logit(E)) < 13                                                   # Model.logit clips |logit| <= 13.8
    assert np.allclose(head.logit(E)[ok], lg_model[ok], atol=1e-3)
    w = head.randomized(0)
    assert np.allclose(np.sort(w), np.sort(head.w)) and not np.allclose(w, head.w)


# ----------------------------------------------------------------------------- open-set explanation

def test_openset_rules_in_phase5_order():
    pol = {"unfamiliar_threshold": 0.64, "low_conf_halfwidth": 0.2225, "decision_threshold": 0.5}
    assert openset_record(0.99, 5, 0.7, pol, 1.6)["state"] == "potentially_unfamiliar"   # rule 1 wins over confidence
    assert openset_record(0.6, 0.6, 0.1, pol, 1.6)["state"] == "low_confidence"
    r = openset_record(0.95, 4.7, 0.3, pol, 1.6)
    assert r["state"] == "known_positive" and r["unfamiliarity_margin"] == pytest.approx(-0.34) and "rule 3" in r["rule"]
    assert openset_record(0.05, -4.7, 0.3, pol, 1.6)["state"] == "known_negative"
    assert r["max_prob_uncertainty"] == pytest.approx(0.05)
    with pytest.raises(ValueError):
        openset_record(np.nan, 0, 0, pol, 1.6)


# ----------------------------------------------------------------------------- anomaly explanation

def test_knn_neighbours_match_anomaly_score_and_metadata_rules():
    from oceansentinel.anomaly.detectors import KNNAnomaly
    rng = np.random.default_rng(0)
    ref, q = rng.normal(size=(200, 8)), rng.normal(size=(5, 8)) + 1
    det = KNNAnomaly(20, "euclidean", "kth", True).fit(ref)
    idx, dist = knn_neighbours(det, q, 20)
    assert np.allclose(dist[:, -1], det.score(q), atol=1e-4) and np.all(np.diff(dist, axis=1) >= 0)
    assert idx.shape == (5, 20) and len(set(idx[0])) == 20
    nb = [{"recording_id": "a" if i < 15 else "b", "rms_dbfs": -40.0, "condition": "sr20000"} for i in range(20)]
    q0 = {"condition": "sr16000", "site_id": "mbari", "rms_dbfs": -40.0}
    r = anomaly_reason(q0, nb, 50, 60, {"sr20000", "sr44100"}, {"orcasound_lab"})
    assert r["likely_driver"].startswith("recording-condition") and r["neighbour_top_recording_share"] == 0.75
    q1 = {"condition": "sr20000", "site_id": "orcasound_lab", "rms_dbfs": -30.0}
    assert anomaly_reason(q1, nb, 50, 60, {"sr20000"}, {"orcasound_lab"})["likely_driver"].startswith("level difference")
    q2 = {**q1, "rms_dbfs": -41.0}
    assert "content" in anomaly_reason(q2, nb, 50, 60, {"sr20000"}, {"orcasound_lab"})["likely_driver"]
    assert anomaly_reason(q2, nb, 50, 40, {"sr20000"}, {"orcasound_lab"})["likely_driver"] == "not anomalous"
    assert "species" not in str(anomaly_reason(q2, nb, 50, 60, {"sr20000"}, {"orcasound_lab"}))


# ----------------------------------------------------------------------------- event explanation

def run_events(states, bouts, p=None, unf=None, prm=SegParams(3, 0, 0, 2.0, 0.0, True)):
    n = len(states)
    st = np.array(states, object)
    p = np.where(st == POS, 0.95, 0.1) if p is None else np.asarray(p, float)
    unf = np.where(st == UNF, 0.8, 0.3) if unf is None else np.asarray(unf, float)
    return explain_recording_events("r", np.arange(n, dtype=float), st, p, unf, prm, bouts)


def test_event_timeline_correct_merged_and_boundaries():
    out = run_events([NEG, POS, POS, POS, NEG, NEG], [(2.5, 6.5)])
    e = out["events"][0]
    assert e["diagnosis"] == "correct (matched)" and (e["first_window_start_s"], e["last_window_start_s"]) == (1.0, 3.0)
    assert e["start_stopped_by"] == "known_negative window" and e["end_stopped_by"] == "known_negative window"
    out = run_events([POS] * 12, [(2.5, 4.5), (8.5, 10.5)])
    assert out["events"][0]["diagnosis"] == "merged separate bouts" and out["events"][0]["start_stopped_by"] == "recording boundary"


def test_missed_bout_causes():
    out = run_events([NEG, POS, POS, NEG, NEG, NEG], [(1.5, 4.0)])
    assert out["missed_bouts"][0]["cause"].startswith("positive run shorter") and out["dropped_short_runs"] == 1
    out = run_events([NEG] * 6, [(1.5, 4.0)], p=np.full(6, 0.2))
    assert out["missed_bouts"][0]["cause"].startswith("classifier below threshold")
    out = run_events([NEG, UNF, UNF, NEG], [(1.0, 3.0)], p=[0.1, 0.9, 0.9, 0.1])
    assert out["missed_bouts"][0]["cause"].startswith("classifier positive but rejected")
    out = run_events([POS, POS, POS, UNF, POS, POS, POS, NEG], [(0.5, 10.0)], prm=SegParams(3, 0, 0, 0.0, 0.0, True))
    assert len(out["events"]) == 2 and out["events"][1]["start_stopped_by"].startswith("potentially_unfamiliar")
    assert any("fragment" in e["diagnosis"] for e in out["events"])            # one bout split by an unfamiliar window
    nt = run_events([POS, POS, POS], None)
    assert nt["events"][0]["diagnosis"].startswith("non-target") and nt["missed_bouts"] == []
    assert run_events([], [])["events"] == []


# ----------------------------------------------------------------------------- acoustics

def test_call_descriptors_on_harmonic_tone():
    x = (tone(1500, t0=1.0, t1=2.0) + tone(3000, amp=0.15, t0=1.0, t1=2.0) + tone(4500, amp=0.1, t0=1.0, t1=2.0)
         + 0.001 * np.random.default_rng(0).standard_normal(5 * SR)).astype(np.float32)
    d = call_descriptors(x, SR, (1.0, 2.0))
    assert abs(d["dominant_hz"] - 1500) < 50 and d["harmonic_peaks"] >= 2 and d["snr_db"] > 20 and d["duration_s"] == 1.0
    with pytest.raises(ValueError):
        call_descriptors(x, SR, (2.0, 2.0))
    with pytest.raises(ValueError):
        call_descriptors(np.array([np.nan]), SR, (0, 1))


# ----------------------------------------------------------------------------- AST IG (math on a tiny differentiable stand-in)

def test_integrated_gradients_completeness_on_toy_head():
    torch = pytest.importorskip("torch")
    from oceansentinel.xai.ast_ig import ASTHead, noise_floor_baseline, patch_scores

    class Toy(ASTHead):
        def __init__(self):
            self.torch, self.device = torch, "cpu"
            g = torch.Generator().manual_seed(0)
            self.W = torch.randn(32, 16, generator=g)

        def logit(self, fb):
            return torch.tanh(fb).mul(self.W).sum((1, 2))

    h = Toy()
    fb = np.random.default_rng(0).normal(size=(32, 16)).astype(np.float32)
    attr, err = h.integrated_gradients(fb, np.zeros_like(fb), steps=128)
    assert attr.shape == fb.shape and np.isfinite(attr).all() and err < 0.05
    attr2, _ = h.integrated_gradients(fb, np.zeros_like(fb), steps=128)
    assert np.allclose(attr, attr2)                                      # deterministic
    b = noise_floor_baseline(fb)
    assert b.shape == fb.shape and np.allclose(b[0], b[-1])
    assert patch_scores(attr, 4, 4).sum() == pytest.approx(attr.sum(), rel=1e-5)


# ----------------------------------------------------------------------------- storage

def test_phase8_storage_small():
    from oceansentinel.utils.storage import dir_size_bytes
    p = ROOT / "outputs/phase8"
    if p.exists():
        assert dir_size_bytes(p)[0] < 300e6


# ----------------------------------------------------------------------------- audit additions

def test_cluster_bootstrap_uses_recordings_as_units():
    from oceansentinel.xai.faithfulness import cluster_bootstrap
    v = np.r_[np.ones(20), np.zeros(2)]
    rec = np.array(["a"] * 20 + ["b", "c"])
    r = cluster_bootstrap(v, rec, n=2000, seed=0)
    assert r["n_windows"] == 22 and r["n_recordings"] == 3
    assert r["ci95"][0] < 0.5 < r["ci95"][1]          # 20 correlated windows from one recording do not give a narrow CI


def test_local_mean_fill_keeps_level_and_masks_transient():
    rng = np.random.default_rng(4)
    x = (tone(3000, t0=2.0, t1=2.3) + 0.02 * rng.standard_normal(5 * SR)).astype(np.float32)
    m = STFTMasker(x, SR)
    y = STFTMasker(m.apply([((1.875, 2.5), (2500, 3500))], "local_mean"), SR)
    band = (m.f >= 2700) & (m.f <= 3300)
    inside, ctx = (m.t > 2.05) & (m.t < 2.25), (m.t > 3.0) & (m.t < 3.4)
    assert y.mag[np.ix_(band, inside)].mean() < 0.2 * m.mag[np.ix_(band, inside)].mean()       # transient removed
    lvl = y.mag[np.ix_(band, inside)].mean() / m.mag[np.ix_(band, ctx)].mean()
    assert 0.5 < lvl < 2.0                                                                       # no spectral hole
