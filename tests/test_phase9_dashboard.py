"""Phase 9 dashboard tests: adapters against the real Phase 1-8 artefacts, audio utilities, upload validation,
exports, missing-file handling, the TensorFlow bridge, and a headless render of every page."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

pytest.importorskip("pandas")
from oceansentinel.dashboard import data as D  # noqa: E402
from oceansentinel.dashboard.audio import log_mel, mel_filterbank, read_segment, validate_upload, wav_bytes  # noqa: E402
from oceansentinel.dashboard.paths import Paths  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "outputs/phase6/window_predictions/val.csv.gz").exists() and (ROOT / "outputs/phase7/window_scores").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="Phase 6/7 outputs not present")


@pytest.fixture(scope="module")
def P():
    return Paths(ROOT)


@pytest.fixture(scope="module")
def loaded(P):
    rec, ann = D.load_recordings(P), D.load_annotations(P)
    win = D.load_windows(P)
    ev = D.load_events(P, win, ann)
    return rec, ann, win, ev


# ----------------------------------------------------------------------------- integration with real outputs

@needs_data
def test_recordings_metadata_matches_manifest(P, loaded):
    rec, ann, _, _ = loaded
    man = pd.read_csv(P.recordings)
    assert len(rec) == len(man) == rec["recording_id"].nunique()
    r = rec.set_index("recording_id")
    for rid in man["recording_id"].sample(10, random_state=0):
        m = man.set_index("recording_id").loc[rid]
        assert r.loc[rid, "duration_seconds"] == m["duration_seconds"] and r.loc[rid, "sample_rate"] == m["sample_rate"]
    verified = ann[ann["kind"] == "event annotation (human verified)"].groupby("recording_id").size()
    assert (r["n_verified_events"].reindex(verified.index) == verified).all()
    assert set(rec.loc[rec["has_predictions"], "split"]) == set(D.SPLITS_WITH_PREDICTIONS)


@needs_data
def test_windows_and_anomaly_scores_match_phase6_and_phase7(P, loaded):
    _, _, win, _ = loaded
    for s in D.SPLITS_WITH_PREDICTIONS:
        src = pd.read_csv(P.window_predictions / f"{s}.csv.gz")
        assert (win["split"] == s).sum() == len(src)
        mine = win[win["split"] == s].set_index("window_id")
        assert np.allclose(mine.loc[src["window_id"], "p_srkw"].to_numpy(), src["p_srkw"].to_numpy())
        sc = np.load(P.anomaly_scores / f"perch_infer_{s}.npy")
        ids = D._store_window_ids(P.infer_store / f"{s}.h5")
        assert np.allclose(mine.loc[ids, "anomaly_score"].to_numpy(), sc)
    thr = json.loads(P.p7_frozen.read_text())["threshold"]
    assert (win["anomaly_flag"] == (win["anomaly_score"] >= thr)).all()


@needs_data
def test_event_table_matches_source_outputs(P, loaded):
    _, _, _, ev = loaded
    n6 = sum(len(pd.read_csv(P.events / f"{s}_events.csv.gz")) for s in D.SPLITS_WITH_PREDICTIONS)
    nu = sum(len(pd.read_csv(P.events / f"{s}_unfamiliar_segments.csv.gz")) for s in D.SPLITS_WITH_PREDICTIONS)
    na = sum(len(pd.read_csv(P.anomaly_events / f)) for f in ("anomaly_events_dev.csv", "anomaly_events_test.csv"))
    vc = ev["event_type"].value_counts()
    assert (vc["srkw_event"], vc["unfamiliar_segment"], vc["anomaly_event"]) == (n6, nu, na)
    src = pd.read_csv(P.events / "test_events.csv.gz")
    mine = ev[(ev["event_type"] == "srkw_event") & (ev["split"] == "test")].sort_values(["recording_id", "start_s"])
    src = src.sort_values(["recording_id", "start_s"])
    assert np.allclose(mine["start_s"], src["start_s"]) and np.allclose(mine["end_s"], src["end_s"])
    assert np.allclose(mine["confidence"], src["event_confidence"])
    a = pd.read_csv(P.anomaly_events / "anomaly_events_test.csv").set_index("event_id")
    mine_a = ev[ev["event_type"] == "anomaly_event"].set_index("event_id").loc[a.index]
    assert np.allclose(mine_a["anomaly_score"], a["score_mean"])
    assert ev["duration_s"].ge(0).all() and ev["ground_truth_label"].notna().all()


@needs_data
def test_metrics_are_copied_not_recomputed(P):
    m = D.load_metrics(P)
    r6 = json.loads(P.p6.read_text())
    v = m[(m["phase"] == "6") & (m["split"] == "test") & (m["task"].str.endswith("IoU 0.3")) & (m["metric"] == "f1")]["value"].iloc[0]
    assert v == pytest.approx(r6["final_test"]["bouts"]["0.3"]["f1"])
    au = json.loads(P.p8.read_text())["audit"]["corrected_local_mean_deletion"]
    x = m[(m["phase"] == "8")].set_index("metric")["value"]
    assert x["median_p_after"] == pytest.approx(au["occ_local_mean_12.5pct_p_median"])
    assert x["mean_drop_vs_random"] == pytest.approx(au["occ_local_mean_12.5pct_drop_vs_random"]["mean"])
    assert set(m["split"]) <= {"validation", "test", "val+test examples"}


@needs_data
def test_xai_outputs_match_phase8(P):
    xe = D.load_xai_examples(P)
    assert len(xe) == 74 and xe["has_noise_floor_maps"].all() and xe["has_local_mean_maps"].all()
    aud = json.loads(P.p8_audit_example.read_text())
    A = D.load_xai_arrays(P, aud["example_id"])
    assert A["del_occlusion"][2] == pytest.approx(aud["stored_del_occlusion_step2"], abs=1e-6)
    assert A["lm_occ_local_mean"].shape == (16, 8) and A["cam"].shape == (16, 4) and np.isfinite(A["lm_occ_local_mean"]).all()
    with pytest.raises(D.DataUnavailable):
        D.load_xai_arrays(P, "no-such-example")


# ----------------------------------------------------------------------------- pure logic

def _ev():
    return pd.DataFrame({"event_id": list("abcd"), "recording_id": ["r1", "r1", "r2", "r1"],
                         "event_type": ["srkw_event", "anomaly_event", "srkw_event", "unfamiliar_segment"],
                         "start_s": [0.0, 10.0, 5.0, 30.0], "end_s": [5.0, 20.0, 9.0, 40.0],
                         "confidence": [0.9, np.nan, np.nan, np.nan], "anomaly_score": [50.0, 60.0, np.nan, 55.0]})


def test_filter_events_rules():
    ev = _ev()
    assert list(D.filter_events(ev, recordings=["r1"])["event_id"]) == ["a", "b", "d"]
    assert list(D.filter_events(ev, types=["srkw_event"])["event_id"]) == ["a", "c"]
    # confidence only constrains SRKW events; a NaN confidence fails the filter
    assert list(D.filter_events(ev, min_confidence=0.5)["event_id"]) == ["a", "b", "d"]
    assert list(D.filter_events(ev, min_anomaly=55)["event_id"]) == ["b", "d"]         # NaN anomaly dropped
    assert list(D.filter_events(ev, t0=8, t1=31)["event_id"]) == ["b", "c", "d"]
    assert D.filter_events(ev.iloc[:0], types=["srkw_event"]).empty                    # empty table


def test_ground_truth_attachment_uses_verified_annotations_only():
    ev = _ev()
    ann = pd.DataFrame({"recording_id": ["r1", "r1", "r2"], "mapped_label": ["toothed_whale", "", "vessel"],
                        "original_label": ["call", "?", "vessel"], "start_s": [1.0, 11.0, np.nan], "end_s": [2.0, 12.0, np.nan],
                        "kind": ["event annotation (human verified)", "uncertain / excluded", "recording-level label (weak, no timestamps)"]})
    g = D.attach_ground_truth(ev, ann).set_index("event_id")
    assert g.loc["a", "ground_truth_label"] == "toothed_whale"
    assert g.loc["b", "ground_truth_label"] == "no overlapping annotation"          # the '?' region is not ground truth
    assert g.loc["c", "annotation_available"] == "recording-level only" and g.loc["c", "recording_level_label"] == "vessel"


def test_missing_files_raise_readable_errors(tmp_path):
    (tmp_path / "configs").mkdir()
    P = Paths(tmp_path)
    with pytest.raises(D.DataUnavailable, match="recording manifest"):
        D.load_recordings(P)
    with pytest.raises(D.DataUnavailable, match="Phase 7"):
        D.load_windows(P)
    with pytest.raises(D.DataUnavailable):
        D.load_events(P)
    assert D.load_metrics(P).empty                                                    # metrics page shows "not available"
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(D.DataUnavailable, match="not valid JSON"):
        D.read_json(bad, "bad")
    with pytest.raises(D.DataUnavailable, match="missing columns"):
        D.require_columns(pd.DataFrame({"a": [1]}), ["a", "b"], "x")


# ----------------------------------------------------------------------------- audio

def _wav(tmp_path, sr=32000, dur=12.0, ch=1, f=2000.0, name="t.wav"):
    t = np.arange(int(sr * dur)) / sr
    x = 0.3 * np.sin(2 * np.pi * f * t)
    data = np.stack([x, 0.5 * x], 1) if ch == 2 else x
    p = tmp_path / name
    sf.write(p, data, sr)
    return p


def test_segment_extraction_and_channel_rule(tmp_path):
    p = _wav(tmp_path, ch=2)
    x, sr = read_segment(p, 2.0, 5.0, "first")
    assert sr == 32000 and len(x) == 3 * 32000
    xm, _ = read_segment(p, 2.0, 5.0, "mean")
    assert np.allclose(xm, 0.75 * x, atol=1e-4)                                      # 16-bit file quantisation
    xe, _ = read_segment(p, 11.0, 20.0)                                               # clipped at the end
    assert len(xe) == 32000
    for a, b in ((5, 5), (20, 25)):
        with pytest.raises(ValueError):
            read_segment(p, a, b)
    with pytest.raises(ValueError):
        read_segment(p, 0, 500)                                                       # longer than the 120 s limit
    with pytest.raises(FileNotFoundError):
        read_segment(tmp_path / "missing.wav", 0, 1)


def test_log_mel_axes_and_frequency_alignment(tmp_path):
    p = _wav(tmp_path, f=3000.0)
    x, sr = read_segment(p, 0, 4)
    S, t, c = log_mel(x, sr, fmax=16000)
    assert S.shape[0] == 128 and S.shape[1] == len(t) and np.all(np.diff(t) > 0) and np.isfinite(S).all()
    assert abs(c[int(np.argmax(S.mean(1)))] - 3000) < 150                             # energy in the right mel band
    fb, centres = mel_filterbank(32000, 1024, 64, 60, 16000)
    assert fb.shape == (64, 513) and np.all(np.diff(centres) > 0)
    with pytest.raises(ValueError):
        log_mel(np.zeros(100), 32000)


def test_wav_bytes_playable_and_downsampled():
    x = np.sin(np.linspace(0, 1000, 250000)).astype(np.float32)
    b = wav_bytes(x, 250000)
    info = sf.info(io.BytesIO(b))
    assert info.samplerate == 48000 and info.format == "WAV" and info.frames > 0
    assert sf.info(io.BytesIO(wav_bytes(np.zeros(1000, np.float32), 16000))).frames == 1000     # silence: no division error


def test_upload_validation(tmp_path):
    good = _wav(tmp_path, sr=44100, dur=8.0).read_bytes()
    info = validate_upload("a.wav", good)
    assert info["sample_rate"] == 44100 and abs(info["duration_s"] - 8.0) < 1e-6
    cases = {("a.txt", good): "unsupported", ("a.wav", b""): "empty", ("a.wav", b"RIFF0000WAVEjunk" * 10): "decoded",
             ("a.wav", _wav(tmp_path, dur=2.0, name="s.wav").read_bytes()): "at least",
             ("a.wav", _wav(tmp_path, sr=8000, name="l.wav").read_bytes()): "below 16 kHz"}
    for (name, data), msg in cases.items():
        with pytest.raises(ValueError, match=msg):
            validate_upload(name, data)
    sil = tmp_path / "z.wav"
    sf.write(sil, np.zeros(32000 * 12), 32000)
    with pytest.raises(ValueError, match="silence"):
        validate_upload("z.wav", sil.read_bytes())
    nan = tmp_path / "n.wav"
    sf.write(nan, np.full(32000 * 12, np.nan, np.float32), 32000, subtype="FLOAT")
    with pytest.raises(ValueError, match="NaN"):
        validate_upload("n.wav", nan.read_bytes())


# ----------------------------------------------------------------------------- exports

def test_csv_export_contains_exact_records():
    from oceansentinel.dashboard.reports import CSV_COLUMNS, events_csv
    ev = _ev()
    rec = pd.DataFrame({"recording_id": ["r1", "r2"], "source_dataset": ["s1", "s2"]})
    out = pd.read_csv(io.BytesIO(events_csv(D.filter_events(ev, types=["srkw_event"]), rec)))
    assert list(out.columns) == CSV_COLUMNS and list(out["event_id"]) == ["a", "c"]
    assert list(out["start_time_seconds"]) == [0.0, 5.0] and list(out["source_dataset"]) == ["s1", "s2"]


def test_pdf_export_valid_including_empty():
    from oceansentinel.dashboard.reports import events_pdf
    ev = _ev().assign(raw_start_s=0.0, raw_end_s=1.0, unknown_state="known", ground_truth_label="")
    rec = pd.DataFrame({"recording_id": ["r1", "r2"], "source_dataset": ["s", "s"], "split": ["val", "val"], "duration_seconds": [60.0, 60.0],
                        "sample_rate": [32000, 32000], "site_id": ["x", "x"], "recording_date": ["2020-01-01"] * 2})
    S = np.random.default_rng(0).normal(size=(128, 50))
    b = events_pdf(ev, rec, {"k": "v", "anomaly_threshold": 53.1},
                   [{"S": S, "t": np.arange(50) * 0.01, "centres": np.linspace(60, 16000, 128), "t0": 0.0, "title": "x"}],
                   [{"spectrogram": np.zeros((500, 128)), "occ": np.zeros((16, 8)), "title": "y"}])
    assert b[:5] == b"%PDF-" and b.rstrip().endswith(b"%%EOF")
    e = events_pdf(ev.iloc[:0], rec, {"k": "v"})
    assert e[:5] == b"%PDF-"


# ----------------------------------------------------------------------------- services

def test_uploads_are_isolated_and_cache_is_bounded(tmp_path):
    from oceansentinel.dashboard.services import clear_uploads, list_uploads, prune_cache, store_upload
    (tmp_path / "configs").mkdir()
    (tmp_path / "data").mkdir()
    keep = tmp_path / "data" / "original.wav"
    keep.write_bytes(b"x")
    P = Paths(tmp_path)
    P.ensure_writable()
    f = store_upload(P, "../../evil name.wav", b"abc")
    assert f.parent.parent == P.uploads and f.name == "upload_evilname.wav" and len(list_uploads(P)) == 1
    assert clear_uploads(P) == 1 and keep.exists() and list_uploads(P) == []
    d = tmp_path / "c"
    d.mkdir()
    for i in range(5):
        (d / f"{i}.npz").write_bytes(b"0")
    assert prune_cache(d, 3) == 2 and len(list(d.glob("*.npz"))) == 3


TF_OK = (ROOT / ".venv-tf/Scripts/python.exe").exists() or (ROOT / ".venv-tf/bin/python").exists()


@pytest.mark.skipif(not (TF_OK and HAVE_DATA), reason="TensorFlow environment or project outputs missing")
def test_upload_pipeline_end_to_end_reproduces_stored_predictions(P):
    """Run the real Perch worker on an existing validation recording and compare with Phase 6/7."""
    from oceansentinel.dashboard.services import FrozenPipeline, TFBridge
    rec = D.load_recordings(P)
    r = rec[(rec["split"] == "val") & (rec["source_dataset"] == "orcasound_podcast")].iloc[0]
    out = P.cache / "pytest_embed.npz"
    res = TFBridge(P).run("embed", P.root / r["file_path"], out, channel_method=r["channel_method"], recording_id=r["recording_id"])
    with np.load(out) as z:
        E, st = z["embeddings"], z["start_s"]
    w = FrozenPipeline(P).windows(E, st, r["recording_id"])
    ref = D.load_windows(P, ["val"])
    ref = ref[ref["recording_id"] == r["recording_id"]].sort_values("start_s")
    assert res["windows"] == len(ref) and np.allclose(w["start_s"], ref["start_s"])
    assert np.abs(w["p_srkw"].to_numpy() - ref["p_srkw"].to_numpy()).max() < 0.02          # fp16 storage of the reference
    assert (w["state"].to_numpy() == ref["state"].to_numpy()).mean() > 0.98
    out.unlink()


# ----------------------------------------------------------------------------- headless render of every page

PAGES = ["overview", "recordings", "timeline", "events", "anomaly", "xai", "analytics", "reports"]


@needs_data
@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exceptions(page):
    from streamlit.testing.v1 import AppTest
    script = (f"from oceansentinel.dashboard import ui\nui.setup_page()\nfrom oceansentinel.dashboard.views import {page}\n"
              f"{page}.render()\n")
    at = AppTest.from_string(script, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_missing_models_and_tf_env_are_reported(tmp_path):
    from oceansentinel.dashboard.services import BridgeError, FrozenPipeline, TFBridge
    (tmp_path / "configs").mkdir()
    P = Paths(tmp_path)
    ok, msg = TFBridge(P).available()
    assert not ok and "TensorFlow environment not found" in msg
    with pytest.raises(BridgeError):
        TFBridge(P).run("embed", tmp_path / "x.wav", tmp_path / "o.npz")
    with pytest.raises(D.DataUnavailable, match="Phase 4B Perch head"):
        FrozenPipeline(P)


@needs_data
def test_recording_without_events_and_with_unknowns(loaded):
    rec, _, win, ev = loaded
    scored = set(win["recording_id"])
    no_ev = scored - set(ev.loc[ev["event_type"] == "srkw_event", "recording_id"])
    assert no_ev                                                     # such recordings exist and filter to an empty SRKW table
    rid = sorted(no_ev)[0]
    assert D.filter_events(ev, recordings=[rid], types=["srkw_event"]).empty
    unk = win.groupby("recording_id")["state"].apply(lambda s: (s == "potentially_unfamiliar").any())
    assert unk.any()
    long_rec = rec.sort_values("duration_seconds").iloc[-1]
    assert long_rec["duration_seconds"] > 1000                       # the 47 min humpback file loads lazily by segment


def test_upload_names_cannot_escape_or_hit_devices(tmp_path):
    """Phase 10 security fix: '..', '...', device names, absolute and over-long names stay inside the folder."""
    from oceansentinel.dashboard.services import safe_upload_name, store_upload
    (tmp_path / "configs").mkdir()
    P = Paths(tmp_path)
    P.ensure_writable()
    for name in ("CON.wav", "nul.flac", "a" * 300 + ".wav", "..\\..\\evil.wav", "/etc/x.ogg", "C:\\Windows\\x.wav", ".wav", "x.WAV"):
        f = store_upload(P, name, name.encode())
        assert f.is_file() and f.parent.parent == P.uploads and f.name.startswith("upload_") and len(f.name) < 100
    for bad in ("..", "...", "nul", "x.exe", "noext"):
        with pytest.raises(ValueError):
            safe_upload_name(bad)
