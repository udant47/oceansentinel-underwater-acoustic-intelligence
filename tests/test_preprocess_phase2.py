"""Phase 2 tests: channels, resampling/anti-aliasing, normalisation, QC, windows/alignment, adapters,
pipeline split inheritance and reproducibility. Synthetic signals only."""

from __future__ import annotations

import gzip
import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from oceansentinel.data.audio_io import load_audio, read_metadata, resample
from oceansentinel.data.manifest import Annotation, Recording, write_annotations, write_recordings
from oceansentinel.data.taxonomy import Taxonomy
from oceansentinel.preprocess import channels as ch
from oceansentinel.preprocess import qc
from oceansentinel.preprocess.adapters import get_adapter
from oceansentinel.preprocess.normalize import normalize, perch_hoplite_normalize
from oceansentinel.preprocess.windowing import window_rows
from oceansentinel.utils.config import load_config
from oceansentinel.utils.storage import StorageMonitor

REPO = Path(__file__).resolve().parents[1]
PCFG = load_config(root=REPO, overrides=["configs/datasets.yaml", "configs/preprocess.yaml"]) \
    if (REPO / "configs/preprocess.yaml").exists() else None
QC = PCFG.get("preprocess.qc")
CHC = PCFG.get("preprocess.channels")
BB = PCFG.get("preprocess.backbones")
TAX = Taxonomy.from_config(PCFG.get("taxonomy"))


def tone(f, sr, dur=1.0, amp=0.5):
    return (amp * np.sin(2 * np.pi * f * np.arange(int(sr * dur)) / sr)).astype(np.float32)


def level_db(x, sr, f):
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    fr = np.fft.rfftfreq(x.size, 1 / sr)
    return 20 * np.log10(spec[np.abs(fr - f) < 3].max() + 1e-12)


# ---------------- loading, sample rate, mono ----------------

def test_sample_rate_detection_and_mono(tmp_path):
    for sr in (16000, 20000, 44100, 250000):
        p = tmp_path / f"a{sr}.flac"
        sf.write(str(p), np.stack([tone(100, sr), tone(100, sr)], 1), sr)
        assert read_metadata(p).sample_rate == sr and read_metadata(p).channels == 2
        assert load_audio(p).samples.ndim == 1


# ---------------- channels ----------------

def test_channel_policy_cases():
    rng = np.random.default_rng(0)
    s = rng.standard_normal(20000).astype(np.float32) * 0.1
    ident = ch.analyse(np.stack([s, s], 1))
    assert ch.choose_method(ident, CHC)[0] == "first"
    coherent = ch.analyse(np.stack([s, 0.9 * s], 1))
    assert ch.choose_method(coherent, CHC)[0] == "mean"
    anti = ch.analyse(np.stack([s, -s], 1))
    assert anti.downmix_gain_db < -100 and ch.choose_method(anti, CHC)[0] == "energy_select"
    indep = ch.analyse(np.stack([s, rng.standard_normal(20000).astype(np.float32) * 0.1], 1))
    assert ch.choose_method(indep, CHC)[0] == "energy_select"
    dead = ch.analyse(np.stack([s, s * 0.01 + rng.standard_normal(20000).astype(np.float32) * 1e-4], 1))
    m, reason = ch.choose_method(dead, CHC)
    assert m == "energy_select" and "differ" in reason
    assert ch.choose_method(ch.analyse(s), CHC)[0] == "first"


def test_phase_cancellation_is_avoided():
    s = tone(440, 16000)
    data = np.stack([s, -s], 1)
    stats = ch.analyse(data)
    assert np.abs(ch.apply(data, "mean")).max() < 1e-6          # naive average destroys the signal
    out = ch.apply(data, *ch.choose_method(stats, CHC)[:1], stats)
    assert np.abs(out).max() == pytest.approx(0.5, abs=1e-3)      # policy keeps it


def test_channel_apply_methods_and_errors():
    data = np.stack([np.ones(4), 3 * np.ones(4)], 1).astype(np.float32)
    assert ch.apply(data, "left")[0] == 1 and ch.apply(data, "right")[0] == 3 and ch.apply(data, "mean")[0] == 2
    assert ch.apply(data, "energy_select")[0] == 3
    with pytest.raises(ValueError):
        ch.apply(data, "nope")
    with pytest.raises(ValueError):
        ch.choose_method(ch.analyse(data), {"policy": "nope"})


def test_streaming_channel_analysis_matches(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((40000, 2)).astype(np.float32) * 0.1
    x[:, 1] = 0.7 * x[:, 0] + 0.2 * x[:, 1]
    p = tmp_path / "s.wav"
    sf.write(str(p), x, 8000, subtype="FLOAT")
    a, b = ch.analyse(x), ch.analyse_file(p, seconds=5, segments=1, chunk=7000)
    assert a.correlation == pytest.approx(b.correlation, abs=1e-6) and a.rms_db == pytest.approx(b.rms_db)


# ---------------- resampling / anti-aliasing ----------------

@pytest.mark.parametrize("src,dst", [(44100, 32000), (44100, 16000), (20000, 16000), (250000, 32000),
                                     (250000, 16000), (16000, 32000), (20000, 32000)])
def test_resampling_preserves_passband(src, dst):
    ny = min(src, dst) / 2
    for f in (0.1 * ny, 0.5 * ny, 0.8 * ny):
        y = resample(tone(f, src, 2.0), src, dst)
        assert y.size == 2 * dst
        assert abs(level_db(y, dst, f) - level_db(tone(f, dst, 2.0), dst, f)) < 0.1


@pytest.mark.parametrize("src,dst", [(44100, 16000), (250000, 32000), (250000, 16000), (20000, 16000)])
def test_resampling_suppresses_aliases(src, dst):
    f = 0.65 * dst                     # 1.3x the target Nyquist; would alias to 0.35*dst
    y = resample(tone(f, src, 2.0), src, dst)
    alias = dst - f
    ref = level_db(tone(alias, dst, 2.0), dst, alias)
    assert ref - level_db(y, dst, alias) > 50


# ---------------- normalisation ----------------

def test_normalization_strategies():
    x = tone(100, 8000) * 0.1
    y, g = normalize(x, "none")
    assert np.array_equal(y, x) and g.gain_db == 0
    y, g = normalize(x, "peak", peak_target=0.9)
    assert np.abs(y).max() == pytest.approx(0.9, rel=1e-4) and g.original_peak_dbfs == pytest.approx(-26.02, abs=0.05)
    y, g = normalize(x, "rms", rms_target_dbfs=-20)
    assert 20 * np.log10(np.sqrt(np.mean(y ** 2))) == pytest.approx(-20, abs=0.01)
    y, _ = normalize(x, "recording_rms", rms_target_dbfs=-20, recording_rms=0.1)
    assert np.abs(y).max() == pytest.approx(0.05, rel=1e-3)   # recording RMS 0.1 == target -20 dBFS -> gain 1
    with pytest.raises(ValueError):
        normalize(x, "recording_rms")
    with pytest.raises(ValueError):
        normalize(x, "lufs")
    assert normalize(np.zeros(10, np.float32), "peak")[1].gain_db == 0     # silence safe


def test_perch_hoplite_normalization_exact():
    f = np.stack([tone(100, 1000) + 0.3, np.zeros(1000, np.float32)])
    out = perch_hoplite_normalize(f, 0.25)
    assert np.abs(out[0]).max() == pytest.approx(0.25, rel=1e-5) and abs(out[0].mean()) < 1e-6
    assert not out[1].any()


# ---------------- QC ----------------

def _fs(tmp_path, x, sr=8000, name="q.wav"):
    p = tmp_path / name
    sf.write(str(p), x, sr, subtype="FLOAT")
    return qc.frame_stats(p, "first", None, QC, 10)


def test_qc_valid_quiet_audio_not_rejected(tmp_path):
    x = np.random.default_rng(0).standard_normal(8000 * 5).astype(np.float32) * 10 ** (-55 / 20)
    m = qc.summarize(_fs(tmp_path, x), QC)
    assert m["qc_status"] == "valid" and -57 < m["rms_dbfs"] < -53     # quiet != invalid


def test_qc_clipping_silence_dc_dropout_jump(tmp_path):
    rng = np.random.default_rng(1)
    clip = np.clip(rng.standard_normal(8000 * 2) * 2, -1, 1).astype(np.float32)
    assert "HEAVY_CLIPPING" in qc.summarize(_fs(tmp_path, clip, name="c.wav"), QC)["qc_reasons"]
    sil = np.zeros(8000 * 2, np.float32)
    m = qc.summarize(_fs(tmp_path, sil, name="s.wav"), QC)
    assert m["qc_status"] == "invalid" and "DIGITAL_SILENCE" in m["qc_reasons"]
    dc = (rng.standard_normal(8000 * 2) * 0.01 + 0.1).astype(np.float32)
    assert "DC_OFFSET" in qc.summarize(_fs(tmp_path, dc, name="d.wav"), QC)["qc_reasons"]
    drop = (rng.standard_normal(8000 * 2) * 0.1).astype(np.float32)
    drop[4000:6000] = 0.0
    m = qc.summarize(_fs(tmp_path, drop, name="p.wav"), QC)
    assert "DROPOUT" in m["qc_reasons"] and m["qc_status"] == "warning"
    jump = (rng.standard_normal(8000 * 2) * 1e-3).astype(np.float32)
    jump[8000:] *= 300
    assert "LEVEL_JUMP" in qc.summarize(_fs(tmp_path, jump, name="j.wav"), QC)["qc_reasons"]


def test_qc_window_slices_and_bands(tmp_path):
    x = np.concatenate([np.zeros(8000 * 2), tone(2000, 8000, 2.0)]).astype(np.float32)
    fs = _fs(tmp_path, x)
    assert qc.summarize(fs, QC, 0, 2)["qc_status"] == "invalid"
    # from 2.2 s (the zero run ends on the tone's first sample, which correctly flags frame 20)
    w = qc.summarize(fs, QC, 2.2, 4)
    assert w["qc_status"] == "valid" and w["band_1000_4000_frac"] > 0.9


def test_qc_long_audio_streams(tmp_path):
    p = tmp_path / "long.wav"
    with sf.SoundFile(str(p), "w", 8000, 1, "PCM_16") as f:
        for _ in range(20):
            f.write((np.random.default_rng(2).standard_normal(8000 * 30) * 0.05).astype(np.float32))
    fs = qc.frame_stats(p, "first", None, QC, 30)
    assert fs.duration_s == pytest.approx(600.0) and len(fs.rms) == 6000
    assert qc.summarize(fs, QC)["qc_status"] == "valid"


def test_qc_invalid_audio(tmp_path):
    p = tmp_path / "bad.wav"
    p.write_bytes(b"RIFF....WAVEjunk")
    with pytest.raises(Exception):
        qc.frame_stats(p, "first", None, QC)


# ---------------- windows & alignment ----------------

def _rec(rid="r", **kw):
    base = dict(recording_id=rid, file_path=f"{rid}.flac", source_dataset="orcasound_podcast", original_filename="x",
                license="CC", duration_seconds=12.0, sample_rate=20000, split="val", group_id="g7",
                annotation_scope="srkw_call")
    base.update(kw)
    return Recording(**base)


def _rows(rec, anns, win=5.0, hop=2.5):
    return window_rows(rec, anns, "t", {"window_s": win, "hop_s": hop, "backbones": ["perch"]}, TAX,
                       min_overlap_s=0.5, exhaustive_scopes={"srkw_call"}, channel_method="first", version="p2.0")


def test_window_boundaries_and_split_inheritance():
    rows = _rows(_rec(), [])
    assert [(r["start_s"], r["end_s"]) for r in rows] == [(0, 5), (2.5, 7.5), (5, 10), (7, 12)]
    assert all(r["split"] == "val" and r["group_id"] == "g7" for r in rows)
    assert {r["label_status"] for r in rows} == {"negative"}
    short = _rows(_rec(duration_seconds=1.2), [])
    assert len(short) == 1 and short[0]["padded_s"] == pytest.approx(3.8)
    assert _rows(_rec(duration_seconds=0.0), []) == []


def test_alignment_partial_and_uncertain():
    anns = [Annotation("a", "r", "call", "toothed_whale", 4.8, 6.0, "human_verified"),   # 0.2 s in w0
            Annotation("q", "r", "?", None, 9.0, 9.5, "human_uncertain", exclusion_reason="uncertain")]
    rows = _rows(_rec(), anns)
    st = [(r["label_status"], r["labels"], r["uncertain"]) for r in rows]
    assert st[0] == ("partial", "", False)                       # 0.2 s < 0.5 s threshold: not a negative
    assert st[1][:2] == ("positive", "toothed_whale") and st[2][0] == "positive"
    assert st[3] == ("uncertain", "", True)                      # touches '?' region: never a negative
    assert rows[1]["max_overlap_s"] == pytest.approx(1.2) and rows[1]["event_coverage"] == 1.0
    short_event = [Annotation("s", "r", "call", "toothed_whale", 11.9, 12.0, "human_verified")]
    assert _rows(_rec(), short_event)[-1]["label_status"] == "positive"   # event shorter than threshold


def test_weak_unknown_unlabeled_and_unannotated():
    vessel = _rec("v", source_dataset="orcasound_vessels", annotation_scope="recording_level", split="train")
    rows = _rows(vessel, [Annotation("v#rec", "v", "boat_passage", "vessel", None, None, "recording_level_weak")])
    assert {(r["label_status"], r["labels"], r["bag_id"]) for r in rows} == {("weak", "vessel", "v")}
    sp = _rec("s", source_dataset="orcasound_sperm_whale", annotation_scope="recording_level", split="unknown_eval")
    rows = _rows(sp, [Annotation("s#rec", "s", "sperm_whale_present_recording_level", "sperm_whale_novel", None, None,
                                 "recording_level_weak")])
    assert {r["label_status"] for r in rows} == {"unknown_holdout"} and rows[0]["bag_id"] == ""
    mb = _rec("m", source_dataset="mbari_pacific_sound", annotation_scope="none", split="unlabeled")
    rows = _rows(mb, [Annotation("m#rec", "m", "unlabeled", "unlabeled", None, None, "none")])
    assert {r["label_status"] for r in rows} == {"unlabeled"}
    hb = _rec("h", source_dataset="orcasound_humpback", annotation_scope="humpback_call")
    rows = _rows(hb, [Annotation("h0", "h", "Moan", "baleen_whale", 1.0, 2.0, "human_verified")])
    assert rows[0]["label_status"] == "positive" and rows[-1]["label_status"] == "unannotated"


# ---------------- adapters ----------------

@pytest.mark.parametrize("name,shape", [("perch", (3, 160000)), ("panns_cnn14", (3, 160000)), ("ast", (3, 1024, 128))])
def test_adapter_shapes_from_44k(name, shape):
    x = np.random.default_rng(0).standard_normal(44100 * 12).astype(np.float32) * 0.05
    win = 10.24 if name == "ast" else 5.0
    b = get_adapter(name, BB).prepare(x, 44100, [(0, win), (1.0, 1.0 + win), (12 - win, 12)])
    assert b.inputs.shape == shape and b.inputs.dtype == np.float32 and np.isfinite(b.inputs).all()
    assert b.sample_rate == (16000 if name == "ast" else 32000)


def test_adapter_padding_short_audio():
    x = tone(500, 20000, 2.0)
    b = get_adapter("perch", BB).prepare(x, 20000, [(0.0, 5.0)])
    assert b.padded_samples == [96000] and b.inputs.shape == (1, 160000)
    a = get_adapter("ast", BB).prepare(x, 20000, [(0.0, 10.24)])
    assert a.inputs.shape == (1, 1024, 128) and a.meta["fbank_frames"] == [1022]


def test_panns_features_shape_and_band():
    p = get_adapter("panns_cnn14", BB)
    f = p.features(p.prepare(tone(1000, 32000, 5.0), 32000, [(0, 5.0)], already_resampled=True).inputs)
    assert f.shape == (1, 1, 501, 64)
    assert int(np.argmax(f[0, 0].mean(axis=0))) in range(15, 30)   # 1 kHz falls in a low-middle mel band


def test_ast_matches_huggingface():
    pytest.importorskip("transformers")
    from transformers import ASTFeatureExtractor

    x = np.random.default_rng(3).standard_normal(163840).astype(np.float32) * 0.05
    ref = ASTFeatureExtractor()(x, sampling_rate=16000, return_tensors="np")["input_values"]
    ours = get_adapter("ast", BB).prepare(x, 16000, [(0.0, 10.24)], already_resampled=True).inputs
    assert np.max(np.abs(ref - ours)) < 1e-5


def test_unknown_adapter():
    with pytest.raises(KeyError):
        get_adapter("wav2vec", BB)


# ---------------- pipeline (synthetic project) ----------------

@pytest.fixture
def p2_project(project):
    for f in ("datasets.yaml", "preprocess.yaml"):
        shutil.copy(REPO / "configs" / f, project / "configs" / f)
    raw = project / "data/raw"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(5)
    recs = [
        Recording("pc:a", "data/raw/a.flac", "orcasound_podcast", "a.wav", "CC", session_id="s1", duration_seconds=20.0,
                  sample_rate=20000, channels=1, annotation_scope="srkw_call", split="train", group_id="g1"),
        Recording("vs:b", "data/raw/b.flac", "orcasound_vessels", "b.wav", "CC", session_id="s2", duration_seconds=12.0,
                  sample_rate=44100, channels=2, annotation_scope="recording_level", split="test", group_id="g2"),
    ]
    sf.write(str(raw / "a.flac"), rng.standard_normal(20000 * 20) * 0.05, 20000)
    sf.write(str(raw / "b.flac"), rng.standard_normal((44100 * 12, 2)) * 0.05, 44100)
    anns = [Annotation("pc:a#0", "pc:a", "call", "toothed_whale", 3.0, 4.5, "human_verified"),
            Annotation("vs:b#rec", "vs:b", "boat_passage", "vessel", None, None, "recording_level_weak")]
    write_recordings(project / "data/manifests/recordings.csv", recs)
    write_annotations(project / "data/manifests/annotations.csv", anns)
    return project


def test_pipeline_end_to_end_and_reproducible(p2_project):
    from oceansentinel.preprocess.pipeline import run

    cfg = load_config(overrides=["configs/datasets.yaml", "configs/preprocess.yaml"])
    before = (p2_project / "data/manifests/recordings.csv").read_bytes()
    s1 = run(cfg, workers=2)
    out = p2_project / "data/processed/windows/train_5s.csv.gz"
    first = gzip.decompress(out.read_bytes())
    run(cfg, workers=1)
    assert gzip.decompress(out.read_bytes()) == first                      # reproducible
    assert (p2_project / "data/manifests/recordings.csv").read_bytes() == before   # Phase 1 untouched
    rows = list(csv.DictReader(gzip.open(out, "rt", encoding="utf-8")))
    by = {r["recording_id"]: set() for r in rows}
    for r in rows:
        by[r["recording_id"]].add(r["split"])
    assert by == {"pc:a": {"train"}, "vs:b": {"test"}}
    assert {r["channel_method"] for r in rows if r["recording_id"] == "vs:b"} == {"energy_select"}
    assert s1["recordings"] == 2 and s1["recording_qc"] == {"valid": 2}
    assert not list((p2_project / "data/processed").rglob("*.flac"))       # no audio copies
    rep = StorageMonitor(cfg).report()
    meta = next(c for c in rep.categories if c.name == "metadata")
    assert meta.bytes > 0 and any("processed" in p for p in meta.paths)
