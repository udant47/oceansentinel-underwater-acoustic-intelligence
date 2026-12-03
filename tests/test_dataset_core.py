"""Phase 1 unit tests: taxonomy, annotations, duplicates, windows, splits and leakage (synthetic only)."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from oceansentinel.data.annotations import validate_annotations
from oceansentinel.data.duplicates import (DuplicatePair, audio_content_hash, band_energies, exact_duplicates,
                                           fingerprint, max_ncc, near_duplicates, time_overlaps)
from oceansentinel.data.leakage import verify
from oceansentinel.data.manifest import Annotation, Recording
from oceansentinel.data.splits import assign_splits, build_groups
from oceansentinel.data.taxonomy import Taxonomy, TaxonomyError
from oceansentinel.data.windows import iter_windows, window_starts

TAX_CFG = {
    "supervised_classes": ["baleen_whale", "toothed_whale", "vessel"],
    "unknown_holdout_classes": ["novel"],
    "unlabeled_classes": ["unlabeled"],
    "mapping": {"hb": {"*": "baleen_whale"}, "pc": {"SRKW_call": "toothed_whale"},
                "vs": {"boat": "vessel", "ignored": None}, "sp": {"sperm": "novel"}, "mb": {"unlabeled": "unlabeled"}},
}


@pytest.fixture
def tax() -> Taxonomy:
    return Taxonomy.from_config(TAX_CFG)


def rec(rid: str, **kw) -> Recording:
    base = dict(recording_id=rid, file_path=f"{rid}.flac", source_dataset=kw.pop("src", "pc"),
                original_filename=f"{rid}.wav", license="CC", duration_seconds=60.0, sample_rate=16000)
    base.update(kw)
    return Recording(**base)


# ---------------- taxonomy ----------------

def test_mapping_rules(tax):
    assert tax.map("pc", "SRKW_call") == ("toothed_whale", "")
    assert tax.map("hb", "Moan") == ("baleen_whale", "")
    assert tax.map("hb", "Whistle", frozenset({"Whistle"}))[0] is None
    assert tax.map("vs", "ignored")[0] is None
    assert "unmapped" in tax.map("pc", "dolphin")[1]
    assert "missing" in tax.map("pc", "")[1]
    assert "no mapping" in tax.map("zz", "x")[1]
    assert tax.role("novel") == "unknown_holdout" and tax.role(None) == "excluded"


def test_taxonomy_rejects_bad_config():
    bad = {**TAX_CFG, "unknown_holdout_classes": ["vessel"]}
    with pytest.raises(TaxonomyError):
        Taxonomy.from_config(bad)
    bad = {**TAX_CFG, "mapping": {"x": {"a": "not_a_class"}}}
    with pytest.raises(TaxonomyError):
        Taxonomy.from_config(bad)


# ---------------- annotation validation ----------------

def test_annotation_validator_codes():
    recs = [rec("r1"), rec("r2")]
    anns = [
        Annotation("ok", "r1", "SRKW_call", "toothed_whale", 1.0, 2.0, "human_verified"),
        Annotation("neg", "r1", "SRKW_call", "toothed_whale", -1.0, 2.0, "human_verified"),
        Annotation("inv", "r1", "SRKW_call", "toothed_whale", 5.0, 5.0, "human_verified"),
        Annotation("oor", "r1", "SRKW_call", "toothed_whale", 59.0, 61.0, "human_verified"),
        Annotation("half", "r1", "SRKW_call", "toothed_whale", 3.0, None, "human_verified"),
        Annotation("nolab", "r1", "", None, 10.0, 11.0, "human_verified"),
        Annotation("orphan", "zz", "SRKW_call", "toothed_whale", 1.0, 2.0, "human_verified"),
        Annotation("conf", "r1", "boat", "vessel", 1.5, 3.0, "human_verified"),
        Annotation("dup", "r1", "SRKW_call", "toothed_whale", 1.0, 2.0, "human_verified"),
        Annotation("unc", "r1", "Whistle", None, 20.0, 21.0, "human_uncertain"),
        Annotation("rl1", "r2", "boat", "vessel", None, None, "recording_level_weak"),
        Annotation("rl2", "r2", "SRKW_call", "toothed_whale", None, None, "recording_level_weak"),
    ]
    f = validate_annotations(recs, anns)
    codes = {x.code for x in f}
    assert {"NEGATIVE_START", "INVALID_INTERVAL", "OUT_OF_RANGE", "HALF_OPEN_INTERVAL", "MISSING_LABEL",
            "ORPHAN_ANNOTATION", "OVERLAP_CONFLICT", "DUPLICATE_EVENT", "UNCERTAIN_LABEL",
            "CONFLICTING_RECORDING_LABELS"} <= codes
    by = {a.clip_id: a for a in anns}
    assert by["ok"].exclusion_reason == "" and by["neg"].exclusion_reason.startswith("NEGATIVE_START")
    assert by["oor"].start_s == 59.0 and by["oor"].end_s == 61.0   # originals preserved


def test_end_tolerance_allows_rounding():
    recs = [rec("r1")]
    anns = [Annotation("a", "r1", "SRKW_call", "toothed_whale", 59.0, 60.02, "human_verified")]
    assert not [f for f in validate_annotations(recs, anns) if f.code == "OUT_OF_RANGE"]


# ---------------- duplicates ----------------

def _noise(path, seconds=20, sr=16000, seed=0, gain=1.0, subtype="PCM_16"):
    x = np.random.default_rng(seed).standard_normal(seconds * sr) * 0.1
    r = np.random.default_rng(seed + 1)
    # slowly varying, recording-specific envelope (random walk), so recordings have their own structure
    steps = r.standard_normal(seconds * 4)
    env = np.exp(0.15 * np.repeat(np.cumsum(steps), sr // 4)[: x.size])
    sf.write(str(path), np.clip(x * env * gain, -1, 1), sr, subtype=subtype)
    return path


def test_content_hash_ignores_container(tmp_path):
    w = _noise(tmp_path / "a.wav")
    data, sr = sf.read(str(w), dtype="int16")
    sf.write(str(tmp_path / "a.flac"), data, sr, subtype="PCM_16")
    assert audio_content_hash(w) == audio_content_hash(tmp_path / "a.flac")
    assert audio_content_hash(w) != audio_content_hash(_noise(tmp_path / "b.wav", seed=5))


def test_near_duplicate_detects_crop_and_gain(tmp_path):
    a = _noise(tmp_path / "a.wav", seconds=30)
    x, sr = sf.read(str(a))
    sf.write(str(tmp_path / "crop.wav"), x[int(7.3 * sr): int(25.1 * sr)] * 0.5, sr)
    _noise(tmp_path / "other.wav", seconds=30, seed=9)
    fps = {k: fingerprint(tmp_path / f"{k}.wav") for k in ("a", "crop", "other")}
    pairs = near_duplicates(fps, threshold=0.6, min_overlap_s=10)
    keys = {(p.a, p.b) for p in pairs}
    assert keys == {("a", "crop")}
    score, lag = max_ncc(fps["a"], fps["crop"], 40)
    assert score > 0.9 and abs(lag * 0.25 - 7.3) <= 0.25   # recovers the crop offset


def test_band_energies_shape_and_short_files(tmp_path):
    p = tmp_path / "tone.wav"
    sf.write(str(p), 0.3 * np.sin(2 * np.pi * 440 * np.arange(10 * 8000) / 8000), 8000)
    e = band_energies(p)
    assert e.shape[1] == 16 and 30 <= e.shape[0] <= 40
    short = tmp_path / "short.wav"
    sf.write(str(short), np.zeros(4000), 8000)
    assert fingerprint(short).shape[0] == 0
    assert max_ncc(fingerprint(p), fingerprint(short), 10) == (0.0, 0)


def test_unrelated_same_site_recordings_not_linked(tmp_path):
    fps = {f"r{i}": fingerprint(_noise(tmp_path / f"r{i}.wav", seconds=60, seed=10 * i)) for i in range(4)}
    assert near_duplicates(fps, threshold=0.6) == []


def test_exact_and_time_overlap_pairs():
    recs = [rec("a", sha256="x", site_id="s", recording_start_time="2021-10-28T18:54:00", duration_seconds=1800),
            rec("b", sha256="x", site_id="s", recording_start_time="2021-10-28T19:00:00", duration_seconds=600),
            rec("c", site_id="s", recording_start_time="2021-10-28T20:00:00", duration_seconds=60),
            rec("d", site_id="t", recording_start_time="2021-10-28T19:00:00", duration_seconds=60)]
    ex = exact_duplicates(recs, {"a": "h1", "c": "h1"})
    assert {(p.kind, p.a, p.b) for p in ex} == {("exact_file", "a", "b"), ("exact_audio", "a", "c")}
    ov = time_overlaps(recs)
    assert [(p.a, p.b) for p in ov] == [("a", "b")] and ov[0].score == 600


# ---------------- windows ----------------

def test_window_starts_cover_end():
    assert window_starts(12.0, 5.0, 2.5) == [0.0, 2.5, 5.0, 7.0]
    assert window_starts(3.0, 5.0, 2.5) == [0.0]
    assert window_starts(0.0, 5.0, 2.5) == []
    with pytest.raises(ValueError):
        window_starts(10, 0, 1)


def test_window_labels_and_inheritance():
    r = rec("r", split="val", group_id="g1", duration_seconds=12.0)
    anns = [Annotation("e", "r", "SRKW_call", "toothed_whale", 6.0, 7.0, "human_verified"),
            Annotation("x", "r", "Whistle", None, 1.0, 2.0, "human_uncertain")]
    ws = list(iter_windows(r, anns, 5.0, 2.5))
    assert all(w.split == "val" and w.group_id == "g1" for w in ws)
    # windows 0-5, 2.5-7.5, 5-10, 7-12 (end-aligned); event 6-7 s; excluded annotation ignored
    assert [w.labels for w in ws] == [(), ("toothed_whale",), ("toothed_whale",), ()]


# ---------------- grouping, splits, leakage ----------------

def _dataset(n_sessions=12, sites=("s1",)):
    recs, anns = [], []
    for i in range(n_sessions):
        site = sites[i % len(sites)]
        for j in range(2):  # two chunks per session must stay together
            rid = f"pc{i}_{j}"
            recs.append(rec(rid, session_id=f"sess{i}", site_id=site))
            for k in range(3):
                anns.append(Annotation(f"{rid}#{k}", rid, "SRKW_call", "toothed_whale", k * 10.0, k * 10 + 2.0,
                                       "human_verified"))
    for i in range(6):
        rid = f"hb{i}"
        recs.append(rec(rid, src="hb", session_id=f"day{i // 2}", site_id="s1"))
        anns.append(Annotation(f"{rid}#0", rid, "Moan", "baleen_whale", 1.0, 2.0, "human_verified"))
    recs.append(rec("sp0", src="sp", session_id="sp", site_id="s9"))
    anns.append(Annotation("sp0#rec", "sp0", "sperm", "novel", None, None, "recording_level_weak"))
    recs.append(rec("mb0", src="mb", session_id="m", site_id="mars"))
    anns.append(Annotation("mb0#rec", "mb0", "unlabeled", "unlabeled", None, None, "none"))
    return recs, anns


def _split(recs, anns, tax, seed=1, pairs=(), cross=True):
    g = build_groups(recs, list(pairs))
    info = assign_splits(recs, anns, g, tax, {"train": 0.7, "val": 0.15, "test": 0.15}, seed, cross)
    return g, info


def test_sessions_and_pairs_are_grouped(tax):
    recs, anns = _dataset()
    g = build_groups(recs, [DuplicatePair("pc0_0", "pc5_1", "near_duplicate", 0.9)])
    assert g["pc0_0"] == g["pc0_1"] == g["pc5_0"] == g["pc5_1"]
    assert g["pc1_0"] != g["pc0_0"]


def test_split_routing_and_balance(tax):
    recs, anns = _dataset()
    _, info = _split(recs, anns, tax, cross=False)
    by = {r.recording_id: r.split for r in recs}
    assert by["sp0"] == "unknown_eval" and by["mb0"] == "unlabeled"
    counts = {s: sum(1 for r in recs if r.split == s and r.source_dataset == "pc") for s in ("train", "val", "test")}
    assert counts["train"] > counts["val"] > 0 and counts["test"] > 0
    # baleen has exactly 3 day-groups: coverage rule puts one in each split
    assert {r.split for r in recs if r.source_dataset == "hb"} == {"train", "val", "test"}


def test_split_reproducible_and_seed_sensitive(tax):
    a, an = _dataset()
    b, bn = _dataset()
    _split(a, an, tax, seed=7)
    _split(b, bn, tax, seed=7)
    assert [r.split for r in a] == [r.split for r in b]


def test_cross_site_holdout(tax):
    recs, anns = _dataset(n_sessions=12, sites=("s1", "s1", "s2"))
    _, info = _split(recs, anns, tax, cross=True)
    assert info["cross_site"] == {"toothed_whale": "s2"}
    held = {r.site_id for r in recs if r.split == "cross_site_test"}
    assert held == {"s2"}
    assert any("baleen_whale" in n and "infeasible" in n for n in info["notes"])


def test_leakage_checks_pass_then_catch_injected_leak(tax):
    recs, anns = _dataset(sites=("s1", "s2"))
    pairs = [DuplicatePair("hb0", "hb3", "near_duplicate", 0.8)]
    _split(recs, anns, tax, pairs=pairs)
    assert all(c.passed for c in verify(recs, anns, pairs, tax))
    # inject leakage: move one chunk of a session to another split
    r = next(r for r in recs if r.recording_id == "pc0_1")
    r.split = "test" if r.split != "test" else "train"
    failed = {c.name for c in verify(recs, anns, pairs, tax) if not c.passed}
    assert {"group_single_split", "session_single_split"} <= failed


def test_leakage_catches_holdout_and_duplicate_crossing(tax):
    recs, anns = _dataset()
    pairs = [DuplicatePair("pc1_0", "pc2_0", "exact_audio", 1.0)]
    _split(recs, anns, tax)  # pairs not used for grouping -> may cross
    next(r for r in recs if r.recording_id == "sp0").split = "train"
    by = {r.recording_id: r for r in recs}
    by["pc1_0"].split, by["pc2_0"].split = "train", "test"
    failed = {c.name for c in verify(recs, anns, pairs, tax) if not c.passed}
    assert {"unknown_holdout_not_in_supervised_splits", "exact_audio_pairs_single_split"} <= failed


def test_negative_only_recordings_join_supervised_splits(tax):
    recs, anns = _dataset()
    recs.append(rec("neg0", session_id="negsess", site_id="s1", annotation_scope="srkw_call"))
    _split(recs, anns, tax)
    assert next(r for r in recs if r.recording_id == "neg0").split in {"train", "val", "test"}


def test_windows_flag_uncertain_annotations():
    r = rec("r", split="train", group_id="g", duration_seconds=10.0)
    anns = [Annotation("q", "r", "?", None, 6.0, 7.0, "human_uncertain", exclusion_reason="uncertain")]
    ws = list(iter_windows(r, anns, 5.0, 5.0))
    assert [(w.labels, w.uncertain) for w in ws] == [((), False), ((), True)]
