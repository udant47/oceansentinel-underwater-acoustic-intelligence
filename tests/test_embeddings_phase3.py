"""Phase 3 tests: embedders (real checkpoints when present), HDF5 store, extraction pipeline (resume,
duplicates, metadata/split/identity), and linear-probe label filtering. Real-checkpoint tests are
skipped when checkpoints or frameworks are absent; GPU tests are skipped without CUDA."""

from __future__ import annotations

import gzip
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from oceansentinel.embed.analysis import recording_task, window_task
from oceansentinel.embed.extract import META_COLUMNS, extract
from oceansentinel.embed.models import Embedder
from oceansentinel.embed.store import EmbeddingStore
from oceansentinel.preprocess import channels as ch
from oceansentinel.preprocess.adapters import get_adapter
from oceansentinel.utils.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config(root=REPO, overrides=["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml"])
M = CFG.get("models")
BB = CFG.get("preprocess.backbones")
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TF = importlib.util.find_spec("tensorflow") is not None
PANNS_W = REPO / M["checkpoint_dir"] / "panns_cnn14" / M["panns_cnn14"]["files"]["weights"]
AST_DIR = REPO / M["checkpoint_dir"] / "ast"
PERCH_DIR = REPO / M["checkpoint_dir"] / "perch" / M["perch"]["variant"]


def _cuda() -> bool:
    if not HAS_TORCH:
        return False
    import torch

    return torch.cuda.is_available()


# ---------------- real checkpoints ----------------

@pytest.mark.skipif(not (HAS_TORCH and PANNS_W.exists()), reason="PANNs checkpoint or torch missing")
def test_panns_checkpoint_loads_and_embeds():
    from oceansentinel.embed.models import PannsEmbedder

    e = PannsEmbedder(PANNS_W, "cpu")
    x = get_adapter("panns_cnn14", BB).prepare(np.random.default_rng(0).standard_normal(32000 * 6).astype(np.float32) * 0.05,
                                               32000, [(0, 5), (1, 6)], already_resampled=True).inputs
    assert x.shape == (2, 160000)
    out = e.embed(x)
    assert out["embedding"].shape == (2, 2048) and out["pooled"].shape == (2, 2048)
    assert all(np.isfinite(v).all() for v in out.values())
    again = e.embed(x)
    assert np.array_equal(again["embedding"], out["embedding"])                       # deterministic on CPU
    single = e.embed(x[:1])
    assert np.abs(single["embedding"] - out["embedding"][:1]).max() < 1e-3            # batch consistency


@pytest.mark.skipif(not (HAS_TORCH and PANNS_W.exists()), reason="PANNs checkpoint or torch missing")
def test_panns_front_end_equals_adapter_features():
    import torch
    from oceansentinel.embed.panns_cnn14 import load_cnn14

    mdl = load_cnn14(str(PANNS_W))
    x = np.random.default_rng(1).standard_normal((1, 160000)).astype(np.float32) * 0.1
    with torch.no_grad():
        ck = mdl.logmel(torch.from_numpy(x)).numpy()
    assert np.abs(ck - get_adapter("panns_cnn14", BB).features(x)).max() < 1e-3


@pytest.mark.skipif(not (HAS_TORCH and (AST_DIR / "model.safetensors").exists()), reason="AST checkpoint missing")
def test_ast_checkpoint_loads_and_embeds():
    from oceansentinel.embed.models import ASTEmbedder

    e = ASTEmbedder(AST_DIR, "cpu")
    x = get_adapter("ast", BB).prepare(np.random.default_rng(0).standard_normal(16000 * 11).astype(np.float32) * 0.05,
                                       16000, [(0, 10.24)], already_resampled=True).inputs
    assert x.shape == (1, 1024, 128)
    out = e.embed(x)
    assert out["pooler"].shape == (1, 768) and out["patch_mean"].shape == (1, 768)
    assert all(np.isfinite(v).all() for v in out.values())


@pytest.mark.skipif(not _cuda() or not PANNS_W.exists(), reason="no CUDA")
def test_gpu_inference_matches_cpu_and_fp16_policy():
    from oceansentinel.embed.models import PannsEmbedder

    x = np.random.default_rng(2).standard_normal((4, 160000)).astype(np.float32) * 0.05
    cpu = PannsEmbedder(PANNS_W, "cpu").embed(x)["embedding"]
    gpu = PannsEmbedder(PANNS_W, "cuda").embed(x)["embedding"]
    cos = (cpu * gpu).sum(1) / (np.linalg.norm(cpu, axis=1) * np.linalg.norm(gpu, axis=1))
    assert cos.min() > 0.9999
    with pytest.raises(ValueError):
        PannsEmbedder(PANNS_W, "cpu", "fp16")       # fp16 autocast is only allowed on CUDA


@pytest.mark.skipif(not (HAS_TF and PERCH_DIR.exists()), reason="TensorFlow env / Perch SavedModel missing")
def test_perch_savedmodel_embeds():
    from oceansentinel.embed.models import PerchEmbedder

    e = PerchEmbedder(PERCH_DIR)
    x = get_adapter("perch", BB).prepare(np.random.default_rng(0).standard_normal(32000 * 5).astype(np.float32),
                                         32000, [(0, 5)], already_resampled=True).inputs
    out = e.embed(x)
    assert out["embedding"].shape == (1, 1536) and np.isfinite(out["embedding"]).all()


# ---------------- store ----------------

def test_store_metadata_layers_and_duplicates(tmp_path):
    p = tmp_path / "e.h5"
    cols = {"window_id": "str", "split": "str", "uncertain": "bool", "max_overlap_s": "f4"}
    with EmbeddingStore(p, "w", attrs={"backbone": "x", "embedding_dim": 4}, meta_columns=cols,
                        extra_layers={"aux": 3}) as st:
        st.append(np.ones((2, 4)), "r1", [0, 1], [5, 6],
                  meta={"window_id": ["a", "b"], "split": ["train"] * 2, "uncertain": [False, True],
                        "max_overlap_s": [0.0, 1.5]}, layers={"aux": np.zeros((2, 3))})
        with pytest.raises(ValueError, match="duplicate"):
            st.append(np.ones((1, 4)), "r1", [2], [7], meta={"window_id": ["a"], "split": ["train"],
                                                            "uncertain": [False], "max_overlap_s": [0.0]},
                      layers={"aux": np.zeros((1, 3))})
        with pytest.raises(ValueError, match="meta columns"):
            st.append(np.ones((1, 4)), "r1", [2], [7], meta={"window_id": ["c"]}, layers={"aux": np.zeros((1, 3))})
    with EmbeddingStore(p, "r") as st:
        b = st.read()
    assert list(b.meta["window_id"]) == ["a", "b"] and b.meta["uncertain"].tolist() == [False, True]
    assert b.layers["aux"].shape == (2, 3) and b.embeddings.dtype == np.float16


def test_fp16_storage_fidelity():
    v = np.random.default_rng(0).standard_normal((100, 512)).astype(np.float32) * 3
    r = v.astype(np.float16).astype(np.float32)
    cos = (v * r).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(r, axis=1))
    assert cos.min() > 0.99999


# ---------------- extraction pipeline (fake embedder, synthetic project) ----------------

class FakeEmbedder(Embedder):
    """Deterministic embedding = simple statistics of the input; lets the pipeline be tested without models."""

    name = "fake"
    layers = ("main", "aux")
    dims = {"main": 4, "aux": 2}

    def __init__(self, fail_after: int | None = None) -> None:
        self.calls, self.fail_after = 0, fail_after

    def embed(self, x):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("simulated crash")
        f = x.reshape(len(x), -1)
        main = np.stack([f.mean(1), f.std(1), f.max(1), f.min(1)], 1).astype(np.float32)
        return {"main": main, "aux": main[:, :2] * 2}


def _windows(tmp_path):
    rng = np.random.default_rng(3)
    rows = []
    for rid, split, ln, status in (("rA", "train", 12.0, "positive"), ("rB", "val", 8.0, "negative"),
                                   ("rC", "unknown_eval", 6.0, "unknown_holdout")):
        f = tmp_path / f"{rid}.flac"
        sf.write(str(f), rng.standard_normal(int(32000 * ln)) * 0.05, 32000)
        for i, s in enumerate(np.arange(0, ln - 5 + 1e-9, 2.5)):
            rows.append({"window_id": f"{rid}@w#{i}", "recording_id": rid, "file_path": f.name, "start_s": str(s),
                         "end_s": str(s + 5), "duration_s": "5.0", "padded_s": "0.0", "split": split,
                         "group_id": f"g{rid}", "source_dataset": "src", "labels": "", "label_status": status,
                         "original_labels": "", "annotation_confidence": "", "max_overlap_s": "0",
                         "event_coverage": "0", "uncertain": "False", "qc_status": "valid",
                         "source_sample_rate": "32000", "channel_method": "first"})
    return rows


def test_extract_preserves_identity_split_and_resumes(tmp_path):
    rows = _windows(tmp_path)
    ad = get_adapter("perch", BB)
    out = tmp_path / "emb"
    attrs = {"backbone": "fake", "checkpoint_version": "t", "preprocess_version": "p2.0"}
    with pytest.raises(RuntimeError):
        extract(rows, tmp_path, out, FakeEmbedder(fail_after=1), ad, attrs, {}, batch_size=2)   # crash mid-train
    res = extract(rows, tmp_path, out, FakeEmbedder(), ad, attrs, {}, batch_size=2)
    again = extract(rows, tmp_path, out, FakeEmbedder(), ad, attrs, {}, batch_size=2)
    assert sum(r.windows for r in again.values()) == 0                         # nothing re-embedded
    assert sum(r.skipped_existing for r in again.values()) == len(rows)
    total = 0
    for split in ("train", "val", "unknown_eval"):
        with EmbeddingStore(out / f"{split}.h5", "r") as st:
            b = st.read()
            total += len(b.embeddings)
            assert set(b.meta["split"]) == {split}                              # no split mixing
            assert len(set(b.meta["window_id"])) == len(b.meta["window_id"])    # no duplicates
            exp = {r["window_id"]: r for r in rows if r["split"] == split}
            for wid, rid, s in zip(b.meta["window_id"], b.recording_id, b.start_s):
                assert exp[wid]["recording_id"] == rid and float(exp[wid]["start_s"]) == pytest.approx(float(s))
            assert set(st.meta_columns) == set(META_COLUMNS) and st.layer_names == ["aux"]
            assert b.attrs["preprocess_version"] == "p2.0" and b.attrs["primary_layer"] == "main"
    assert total == len(rows)
    assert res["train"].windows + res.get("val").windows + res["unknown_eval"].windows <= len(rows)


def test_extract_rejects_bad_output(tmp_path):
    class Bad(FakeEmbedder):
        def embed(self, x):
            o = super().embed(x)
            o["main"][0, 0] = np.nan
            return o

    with pytest.raises(ValueError, match="non-finite"):
        extract(_windows(tmp_path), tmp_path, tmp_path / "e", Bad(), get_adapter("perch", BB),
                {"backbone": "b"}, {}, batch_size=4)


def test_channel_choice_reused_from_phase2():
    stats = ch.ChannelStats(2, False, 0.0, (-30.0, -20.0), 10.0, -3.0)
    data = np.stack([np.ones(4), 2 * np.ones(4)], 1).astype(np.float32)
    assert ch.apply(data, "energy_select", stats)[0] == 2


# ---------------- probe data filtering / weak labels / unknown & unlabelled ----------------

def _fake_loaded():
    meta = {
        "label_status": np.array(["positive", "positive", "negative", "partial", "uncertain", "unannotated", "weak",
                                  "weak", "positive", "unknown_holdout", "unlabeled", "negative"], dtype=object),
        "labels": np.array(["toothed_whale", "baleen_whale", "", "toothed_whale", "", "", "vessel", "vessel",
                            "baleen_whale|toothed_whale", "sperm_whale_novel", "unlabeled", ""], dtype=object),
        "uncertain": np.array([False, False, False, False, True, False, False, False, False, False, False, True]),
        "source_dataset": np.array(["orcasound_podcast", "orcasound_humpback", "orcasound_podcast", "x", "x",
                                    "orcasound_humpback", "v", "v", "x", "s", "m", "orcasound_podcast"], dtype=object),
        "group_id": np.array([f"g{i}" for i in range(12)], dtype=object),
        "recording_id": np.array(["r0", "r1", "r2", "r3", "r4", "r1", "rv", "rv", "r8", "rs", "rm", "r2"], dtype=object),
        "split": np.array(["train"] * 12, dtype=object),
    }
    return {"meta": meta, "layers": {"e": np.arange(24, dtype=np.float32).reshape(12, 2)}}


def test_window_task_filtering():
    idx, y, g = window_task(_fake_loaded())
    assert idx.tolist() == [0, 1, 2]                        # partial/uncertain/unannotated/weak/multi/unknown/unlabeled out
    assert y.tolist() == ["toothed_whale", "baleen_whale", "srkw_negative"]
    pidx, py, _ = window_task(_fake_loaded(), podcast_only=True)
    assert pidx.tolist() == [0, 2]


def test_vessel_weak_labels_are_recording_level():
    X, y, g, ids = recording_task(_fake_loaded(), "e")
    assert "rv" in ids and y[ids.index("rv")] == "vessel"
    assert np.allclose(X[ids.index("rv")], [13.0, 14.0])    # mean of the two weak windows, no window labels
    assert "rs" not in ids and "rm" not in ids             # unknown / unlabelled never supervised


def test_segmented_decoding_matches_whole_file(tmp_path):
    """Piecewise decode+resample (memory optimisation) gives the same window inputs as whole-file processing."""
    rng = np.random.default_rng(9)
    f = tmp_path / "long.flac"
    sf.write(str(f), rng.standard_normal((44100 * 30, 2)) * 0.05, 44100)
    rows = [{"window_id": f"L#{i}", "recording_id": "L", "file_path": f.name, "start_s": str(s), "end_s": str(s + 5),
             "duration_s": "5.0", "padded_s": "0.0", "split": "train", "group_id": "g", "source_dataset": "x",
             "labels": "", "label_status": "negative", "original_labels": "", "annotation_confidence": "",
             "max_overlap_s": "0", "event_coverage": "0", "uncertain": "False", "qc_status": "valid",
             "source_sample_rate": "44100", "channel_method": "mean"} for i, s in enumerate(np.arange(0, 25.01, 2.5))]
    outs = {}
    for seg in (6.0, 1000.0):
        d = tmp_path / f"e{seg}"
        extract(rows, tmp_path, d, FakeEmbedder(), get_adapter("perch", BB), {"backbone": "f"}, {}, 4,
                store_dtype="float32", segment_s=seg)
        with EmbeddingStore(d / "train.h5", "r") as st:
            outs[seg] = st.read().embeddings
    assert np.allclose(outs[6.0], outs[1000.0], rtol=1e-3, atol=1e-5)
