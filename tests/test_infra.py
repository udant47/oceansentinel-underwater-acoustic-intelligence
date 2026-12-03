"""Storage monitoring, logging, seeding, tracking, embedding store and hardware audit."""

import json
import logging
import random

import numpy as np
import pytest

from oceansentinel.embed.store import EmbeddingStore
from oceansentinel.utils.config import load_config
from oceansentinel.utils.hardware import format_audit, run_audit
from oceansentinel.utils.logging import get_logger, setup_logging
from oceansentinel.utils.seed import numpy_rng, set_seed
from oceansentinel.utils.storage import GB, StorageBudgetError, StorageMonitor, dir_size_bytes
from oceansentinel.utils.tracking import ExperimentRun, list_runs

# ---------- storage ----------


def _write(path, n):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * n)


def test_dir_size_missing_and_file(tmp_path):
    assert dir_size_bytes(tmp_path / "nope") == (0, 0)
    _write(tmp_path / "f.bin", 10)
    assert dir_size_bytes(tmp_path / "f.bin") == (10, 1)


def test_storage_categories_exact(cfg, project):
    _write(project / "data/raw/a.wav", 1000)
    _write(project / "data/synthetic/x/b.wav", 500)
    _write(project / "data/embeddings/e.h5", 2000)
    _write(project / "checkpoints/m.pt", 3000)
    _write(project / "cache/c.tmp", 400)
    _write(project / "outputs/r.json", 100)
    _write(project / ".venv/lib/big.dll", 50_000)
    rep = StorageMonitor(cfg).report()
    by = {c.name: c.bytes for c in rep.categories}
    assert by == {"datasets": 1500, "metadata": 0, "embeddings": 2000, "checkpoints": 3000, "cache": 400,
                  "outputs": 100, "environments": 50_000}
    other = rep.other_bytes  # configs + pyproject in the temp project
    assert rep.budgeted_bytes == 1500 + 2000 + 3000 + 400 + 100 + other  # environments excluded
    assert rep.total_bytes == rep.budgeted_bytes + 50_000
    assert rep.remaining_bytes == rep.budget_bytes - rep.budgeted_bytes
    assert rep.status == "OK"
    text = rep.format_table()
    for word in ("datasets", "embeddings", "checkpoints", "cache", "outputs", "Project total", "Remaining"):
        assert word in text
    json.dumps(rep.to_dict())


def test_environments_counted_when_configured(project):
    cfg = load_config(sets=["storage.count_environments=true"])
    _write(project / ".venv/x", 1234)
    rep = StorageMonitor(cfg).report()
    assert next(c for c in rep.categories if c.name == "environments").counted_in_budget


def test_overlapping_paths_not_double_counted(project):
    cfg = load_config(sets=["storage.categories={datasets: [data_raw], cache: [data_raw]}"])
    _write(project / "data/raw/a", 100)
    rep = StorageMonitor(cfg).report()
    assert sum(c.bytes for c in rep.categories) == 100 and rep.notes


@pytest.mark.parametrize("limit_gb,target_gb,status", [(1e-6, 1e-6, "OVER_LIMIT"), (1.0, 1e-6, "OVER_TARGET")])
def test_storage_status_levels(project, limit_gb, target_gb, status):
    _write(project / "data/raw/a", 10_000)
    cfg = load_config(sets=[f"storage.limit_gb={limit_gb}", f"storage.target_gb={target_gb}"])
    assert StorageMonitor(cfg).report().status == status


def test_check_can_write_budget(project, cfg):
    used = StorageMonitor(cfg).report().budgeted_bytes            # configs etc. in the temp project
    limit_gb = (used + 5_000) / GB                                  # 5 KB headroom
    cfg = load_config(sets=[f"storage.limit_gb={limit_gb!r}", f"storage.target_gb={limit_gb!r}"])
    mon = StorageMonitor(cfg)
    mon.check_can_write(10)
    with pytest.raises(StorageBudgetError, match="limit"):
        mon.check_can_write(50_000)
    with pytest.raises(ValueError):
        mon.check_can_write(-1)


def test_check_can_write_disk_floor(project):
    cfg = load_config(sets=["storage.min_free_disk_gb=100000"])  # more than any real disk
    with pytest.raises(StorageBudgetError, match="floor"):
        StorageMonitor(cfg).check_can_write(1)


def test_symlinks_skipped(tmp_path):
    _write(tmp_path / "real/big", 5000)
    (tmp_path / "scan").mkdir()
    try:
        (tmp_path / "scan" / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not permitted on this system")
    assert dir_size_bytes(tmp_path / "scan") == (0, 0)


# ---------- logging ----------


def test_json_logging(tmp_path):
    path = setup_logging("DEBUG", tmp_path, console=False, run_name="t")
    get_logger("test").info("hello", extra={"file_id": 7})
    for h in logging.getLogger("oceansentinel").handlers:
        h.flush()
    rec = json.loads(path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert rec["msg"] == "hello" and rec["file_id"] == 7 and rec["level"] == "INFO"
    assert rec["logger"] == "oceansentinel.test"


def test_logging_idempotent(tmp_path):
    setup_logging("INFO", tmp_path, console=True, run_name="a")
    setup_logging("INFO", tmp_path, console=True, run_name="a")
    ours = [h for h in logging.getLogger("oceansentinel").handlers if getattr(h, "_oceansentinel_handler", False)]
    assert len(ours) == 2  # one console + one file, not duplicated (pytest adds its own capture handlers)


def test_logging_exception_captured(tmp_path):
    path = setup_logging("INFO", tmp_path, console=False, run_name="exc")
    try:
        raise ValueError("boom")
    except ValueError:
        get_logger("t").exception("failed")
    for h in logging.getLogger("oceansentinel").handlers:
        h.flush()
    assert "boom" in json.loads(path.read_text(encoding="utf-8").splitlines()[-1])["exc"]


# ---------- seeding ----------


def test_set_seed_reproducible():
    set_seed(123)
    a = (random.random(), np.random.rand())
    set_seed(123)
    assert a == (random.random(), np.random.rand())
    assert numpy_rng(5).random() == numpy_rng(5).random()
    with pytest.raises(ValueError):
        set_seed(-1)


# ---------- tracking ----------


def test_experiment_run_records(cfg):
    with ExperimentRun(cfg, "unit", tags={"k": "v"}) as run:
        run.log_params({"lr": 0.1})
        run.log_metrics({"macro_f1": 0.5}, step=1)
        art = run.dir / "a.txt"
        art.write_text("x")
        run.log_artifact(art)
        with pytest.raises(FileNotFoundError):
            run.log_artifact(run.dir / "missing")
    rec = json.loads((run.dir / "run.json").read_text(encoding="utf-8"))
    assert rec["status"] == "completed" and rec["params"]["lr"] == 0.1
    assert rec["final_metrics"]["val/macro_f1"] == 0.5 and rec["seed"] == 42
    assert rec["duration_s"] >= 0 and rec["artifacts"][0]["bytes"] == 1
    assert len((run.dir / "metrics.jsonl").read_text().splitlines()) == 1
    assert list_runs(cfg)[0]["run_id"] == run.run_id


def test_experiment_run_failure_recorded(cfg):
    with pytest.raises(RuntimeError):
        with ExperimentRun(cfg, "fail") as run:
            raise RuntimeError("x")
    rec = json.loads((run.dir / "run.json").read_text(encoding="utf-8"))
    assert rec["status"] == "failed" and "RuntimeError" in rec["error"]


def test_mlflow_backend_falls_back_when_missing(project):
    cfg = load_config(sets=["tracking.backend=mlflow"])
    with ExperimentRun(cfg, "fallback") as run:
        run.log_metrics({"a": 1.0})
    assert (run.dir / "run.json").exists()


# ---------- embedding store ----------


def test_embedding_store_roundtrip(tmp_path):
    p = tmp_path / "e.h5"
    emb = np.random.default_rng(0).standard_normal((5, 16)).astype(np.float32)
    with EmbeddingStore(p, "w", attrs={"backbone": "perch", "embedding_dim": 16}, chunk_rows=4) as st:
        st.append(emb[:3], "rec1", np.arange(3.0), np.arange(3.0) + 5)
    with EmbeddingStore(p, "a") as st:
        st.append(emb[3:], ["rec2", "rec2"], [0.0, 1.0], [5.0, 6.0])
        assert len(st) == 5
    with EmbeddingStore(p, "r") as st:
        b = st.read()
    assert b.embeddings.dtype == np.float16 and b.embeddings.shape == (5, 16)
    assert np.allclose(b.embeddings, emb, atol=1e-2)
    assert list(b.recording_id) == ["rec1"] * 3 + ["rec2"] * 2
    assert b.attrs["backbone"] == "perch" and b.attrs["schema_version"] == 2


@pytest.mark.parametrize("bad", ["shape", "nan", "lengths"])
def test_embedding_store_rejects_bad_input(tmp_path, bad):
    with EmbeddingStore(tmp_path / "e.h5", "w", attrs={"backbone": "x", "embedding_dim": 4}) as st:
        emb = np.zeros((2, 4), np.float32)
        with pytest.raises(ValueError):
            if bad == "shape":
                st.append(np.zeros((2, 3)), "r", [0, 1], [1, 2])
            elif bad == "nan":
                emb[0, 0] = np.nan
                st.append(emb, "r", [0, 1], [1, 2])
            else:
                st.append(emb, "r", [0], [1, 2])


def test_embedding_store_requires_attrs_and_existing_file(tmp_path):
    with pytest.raises(ValueError):
        EmbeddingStore(tmp_path / "e.h5", "w", attrs={"backbone": "x"})
    with pytest.raises(FileNotFoundError):
        EmbeddingStore(tmp_path / "missing.h5", "r")


# ---------- hardware audit ----------


def test_hardware_audit_runs(project):
    a = run_audit(project)
    for key in ("os", "python", "cpu", "memory", "disk", "gpu", "torch", "tensorflow", "packages", "git"):
        assert key in a
    assert a["memory"]["total_gb"] > 0 and a["cpu"]["logical_cores"] >= 1
    assert "numpy" in a["packages"] and a["packages"]["numpy"]
    json.dumps(a, default=str)
    md = format_audit(a)
    assert "# OceanSentinel hardware" in md and "RAM" in md


def test_gb_constant():
    assert GB == 1024**3
