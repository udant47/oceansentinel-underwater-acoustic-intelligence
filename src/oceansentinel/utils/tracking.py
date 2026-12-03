"""Lightweight experiment tracking.

The local tracker is the source of truth and needs no service or account: each run is a folder
under ``paths.experiments`` with ``run.json`` (params, metadata, final metrics) and
``metrics.jsonl`` (step-wise metrics). If ``tracking.backend == "mlflow"`` and MLflow is
installed, calls are mirrored to MLflow; any MLflow failure is logged and the local log continues.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oceansentinel.utils.config import Config
from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)


def git_commit(root: Path) -> str | None:
    """Return the current commit hash (with ``-dirty`` suffix if modified), or None."""
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10)
        if commit.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10)
        return commit.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.TimeoutExpired):
        return None


class ExperimentRun:
    """A single tracked run. Use as a context manager so status and duration are always recorded."""

    def __init__(self, cfg: Config, name: str, tags: dict[str, str] | None = None) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}_{name}_{uuid.uuid4().hex[:6]}"
        self.dir = cfg.path("experiments") / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self._metrics_path = self.dir / "metrics.jsonl"
        self._t0 = time.perf_counter()
        self.record: dict[str, Any] = {
            "run_id": self.run_id,
            "name": name,
            "experiment": cfg.get("tracking.experiment_name"),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "seed": cfg.get("project.seed"),
            "git_commit": git_commit(cfg.root),
            "config_sources": [str(s) for s in cfg.sources],
            "config": cfg.to_dict(),
            "params": {},
            "tags": dict(tags or {}),
            "final_metrics": {},
            "artifacts": [],
        }
        self._mlflow = self._start_mlflow(cfg, name)
        self._flush()

    def _start_mlflow(self, cfg: Config, name: str) -> Any:
        if cfg.get("tracking.backend") != "mlflow":
            return None
        if importlib.util.find_spec("mlflow") is None:
            log.warning("tracking.backend=mlflow but mlflow is not installed; using local tracking only")
            return None
        try:
            import mlflow

            mlflow.set_experiment(cfg.get("tracking.experiment_name"))
            mlflow.start_run(run_name=self.run_id)
            return mlflow
        except Exception as exc:
            log.warning("MLflow unavailable, continuing locally", extra={"error": repr(exc)})
            return None

    def _mirror(self, fn: str, *args: Any, **kwargs: Any) -> None:
        if self._mlflow is None:
            return
        try:
            getattr(self._mlflow, fn)(*args, **kwargs)
        except Exception as exc:
            log.warning("MLflow call failed; local log unaffected", extra={"fn": fn, "error": repr(exc)})
            self._mlflow = None

    def _flush(self) -> None:
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(self.record, indent=2, default=str), encoding="utf-8")
        tmp.replace(self.dir / "run.json")  # atomic on the same filesystem

    def log_params(self, params: dict[str, Any]) -> None:
        self.record["params"].update(params)
        self._mirror("log_params", {k: str(v) for k, v in params.items()})
        self._flush()

    def log_metrics(self, metrics: dict[str, float], step: int | None = None, split: str = "val") -> None:
        row = {"ts": time.time(), "step": step, "split": split, **{k: float(v) for k, v in metrics.items()}}
        with self._metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        self.record["final_metrics"].update({f"{split}/{k}": float(v) for k, v in metrics.items()})
        self._mirror("log_metrics", {f"{split}_{k}": float(v) for k, v in metrics.items()}, step=step)
        self._flush()

    def log_artifact(self, path: Path, kind: str = "file") -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Artifact does not exist: {path}")
        self.record["artifacts"].append({"path": str(path), "kind": kind, "bytes": path.stat().st_size})
        self._flush()

    def finish(self, status: str = "completed") -> None:
        self.record["status"] = status
        self.record["duration_s"] = round(time.perf_counter() - self._t0, 3)
        self.record["finished_at"] = datetime.now(timezone.utc).isoformat()
        self._mirror("end_run", status="FINISHED" if status == "completed" else "FAILED")
        self._flush()

    def __enter__(self) -> "ExperimentRun":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc is not None:
            self.record["error"] = repr(exc)
        self.finish("failed" if exc_type else "completed")


def list_runs(cfg: Config) -> list[dict[str, Any]]:
    """Return all local run records, oldest first, for model comparison tables."""
    root = cfg.path("experiments")
    if not root.exists():
        return []
    runs = []
    for p in sorted(root.glob("*/run.json")):
        try:
            runs.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Unreadable run record", extra={"path": str(p), "error": repr(exc)})
    return runs
