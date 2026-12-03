"""Centralised YAML configuration loading, merging and validation.

Usage::

    cfg = load_config()                                   # configs/default.yaml
    cfg = load_config(overrides=["configs/backbones/ast.yaml"], sets=["training.epochs=5"])
    cfg.get("audio.target_sample_rate")                   # 32000
    cfg.path("embeddings")                                # absolute Path under project root
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from oceansentinel.utils.paths import find_project_root, resolve_path

DEFAULT_CONFIG = Path("configs") / "default.yaml"

REQUIRED_SECTIONS: tuple[str, ...] = (
    "project", "paths", "storage", "hardware", "data", "audio",
    "embedding", "training", "evaluation", "logging", "tracking",
)


class ConfigError(ValueError):
    """Raised for missing, malformed or semantically invalid configuration."""


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if data is None:
        raise ConfigError(f"Config file is empty: {path}")
    if not isinstance(data, dict):
        raise ConfigError(f"Top level of {path} must be a mapping, got {type(data).__name__}")
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``. Lists are replaced, not merged."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _apply_set(data: dict[str, Any], assignment: str) -> None:
    if "=" not in assignment:
        raise ConfigError(f"Override must look like key.sub=value, got {assignment!r}")
    dotted, raw = assignment.split("=", 1)
    keys = [k for k in dotted.strip().split(".") if k]
    if not keys:
        raise ConfigError(f"Empty key in override {assignment!r}")
    node = data
    for k in keys[:-1]:
        nxt = node.setdefault(k, {})
        if not isinstance(nxt, dict):
            raise ConfigError(f"Cannot set {dotted!r}: {k!r} is not a mapping")
        node = nxt
    value = yaml.safe_load(raw) if raw.strip() else None
    if isinstance(value, str):
        # YAML 1.1 reads "1e-06" (no decimal point) as a string; accept it as a number.
        try:
            value = float(value)
        except ValueError:
            pass
    node[keys[-1]] = value


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def validate_config(data: Mapping[str, Any]) -> None:
    """Check structure and value ranges. Raises :class:`ConfigError` on the first problem."""
    missing = [s for s in REQUIRED_SECTIONS if s not in data]
    _require(not missing, f"Missing config sections: {missing}")
    for s in REQUIRED_SECTIONS:
        _require(isinstance(data[s], Mapping), f"Section {s!r} must be a mapping")

    seed = data["project"].get("seed")
    _require(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0,
             "project.seed must be a non-negative integer")

    for key, value in data["paths"].items():
        _require(isinstance(value, str) and value.strip() != "", f"paths.{key} must be a non-empty string")

    st = data["storage"]
    for k in ("target_gb", "limit_gb", "min_free_disk_gb"):
        _require(isinstance(st.get(k), (int, float)) and st[k] >= 0, f"storage.{k} must be a number >= 0")
    _require(st["target_gb"] <= st["limit_gb"], "storage.target_gb must be <= storage.limit_gb")
    wf = st.get("warn_fraction")
    _require(isinstance(wf, (int, float)) and 0 < wf <= 1, "storage.warn_fraction must be in (0, 1]")
    cats = st.get("categories")
    _require(isinstance(cats, Mapping) and cats, "storage.categories must be a non-empty mapping")
    for name, entries in cats.items():
        _require(isinstance(entries, list), f"storage.categories.{name} must be a list")

    _require(data["hardware"].get("device") in {"auto", "cpu", "cuda"},
             "hardware.device must be one of auto|cpu|cuda")

    au = data["audio"]
    sr = au.get("target_sample_rate")
    _require(isinstance(sr, int) and sr > 0, "audio.target_sample_rate must be a positive integer")
    _require(0 < au.get("min_duration_s", 0) < au.get("max_duration_s", 0),
             "audio requires 0 < min_duration_s < max_duration_s")
    _require(au.get("silence_rms_dbfs", 0) < 0, "audio.silence_rms_dbfs must be negative")

    splits = data["data"].get("splits", {})
    _require(isinstance(splits, Mapping) and set(splits) == {"train", "val", "test"},
             "data.splits must define train, val and test")
    _require(abs(sum(float(v) for v in splits.values()) - 1.0) < 1e-6, "data.splits must sum to 1.0")

    tr = data["training"]
    _require(isinstance(tr.get("batch_size"), int) and tr["batch_size"] > 0, "training.batch_size must be > 0")
    _require(isinstance(tr.get("learning_rate"), (int, float)) and tr["learning_rate"] > 0,
             "training.learning_rate must be > 0")

    _require(str(data["logging"].get("level", "")).upper() in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"},
             "logging.level must be a standard logging level")
    _require(data["tracking"].get("backend") in {"local", "mlflow"}, "tracking.backend must be local|mlflow")

    if "backbone" in data:
        bb = data["backbone"]
        _require(isinstance(bb.get("sample_rate"), int) and bb["sample_rate"] > 0,
                 "backbone.sample_rate must be a positive integer")
        _require(isinstance(bb.get("window_seconds"), (int, float)) and bb["window_seconds"] > 0,
                 "backbone.window_seconds must be > 0")
        _require(bb.get("framework") in {"pytorch", "tensorflow"}, "backbone.framework must be pytorch|tensorflow")


@dataclass(frozen=True)
class Config:
    """Immutable view over a validated configuration dictionary."""

    data: dict[str, Any]
    root: Path
    sources: tuple[Path, ...] = field(default_factory=tuple)

    def get(self, dotted: str, default: Any = ...) -> Any:
        """Return a value by dotted key; raise :class:`ConfigError` if missing and no default."""
        node: Any = self.data
        for k in dotted.split("."):
            if isinstance(node, Mapping) and k in node:
                node = node[k]
            elif default is not ...:
                return default
            else:
                raise ConfigError(f"Config key not found: {dotted}")
        return copy.deepcopy(node)

    def path(self, key: str) -> Path:
        """Resolve ``paths.<key>`` to an absolute path under the project root."""
        return resolve_path(self.get(f"paths.{key}"), self.root)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)


def load_config(
    path: str | Path | None = None,
    overrides: Iterable[str | Path] = (),
    sets: Iterable[str] = (),
    root: Path | None = None,
) -> Config:
    """Load the base config, merge override files and ``key=value`` assignments, then validate."""
    project_root = root or find_project_root()
    base_path = resolve_path(path or DEFAULT_CONFIG, project_root)
    data = _read_yaml(base_path)
    sources = [base_path]
    for ov in overrides:
        ov_path = resolve_path(ov, project_root)
        data = deep_merge(data, _read_yaml(ov_path))
        sources.append(ov_path)
    for assignment in sets:
        _apply_set(data, assignment)
    validate_config(data)
    return Config(data=data, root=project_root, sources=tuple(sources))
