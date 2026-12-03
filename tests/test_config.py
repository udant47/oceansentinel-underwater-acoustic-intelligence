from pathlib import Path

import pytest
import yaml

from oceansentinel.utils.config import ConfigError, deep_merge, load_config, validate_config
from oceansentinel.utils.paths import ProjectRootNotFoundError, find_project_root, resolve_path


def test_default_config_loads(cfg):
    assert cfg.get("project.name") == "OceanSentinel"
    assert cfg.get("audio.target_sample_rate") == 32000
    assert cfg.get("missing.key", default=None) is None


def test_missing_key_raises(cfg):
    with pytest.raises(ConfigError):
        cfg.get("does.not.exist")


def test_paths_resolve_under_root(cfg, project):
    p = cfg.path("embeddings")
    assert p.is_absolute() and p == (project / "data" / "embeddings").resolve()


@pytest.mark.parametrize("name,sr,window", [("perch", 32000, 5.0), ("panns_cnn14", 32000, 5.0), ("ast", 16000, 10.24)])
def test_backbone_overrides(project, name, sr, window):
    cfg = load_config(overrides=[f"configs/backbones/{name}.yaml"])
    assert cfg.get("backbone.sample_rate") == sr
    assert cfg.get("backbone.window_seconds") == window
    assert cfg.get("audio.target_sample_rate") == 32000  # base untouched


def test_dotted_sets_are_typed(project):
    cfg = load_config(sets=["training.epochs=3", "hardware.device=cpu", "storage.limit_gb=9.5"])
    assert cfg.get("training.epochs") == 3
    assert cfg.get("hardware.device") == "cpu"
    assert cfg.get("storage.limit_gb") == 9.5


def test_config_is_isolated_copy(cfg):
    d = cfg.get("audio")
    d["target_sample_rate"] = 1
    assert cfg.get("audio.target_sample_rate") == 32000


def test_deep_merge_replaces_lists_and_merges_dicts():
    merged = deep_merge({"a": {"x": 1, "y": [1, 2]}, "b": 1}, {"a": {"y": [3]}, "c": 2})
    assert merged == {"a": {"x": 1, "y": [3]}, "b": 1, "c": 2}


def test_missing_config_file(project):
    with pytest.raises(ConfigError, match="not found"):
        load_config("configs/nope.yaml")


def test_empty_config_file(project):
    (project / "configs" / "empty.yaml").write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        load_config("configs/empty.yaml")


def test_malformed_yaml(project):
    (project / "configs" / "bad.yaml").write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config("configs/bad.yaml")


def test_non_mapping_yaml(project):
    (project / "configs" / "list.yaml").write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config("configs/list.yaml")


@pytest.mark.parametrize("assignment,match", [
    ("project.seed=-1", "seed"),
    ("storage.target_gb=20", "target_gb"),
    ("storage.warn_fraction=1.5", "warn_fraction"),
    ("hardware.device=tpu", "device"),
    ("audio.target_sample_rate=0", "target_sample_rate"),
    ("audio.min_duration_s=10000", "min_duration_s"),
    ("data.splits={train: 0.5, val: 0.1, test: 0.1}", "sum to 1.0"),
    ("training.batch_size=0", "batch_size"),
    ("logging.level=LOUD", "logging.level"),
    ("tracking.backend=wandb", "tracking.backend"),
    ("paths.outputs=''", "paths.outputs"),
])
def test_invalid_values_rejected(project, assignment, match):
    with pytest.raises(ConfigError, match=match):
        load_config(sets=[assignment])


def test_missing_section_rejected(project):
    data = yaml.safe_load((project / "configs" / "default.yaml").read_text(encoding="utf-8"))
    del data["storage"]
    with pytest.raises(ConfigError, match="Missing config sections"):
        validate_config(data)


def test_bad_set_syntax(project):
    with pytest.raises(ConfigError):
        load_config(sets=["no_equals_sign"])


def test_invalid_backbone_framework(project):
    with pytest.raises(ConfigError, match="framework"):
        load_config(overrides=["configs/backbones/ast.yaml"], sets=["backbone.framework=jax"])


def test_find_root_by_marker(tmp_path, monkeypatch):
    monkeypatch.delenv("OCEANSENTINEL_ROOT", raising=False)
    (tmp_path / "pyproject.toml").write_text('name = "oceansentinel"', encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert find_project_root(nested) == tmp_path.resolve()


def test_find_root_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.delenv("OCEANSENTINEL_ROOT", raising=False)
    with pytest.raises(ProjectRootNotFoundError):
        find_project_root(tmp_path)


def test_env_root_must_exist(tmp_path, monkeypatch):
    monkeypatch.setenv("OCEANSENTINEL_ROOT", str(tmp_path / "missing"))
    with pytest.raises(ProjectRootNotFoundError):
        find_project_root()


def test_resolve_path_keeps_absolute(tmp_path):
    assert resolve_path(tmp_path, Path("/elsewhere")) == tmp_path
    assert resolve_path("x/y", tmp_path) == (tmp_path / "x" / "y").resolve()
