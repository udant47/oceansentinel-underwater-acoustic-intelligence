"""Shared fixtures. Every test runs against a throwaway project root in tmp_path, so tests never
write into the real data/, outputs/ or cache/ folders and never touch the network."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from oceansentinel.data.audio_io import save_audio
from oceansentinel.utils.config import Config, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
SR = 16000


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated project root with the real configs copied in."""
    root = tmp_path / "proj"
    shutil.copytree(REPO_ROOT / "configs", root / "configs")
    (root / "pyproject.toml").write_text('[project]\nname = "oceansentinel"\n', encoding="utf-8")
    monkeypatch.setenv("OCEANSENTINEL_ROOT", str(root))
    return root


@pytest.fixture
def cfg(project: Path) -> Config:
    return load_config()


@pytest.fixture
def audio_cfg(cfg: Config) -> dict:
    return cfg.get("audio")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def wav_factory(tmp_path: Path, rng: np.random.Generator):
    """Write a WAV with given duration/sample rate/content; returns its path."""

    def make(name: str = "x.wav", duration_s: float = 2.0, sr: int = SR, kind: str = "noise",
             channels: int = 1, subtype: str = "PCM_16") -> Path:
        n = int(duration_s * sr)
        if kind == "noise":
            x = 0.1 * rng.standard_normal((channels, n))
        elif kind == "silence":
            x = np.zeros((channels, n))
        elif kind == "clipped":
            x = np.clip(2.0 * rng.standard_normal((channels, n)), -1, 1)
        elif kind == "tone":
            t = np.arange(n) / sr
            x = np.tile(0.5 * np.sin(2 * np.pi * 440 * t), (channels, 1))
        else:
            raise ValueError(kind)
        x = x.astype(np.float32)
        return save_audio(tmp_path / name, x[0] if channels == 1 else x, sr, subtype=subtype)

    return make
