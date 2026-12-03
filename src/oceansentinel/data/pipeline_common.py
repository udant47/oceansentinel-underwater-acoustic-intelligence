"""Shared setup for dataset scripts: merged config, source contexts and the downloader."""

from __future__ import annotations

from pathlib import Path

from oceansentinel.data.download import Downloader
from oceansentinel.data.sources import SourceContext
from oceansentinel.utils.config import Config
from oceansentinel.utils.storage import StorageMonitor

DATASETS_CONFIG = "configs/datasets.yaml"


def contexts(cfg: Config, with_downloader: bool) -> dict[str, tuple[dict, SourceContext]]:
    ds = cfg.get("datasets")
    root = cfg.root
    dl = None
    if with_downloader:
        dl = Downloader(StorageMonitor(cfg), (root / ds["download_ledger"]).resolve())
    out = {}
    for name, src in ds["sources"].items():
        if not src.get("enabled", True):
            continue
        out[name] = (src, SourceContext(root=root, raw_dir=(root / ds["raw_root"] / name).resolve(),
                                        tmp_dir=(root / ds["download_tmp"] / name).resolve(), downloader=dl))
    return out


def dataset_paths(cfg: Config) -> dict[str, Path]:
    ds = cfg.get("datasets")
    return {k: (cfg.root / ds[k]).resolve() for k in ("raw_root", "manifest_dir", "reports_dir", "download_tmp")}
