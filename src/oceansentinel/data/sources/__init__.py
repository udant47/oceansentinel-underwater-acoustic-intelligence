"""Per-source acquisition (``acquire``) and metadata readers (``read``).

Each source module exposes:

* ``acquire(src_cfg, ctx) -> None``  downloads the selected objects into ``data/raw/<source>/``.
* ``read(src_cfg, ctx) -> (list[Recording], list[Annotation])``  parses local files + source
  annotations into manifest records. Readers never download and never alter original annotations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from oceansentinel.data.download import Downloader
from oceansentinel.data.manifest import Annotation, Recording


@dataclass
class SourceContext:
    root: Path                  # project root
    raw_dir: Path               # data/raw/<source>
    tmp_dir: Path               # cache/downloads/<source>
    downloader: Downloader | None = None

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root.resolve()).as_posix()


Reader = Callable[[dict, SourceContext], tuple[list[Recording], list[Annotation]]]


def registry() -> dict[str, tuple[Callable[[dict, SourceContext], None], Reader]]:
    from oceansentinel.data.sources import mbari, orcasound

    return {
        "orcasound_podcast": (orcasound.acquire_podcast, orcasound.read_podcast),
        "orcasound_humpback": (orcasound.acquire_humpback, orcasound.read_humpback),
        "orcasound_vessels": (orcasound.acquire_vessels, orcasound.read_vessels),
        "orcasound_sperm_whale": (orcasound.acquire_sperm, orcasound.read_sperm),
        "mbari_pacific_sound": (mbari.acquire, mbari.read),
    }
