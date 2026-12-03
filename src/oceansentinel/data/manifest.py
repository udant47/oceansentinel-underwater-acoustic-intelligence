"""Recording / annotation records and the CSV manifests built from them.

Three tables, all keyed by ``recording_id``:

* ``recordings.csv``  one row per audio file (metadata, licence, quality, split, group).
* ``annotations.csv`` one row per annotated event or recording-level label (original + mapped label).
* ``manifest.csv``    the flat join requested by the brief (one row per annotation, or one row per
  recording that has none), carrying every manifest column.

Missing values are written as empty cells, never guessed. ``*_source`` fields say whether a value
came from the source (``source``), was measured from the audio (``measured``) or was derived from a
filename/folder convention (``derived``).
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable

MANIFEST_COLUMNS = [
    "recording_id", "clip_id", "file_path", "source_dataset", "original_filename", "label",
    "original_label", "mapped_label", "species", "site_id", "hydrophone_id", "recording_date",
    "recording_start_time", "recording_end_time", "duration_seconds", "sample_rate", "channels",
    "file_format", "annotation_start", "annotation_end", "annotation_confidence", "license",
    "download_status", "quality_status", "exclusion_reason", "split", "group_id",
    "annotation_scope", "source_url", "sha256", "metadata_provenance",
]


@dataclass
class Recording:
    recording_id: str
    file_path: str                      # relative to project root, POSIX
    source_dataset: str
    original_filename: str
    license: str
    source_url: str = ""
    session_id: str = ""                # source-level grouping key (stream / passage / day)
    species: str = ""
    site_id: str = ""
    hydrophone_id: str = ""
    recording_date: str = ""            # YYYY-MM-DD (UTC unless stated by source)
    recording_start_time: str = ""      # ISO-8601 or empty
    recording_end_time: str = ""
    duration_seconds: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    file_format: str = ""
    size_bytes: int | None = None
    sha256: str = ""
    annotation_scope: str = ""          # which label set is exhaustively annotated in this file
    recording_label: str = ""           # recording-level original label, if any
    download_status: str = "downloaded"
    quality_status: str = ""            # ok | warning | error (from integrity audit)
    quality_issues: str = ""
    exclusion_reason: str = ""
    split: str = ""
    group_id: str = ""
    metadata_provenance: str = ""       # e.g. "site=source;date=derived(filename);duration=measured"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Annotation:
    clip_id: str
    recording_id: str
    original_label: str
    mapped_label: str | None
    start_s: float | None               # seconds from file start; None = recording-level label
    end_s: float | None
    confidence: str                     # human_verified | human_uncertain | recording_level_weak | none
    annotator: str = ""
    low_freq_hz: float | None = None
    high_freq_hz: float | None = None
    exclusion_reason: str = ""


def _fmt(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6f}".rstrip("0").rstrip(".") if v == v else ""
    return v


def write_rows(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in columns})
            n += 1
    return n


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


RECORDING_COLUMNS = [f.name for f in fields(Recording) if f.name != "extra"]
ANNOTATION_COLUMNS = [f.name for f in fields(Annotation)]


def write_recordings(path: Path, recs: Iterable[Recording]) -> int:
    return write_rows(path, (asdict(r) for r in recs), RECORDING_COLUMNS)


def write_annotations(path: Path, anns: Iterable[Annotation]) -> int:
    return write_rows(path, (asdict(a) for a in anns), ANNOTATION_COLUMNS)


def flat_manifest_rows(recs: list[Recording], anns: list[Annotation]) -> list[dict[str, Any]]:
    """One row per annotation; recordings without annotations get a single row with empty event fields."""
    by_rec: dict[str, list[Annotation]] = {}
    for a in anns:
        by_rec.setdefault(a.recording_id, []).append(a)
    rows: list[dict[str, Any]] = []
    for r in recs:
        base = asdict(r)
        base.pop("extra")
        items = by_rec.get(r.recording_id) or [None]
        for a in items:
            row = dict(base)
            if a is not None:
                row.update(clip_id=a.clip_id, original_label=a.original_label, mapped_label=a.mapped_label,
                           label=a.mapped_label or "", annotation_start=a.start_s, annotation_end=a.end_s,
                           annotation_confidence=a.confidence,
                           exclusion_reason=a.exclusion_reason or r.exclusion_reason)
            else:
                row.update(clip_id="", original_label=r.recording_label, mapped_label="", label="",
                           annotation_start=None, annotation_end=None, annotation_confidence="none")
            rows.append(row)
    return rows
