"""Dataset-level integrity audit built on the Phase 0 per-file validator.

Per file: existence, decodability, header metadata, signal statistics (streamed), silence,
clipping, abnormal amplitude. Across files: duplicate filenames, identical channels in multichannel
files, and invalid metadata. Results are written back onto the records (quality_status/issues);
nothing is deleted.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import soundfile as sf

from oceansentinel.data.manifest import Recording
from oceansentinel.data.validation import ValidationReport, validate_audio
from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)


def channels_identical(path: Path, probe_s: float = 30.0) -> bool | None:
    """True if all channels are sample-identical over the first ``probe_s`` seconds (None if mono)."""
    info = sf.info(str(path))
    if info.channels < 2:
        return None
    data, _ = sf.read(str(path), frames=int(probe_s * info.samplerate), dtype="int32", always_2d=True)
    return bool(np.all(data == data[:, :1]))


def audit_recording(rec: Recording, root: Path, audio_cfg: Mapping[str, Any]) -> ValidationReport:
    path = root / rec.file_path
    report = validate_audio(path, audio_cfg)
    issues = [f"{i.code}({i.severity})" for i in report.issues]
    if report.ok and rec.channels and rec.channels > 1:
        same = channels_identical(path)
        rec.extra["channels_identical"] = same
        if same:
            issues.append("DUPLICATE_CHANNELS(info)")
    if report.stats:
        rec.extra["rms_dbfs"] = round(report.stats.get("rms_dbfs", float("nan")), 2)
        rec.extra["peak_dbfs"] = round(report.stats.get("peak_dbfs", float("nan")), 2)
        rec.extra["clip_fraction"] = report.stats.get("clip_fraction")
        if report.stats.get("peak_dbfs", -999) < -60:
            issues.append("LOW_AMPLITUDE(warning)")
    if rec.duration_seconds is not None and report.metadata is not None:
        if abs(report.metadata.duration_s - rec.duration_seconds) > 1e-3:
            issues.append("METADATA_MISMATCH(error)")
    sev = "error" if not report.ok or any("(error)" in i for i in issues) else (
        "warning" if any("(warning)" in i for i in issues) else "ok")
    # A previous reader error (unreadable header) stays an error.
    rec.quality_status = "error" if rec.quality_status == "error" else sev
    rec.quality_issues = ";".join(dict.fromkeys(filter(None, [rec.quality_issues, *issues])))
    return report


def audit_all(recs: list[Recording], root: Path, audio_cfg: Mapping[str, Any], workers: int = 4) -> dict[str, Any]:
    """Audit every recording (I/O bound: threads give a measurable speed-up on many files)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda r: audit_recording(r, root, audio_cfg), recs))
    names = Counter(Path(r.original_filename).name for r in recs)
    dup_names = {n: c for n, c in names.items() if c > 1}
    for r in recs:
        if dup_names.get(Path(r.original_filename).name):
            r.quality_issues = ";".join(filter(None, [r.quality_issues, "DUPLICATE_FILENAME(info)"]))
    invalid_meta = [r.recording_id for r in recs
                    if not r.sample_rate or not r.duration_seconds or r.duration_seconds <= 0]
    return {
        "files": len(recs),
        "status_counts": dict(Counter(r.quality_status for r in recs)),
        "issue_counts": dict(Counter(i.split("(")[0] for r in recs for i in r.quality_issues.split(";") if i)),
        "duplicate_filenames": dup_names,
        "invalid_metadata": invalid_meta,
    }
