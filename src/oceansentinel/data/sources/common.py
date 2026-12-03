"""Helpers shared by source readers."""

from __future__ import annotations

import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from oceansentinel.data.audio_io import AudioLoadError, read_metadata
from oceansentinel.data.download import DownloadError, sha256_file, wav_to_flac
from oceansentinel.data.manifest import Recording
from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)

# Orcasound stream file names: OS_<M>_<D>_<YYYY>_<HH>_<MM>_<SS>_ (local time, timezone not stated)
_OS_NAME = re.compile(r"OS_(\d{1,2})_(\d{1,2})_(\d{4})_(\d{2})_?(\d{2})(?:_(\d{2}))?")


def parse_orcasound_name(name: str) -> datetime | None:
    m = _OS_NAME.search(name)
    if not m:
        return None
    mo, d, y, hh, mm, ss = m.groups()
    try:
        return datetime(int(y), int(mo), int(d), int(hh), int(mm), int(ss or 0))
    except ValueError:
        return None


def fill_audio_fields(rec: Recording, path: Path, with_hash: bool = True) -> Recording:
    """Measured fields from the file header (no decoding) plus SHA-256. Marks unreadable files."""
    try:
        m = read_metadata(path)
        rec.duration_seconds = round(m.duration_s, 6)
        rec.sample_rate = m.sample_rate
        rec.channels = m.channels
        rec.file_format = f"{m.format}/{m.subtype}"
        rec.size_bytes = m.size_bytes
    except AudioLoadError as exc:
        rec.quality_status = "error"
        rec.quality_issues = f"UNREADABLE: {exc}"
        rec.size_bytes = path.stat().st_size if path.exists() else None
    if with_hash and path.exists():
        rec.sha256 = sha256_file(path)
    return rec


def convert_to_flac(wav: Path, flac: Path) -> dict[str, Any]:
    """Convert a downloaded WAV to FLAC next to the raw store, removing the temporary WAV only after
    verification succeeded. Returns the conversion record (lossless or measured quantisation error)."""
    if flac.exists():
        return {"conversion": "already_present"}
    try:
        info = wav_to_flac(wav, flac)
    except DownloadError:
        # keep the original WAV instead of losing data
        target = flac.with_suffix(".wav")
        shutil.move(str(wav), target)
        log.warning("Kept original WAV (FLAC conversion not possible)", extra={"path": str(target)})
        return {"conversion": "kept_wav"}
    wav.unlink()
    return info
