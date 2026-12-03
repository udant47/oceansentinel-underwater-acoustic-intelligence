"""MBARI Pacific Sound (s3://pacific-sound-16khz, CC BY 4.0): byte-range excerpts of day-long files.

Day files are ``YYYY/MM/MARS-YYYYMMDDT000000Z-16kHz.wav`` (16 kHz, 24-bit mono, ~4.1 GB). Only the
configured excerpts are fetched. Data are unlabelled: used for anomaly detection, long timelines
and domain-shift checks, never as supervised examples or as "ambient" ground truth.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from oceansentinel.data.download import DownloadError
from oceansentinel.data.manifest import Annotation, Recording
from oceansentinel.data.sources import SourceContext
from oceansentinel.data.sources.common import fill_audio_fields
from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)


def _key(day: str) -> str:
    y, m, d = day.split("-")
    return f"{y}/{m}/MARS-{y}{m}{d}T000000Z-16kHz.wav"


def _start(item: dict) -> datetime:
    return datetime.fromisoformat(f"{item['day']}T{item['start']}:00").replace(tzinfo=timezone.utc)


def _name(item: dict, minutes: int) -> str:
    return f"MARS_{_start(item):%Y%m%dT%H%M%SZ}_{minutes}min.flac"


def acquire(cfg: dict, ctx: SourceContext) -> None:
    assert ctx.downloader is not None
    minutes = int(cfg["excerpt_minutes"])
    for item in cfg["excerpts"]:
        dest = ctx.raw_dir / _name(item, minutes)
        start = _start(item)
        offset = (start - start.replace(hour=0, minute=0)).total_seconds()
        try:
            ctx.downloader.wav_excerpt(f"{cfg['base_url']}/{_key(item['day'])}", dest, "mbari_pacific_sound",
                                       offset, minutes * 60)
        except DownloadError as exc:   # a missing day is recorded, not fatal
            log.warning("MBARI excerpt unavailable", extra={"day": item["day"], "error": str(exc)})


def read(cfg: dict, ctx: SourceContext) -> tuple[list[Recording], list[Annotation]]:
    recs, anns = [], []
    minutes = int(cfg["excerpt_minutes"])
    for item in cfg["excerpts"]:
        audio = ctx.raw_dir / _name(item, minutes)
        if not audio.exists():
            continue
        start = _start(item)
        rid = f"mbari_pacific_sound:{audio.stem}"
        rec = Recording(
            recording_id=rid, file_path=ctx.rel(audio), source_dataset="mbari_pacific_sound",
            original_filename=Path(_key(item["day"])).name, license=cfg["license"],
            source_url=f"{cfg['base_url']}/{_key(item['day'])}", session_id=f"mars:{item['day']}",
            site_id=cfg["site_id"], hydrophone_id=cfg["hydrophone_id"], recording_date=item["day"],
            recording_start_time=start.isoformat(),
            recording_end_time=(start + timedelta(minutes=minutes)).isoformat(),
            annotation_scope="none", recording_label="unlabeled",
            metadata_provenance="site,hydrophone=source(registry);start_time=derived(UTC day filename + byte offset);"
                                "audio=measured",
            extra={"excerpt_of": _key(item["day"])},
        )
        recs.append(fill_audio_fields(rec, audio))
        anns.append(Annotation(f"{rid}#rec", rid, "unlabeled", "unlabeled", None, None, "none"))
    return recs, anns
