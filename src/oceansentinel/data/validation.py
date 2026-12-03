"""Audio quality validation.

Produces a structured report per file. ``error`` issues mean the file must not be used;
``warning`` issues are recorded in the manifest and surfaced in quality analysis.
Signal statistics are computed in streaming blocks, so validation is memory-safe for long files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from oceansentinel.data.audio_io import AudioLoadError, AudioMetadata, iter_blocks, read_metadata

ERROR, WARNING = "error", "warning"


@dataclass(frozen=True)
class Issue:
    code: str
    severity: str
    message: str


@dataclass
class ValidationReport:
    path: str
    issues: list[Issue] = field(default_factory=list)
    metadata: AudioMetadata | None = None
    stats: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(i.severity == ERROR for i in self.issues)

    @property
    def codes(self) -> set[str]:
        return {i.code for i in self.issues}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ok"] = self.ok
        return d


def _dbfs(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def signal_stats(path: str | Path, clipping_threshold: float = 0.999, block_s: float = 60.0) -> dict[str, float]:
    """Streaming RMS/peak/DC/clipping/non-finite statistics over the whole file."""
    n = 0
    sum_sq = 0.0
    total = 0.0
    peak = 0.0
    clipped = 0
    non_finite = 0
    for _, block in iter_blocks(path, block_s=block_s):
        finite = np.isfinite(block)
        non_finite += int(block.size - finite.sum())
        b = np.where(finite, block, 0.0).astype(np.float64)
        n += b.size
        sum_sq += float(np.dot(b, b))
        total += float(b.sum())
        if b.size:
            peak = max(peak, float(np.abs(b).max()))
        clipped += int((np.abs(b) >= clipping_threshold).sum())
    if n == 0:
        return {"samples": 0}
    rms = (sum_sq / n) ** 0.5
    return {
        "samples": float(n),
        "rms": rms,
        "rms_dbfs": _dbfs(rms),
        "peak": peak,
        "peak_dbfs": _dbfs(peak),
        "dc_offset": total / n,
        "clip_fraction": clipped / n,
        "non_finite": float(non_finite),
    }


def validate_audio(
    path: str | Path,
    audio_cfg: Mapping[str, Any],
    expected_sample_rate: int | None = None,
) -> ValidationReport:
    """Validate one file against the ``audio`` section of the config.

    Args:
        path: Audio file.
        audio_cfg: Mapping with min/max duration, silence threshold, clipping and allowed rates.
        expected_sample_rate: If given, a mismatch is reported as a warning (resampling needed).
    """
    path = Path(path)
    report = ValidationReport(path=str(path))
    add = report.issues.append

    if not path.exists():
        add(Issue("MISSING", ERROR, "File does not exist"))
        return report
    try:
        meta = read_metadata(path)
    except AudioLoadError as exc:
        msg = str(exc)
        code = ("UNSUPPORTED_FORMAT" if "Unsupported" in msg else "EMPTY" if "empty" in msg.lower() else "CORRUPT")
        add(Issue(code, ERROR, msg))
        return report
    report.metadata = meta

    if meta.frames == 0:
        add(Issue("EMPTY", ERROR, "File has a valid header but no samples"))
        return report
    if meta.duration_s < float(audio_cfg["min_duration_s"]):
        add(Issue("TOO_SHORT", ERROR, f"Duration {meta.duration_s:.3f}s < min {audio_cfg['min_duration_s']}s"))
    if meta.duration_s > float(audio_cfg["max_duration_s"]):
        add(Issue("TOO_LONG", WARNING,
                  f"Duration {meta.duration_s:.1f}s > {audio_cfg['max_duration_s']}s; process in blocks"))
    allowed = audio_cfg.get("allowed_sample_rates")
    if allowed and meta.sample_rate not in allowed:
        add(Issue("SAMPLE_RATE_UNUSUAL", WARNING, f"Unusual sample rate {meta.sample_rate} Hz"))
    if meta.sample_rate < 8000:
        add(Issue("SAMPLE_RATE_TOO_LOW", ERROR, f"Sample rate {meta.sample_rate} Hz is below 8 kHz"))
    if expected_sample_rate is not None and meta.sample_rate != expected_sample_rate:
        add(Issue("SAMPLE_RATE_MISMATCH", WARNING,
                  f"File is {meta.sample_rate} Hz, expected {expected_sample_rate} Hz; will be resampled"))
        if meta.sample_rate < expected_sample_rate:
            add(Issue("UPSAMPLING_REQUIRED", WARNING,
                      "Upsampling adds no information above the original Nyquist frequency"))

    try:
        stats = signal_stats(path, float(audio_cfg.get("clipping_threshold", 0.999)))
    except AudioLoadError as exc:
        add(Issue("CORRUPT", ERROR, f"Header readable but decoding failed: {exc}"))
        return report
    report.stats = stats
    if stats.get("non_finite", 0) > 0:
        add(Issue("NON_FINITE", ERROR, f"{int(stats['non_finite'])} NaN/Inf samples"))
    if stats.get("rms_dbfs", 0) < float(audio_cfg["silence_rms_dbfs"]):
        add(Issue("SILENCE", WARNING, f"RMS {stats['rms_dbfs']:.1f} dBFS is below silence threshold"))
    if stats.get("clip_fraction", 0) > float(audio_cfg.get("clipping_fraction", 0.001)):
        add(Issue("CLIPPING", WARNING, f"{stats['clip_fraction']:.2%} of samples are clipped"))
    if abs(stats.get("dc_offset", 0)) > 0.05:
        add(Issue("DC_OFFSET", WARNING, f"DC offset {stats['dc_offset']:.3f}"))
    return report
