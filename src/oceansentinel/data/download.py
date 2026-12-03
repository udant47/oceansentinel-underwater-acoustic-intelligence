"""Storage-aware, resumable HTTP downloads with byte-range excerpts and a download ledger.

* Every download is checked against the project storage budget *before* any bytes are written
  (``StorageMonitor.check_can_write``).
* Interrupted downloads resume from the ``.part`` file using HTTP ``Range`` requests.
* ``download_wav_excerpt`` reads only the requested time span of a remote PCM WAV (MBARI day-long
  files are ~4 GB each; a 10-minute excerpt is ~29 MB) and writes it as FLAC, losslessly.
* Every completed transfer is appended to a JSONL ledger with URL, bytes and SHA-256, so the size of
  each downloaded component is recorded and traceable.
"""

from __future__ import annotations

import hashlib
import json
import struct
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from oceansentinel.utils.logging import get_logger
from oceansentinel.utils.storage import StorageMonitor

log = get_logger(__name__)
USER_AGENT = "OceanSentinel-research/0.1 (dataset preparation)"
CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """Raised when a remote resource cannot be fetched or fails verification."""


@dataclass
class LedgerEntry:
    url: str
    path: str
    bytes: int
    sha256: str
    kind: str                 # file | excerpt | extracted
    source: str
    started_at: str
    seconds: float
    extra: dict[str, Any]


def sha256_file(path: Path, chunk: int = CHUNK) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _request(url: str, byte_range: tuple[int, int] | None = None, timeout: float = 60.0):
    headers = {"User-Agent": USER_AGENT}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    try:
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise DownloadError(f"HTTP {exc.code} for {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DownloadError(f"Network error for {url}: {exc}") from exc


def remote_size(url: str) -> int:
    """Size in bytes via a 1-byte range request (works on S3 without HEAD permissions)."""
    with _request(url, (0, 0)) as r:
        cr = r.headers.get("Content-Range")
        if cr and "/" in cr:
            return int(cr.rsplit("/", 1)[1])
        cl = r.headers.get("Content-Length")
        if cl is None:
            raise DownloadError(f"Server did not report a size for {url}")
        return int(cl)


class Downloader:
    """Budget-checked downloads into the project, recorded in a ledger."""

    def __init__(self, monitor: StorageMonitor, ledger_path: Path, retries: int = 4) -> None:
        self.monitor = monitor
        self.ledger_path = ledger_path
        self.retries = retries

    def _record(self, entry: LedgerEntry) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(entry)) + "\n")

    def ledger(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        return [json.loads(line) for line in self.ledger_path.read_text(encoding="utf-8").splitlines() if line]

    def fetch(self, url: str, dest: Path, source: str, expected_size: int | None = None) -> Path:
        """Download ``url`` to ``dest`` (resumable). Skips if ``dest`` already has the right size."""
        size = expected_size if expected_size is not None else remote_size(url)
        if dest.exists() and dest.stat().st_size == size:
            log.info("Already downloaded", extra={"path": str(dest)})
            return dest
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        self.monitor.check_can_write(size - have)
        dest.parent.mkdir(parents=True, exist_ok=True)
        t0, started = time.perf_counter(), datetime.now(timezone.utc).isoformat()
        for attempt in range(self.retries + 1):
            try:
                have = part.stat().st_size if part.exists() else 0
                if have < size:
                    with _request(url, (have, size - 1)) as r, part.open("ab") as fh:
                        if have and r.status != 206:
                            raise DownloadError("Server ignored Range header; cannot resume safely")
                        while block := r.read(CHUNK):
                            fh.write(block)
                break
            except DownloadError as exc:
                if attempt == self.retries:
                    raise
                wait = 2 ** attempt
                log.warning("Download failed, retrying", extra={"url": url, "error": str(exc), "wait_s": wait})
                time.sleep(wait)
        if part.stat().st_size != size:
            raise DownloadError(f"Size mismatch for {url}: got {part.stat().st_size}, expected {size}")
        part.replace(dest)
        self._record(LedgerEntry(url, str(dest), size, sha256_file(dest), "file", source, started,
                                 round(time.perf_counter() - t0, 2), {}))
        return dest

    def wav_excerpt(self, url: str, dest: Path, source: str, start_s: float, duration_s: float) -> Path:
        """Fetch only ``[start_s, start_s + duration_s)`` of a remote PCM WAV and store it as FLAC."""
        if dest.exists():
            return dest
        header = _read_wav_header(url)
        sr, ch, bps = header["sample_rate"], header["channels"], header["bits_per_sample"]
        frame_bytes = ch * bps // 8
        first = int(start_s * sr)
        n = int(duration_s * sr)
        if first + n > header["frames"]:
            raise DownloadError(f"Excerpt beyond end of {url} ({header['frames'] / sr:.0f}s)")
        lo = header["data_offset"] + first * frame_bytes
        hi = lo + n * frame_bytes - 1
        self.monitor.check_can_write(n * frame_bytes)
        t0, started = time.perf_counter(), datetime.now(timezone.utc).isoformat()
        raw = bytearray()
        for attempt in range(self.retries + 1):
            try:
                with _request(url, (lo + len(raw), hi)) as r:
                    if r.status != 206:
                        raise DownloadError("Server does not support byte ranges")
                    while block := r.read(CHUNK):
                        raw.extend(block)
                break
            except DownloadError as exc:
                if attempt == self.retries:
                    raise
                log.warning("Excerpt failed, retrying", extra={"url": url, "error": str(exc)})
                time.sleep(2 ** attempt)
        if len(raw) != n * frame_bytes:
            raise DownloadError(f"Excerpt size mismatch for {url}")
        samples = pcm_to_int32(bytes(raw), bps, ch)
        dest.parent.mkdir(parents=True, exist_ok=True)
        subtype = "PCM_24" if bps == 24 else "PCM_16"
        sf.write(str(dest), samples if ch > 1 else samples[:, 0], sr, subtype=subtype, format="FLAC")
        back, _ = sf.read(str(dest), dtype="int32", always_2d=True)
        if not np.array_equal(back, samples):
            dest.unlink()
            raise DownloadError(f"Lossless FLAC verification failed for {dest}")
        self._record(LedgerEntry(url, str(dest), dest.stat().st_size, sha256_file(dest), "excerpt", source,
                                 started, round(time.perf_counter() - t0, 2),
                                 {"start_s": start_s, "duration_s": duration_s, "remote_bytes": len(raw),
                                  "sample_rate": sr, "bits": bps, "channels": ch}))
        return dest


def s3_list(base_url: str, prefix: str) -> list[tuple[str, int]]:
    """List ``(key, size)`` under ``prefix`` of a public S3 bucket via the anonymous ListObjectsV2 API."""
    import re
    import urllib.parse

    keys: list[tuple[str, int]] = []
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        with _request(f"{base_url}/?{urllib.parse.urlencode(q)}") as r:
            xml = r.read().decode("utf-8")
        keys += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", xml, re.S)]
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def _read_wav_header(url: str, probe: int = 4096) -> dict[str, int]:
    with _request(url, (0, probe - 1)) as r:
        head = r.read()
        total = int(r.headers.get("Content-Range", "/0").rsplit("/", 1)[1])
    return parse_wav_header(head, total)


def parse_wav_header(head: bytes, total_size: int) -> dict[str, int]:
    """Parse a RIFF/WAVE header (PCM) from the first bytes of a file."""
    if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise DownloadError("Not a RIFF/WAVE file")
    pos, fmt = 12, None
    while pos + 8 <= len(head):
        cid, size = head[pos:pos + 4], struct.unpack("<I", head[pos + 4:pos + 8])[0]
        if cid == b"fmt ":
            tag, ch, sr, _, _, bps = struct.unpack("<HHIIHH", head[pos + 8:pos + 24])
            if tag not in (1, 0xFFFE):
                raise DownloadError(f"Unsupported WAV encoding tag {tag}")
            fmt = (ch, sr, bps)
        elif cid == b"data":
            if fmt is None:
                raise DownloadError("WAV data chunk before fmt chunk")
            ch, sr, bps = fmt
            data_bytes = min(size, total_size - (pos + 8))
            return {"channels": ch, "sample_rate": sr, "bits_per_sample": bps, "data_offset": pos + 8,
                    "frames": data_bytes // (ch * bps // 8)}
        pos += 8 + size + (size % 2)
    raise DownloadError("WAV header not found in probe")


def pcm_to_int32(raw: bytes, bits: int, channels: int) -> np.ndarray:
    """Decode little-endian PCM bytes to int32 samples (left-aligned like libsndfile int32 reads)."""
    if bits == 16:
        x = np.frombuffer(raw, dtype="<i2").astype(np.int32) << 16
    elif bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        x = (b[:, 0] << 8) | (b[:, 1] << 16) | (b[:, 2] << 24)
    elif bits == 32:
        x = np.frombuffer(raw, dtype="<i4").astype(np.int32)
    else:
        raise DownloadError(f"Unsupported bit depth {bits}")
    return x.reshape(-1, channels)


def safe_extract(archive: Path, dest: Path, members_filter: tuple[str, ...] = ()) -> list[Path]:
    """Extract a tar archive, refusing absolute paths, '..' and links (path traversal protection)."""
    dest = dest.resolve()
    out: list[Path] = []
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            if members_filter and not m.name.lower().endswith(members_filter):
                continue
            target = (dest / m.name).resolve()
            if dest not in target.parents:
                raise DownloadError(f"Unsafe path in archive: {m.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, target.open("wb") as fh:  # type: ignore[union-attr]
                while block := src.read(CHUNK):
                    fh.write(block)
            out.append(target)
    return out


def wav_to_flac(src: Path, dest: Path) -> dict[str, Any]:
    """WAV -> FLAC keeping sample rate and channels, verified after writing.

    Integer PCM is stored losslessly (sample-exact check). 32/64-bit float WAV cannot be stored in
    FLAC, so it is quantised to 24-bit PCM; the measured maximum absolute error is returned
    (<= 2**-24 for in-range audio, i.e. ~-144 dBFS, far below any hydrophone noise floor).
    Values outside [-1, 1] would clip, so such files are refused instead of altered.
    """
    info = sf.info(str(src))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if info.subtype in ("PCM_16", "PCM_24", "PCM_U8", "PCM_S8"):
        data, sr = sf.read(str(src), dtype="int32", always_2d=True)
        sf.write(str(dest), data, sr, subtype=info.subtype, format="FLAC")
        back, _ = sf.read(str(dest), dtype="int32", always_2d=True)
        if back.shape != data.shape or not np.array_equal(back, data):
            dest.unlink(missing_ok=True)
            raise DownloadError(f"Lossless verification failed for {src.name}")
        return {"conversion": "lossless", "source_subtype": info.subtype, "max_abs_error": 0.0}
    if info.subtype in ("FLOAT", "DOUBLE"):
        data, sr = sf.read(str(src), dtype="float64", always_2d=True)
        peak = float(np.abs(data).max()) if data.size else 0.0
        if peak > 1.0:
            raise DownloadError(f"{src.name}: float audio exceeds full scale ({peak:.3f}); not converting")
        sf.write(str(dest), data, sr, subtype="PCM_24", format="FLAC")
        back, _ = sf.read(str(dest), dtype="float64", always_2d=True)
        err = float(np.abs(back - data).max()) if data.size else 0.0
        if back.shape != data.shape or err > 2.0 ** -23:
            dest.unlink(missing_ok=True)
            raise DownloadError(f"24-bit quantisation error too large for {src.name}: {err}")
        return {"conversion": "float_to_pcm24", "source_subtype": info.subtype, "max_abs_error": err}
    raise DownloadError(f"{src.name}: unsupported subtype {info.subtype} for FLAC conversion")
