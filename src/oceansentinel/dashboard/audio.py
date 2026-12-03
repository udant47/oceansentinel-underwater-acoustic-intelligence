"""Segment-level audio access for the dashboard: reads only the requested span, applies the recording's
Phase 2 channel rule (so what you hear/see is what the model received), display spectrograms, WAV bytes."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from oceansentinel.data.audio_io import SUPPORTED_EXTENSIONS, resample
from oceansentinel.preprocess import channels as ch

MAX_SEGMENT_S = 120.0


def read_segment(path: Path, start_s: float, end_s: float, channel_method: str = "first",
                 stats: ch.ChannelStats | None = None) -> tuple[np.ndarray, int]:
    """Mono float32 samples for [start_s, end_s) and the file's native rate. Seeks; never reads the whole file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"audio file not found: {path.as_posix()}")
    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s")
    if end_s - start_s > MAX_SEGMENT_S:
        raise ValueError(f"segment longer than {MAX_SEGMENT_S:.0f} s; choose a shorter range")
    with sf.SoundFile(str(path)) as f:
        sr, n = f.samplerate, f.frames
        a = max(0, int(round(start_s * sr)))
        b = min(n, int(round(end_s * sr)))
        if a >= n or b <= a:
            raise ValueError("requested range is outside the recording")
        f.seek(a)
        data = f.read(b - a, dtype="float32", always_2d=True)
    x = ch.apply(data, channel_method if channel_method else "first", stats)
    if not np.isfinite(x).all():
        raise ValueError("audio contains non-finite samples")
    return x, sr


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 128, fmin: float = 60.0, fmax: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """HTK mel filterbank (n_mels, n_fft//2+1) and the mel-band centre frequencies in Hz."""
    fmax = min(fmax or sr / 2, sr / 2)
    mel = lambda f: 2595.0 * np.log10(1.0 + np.asarray(f, float) / 700.0)  # noqa: E731
    imel = lambda m: 700.0 * (10 ** (np.asarray(m, float) / 2595.0) - 1.0)  # noqa: E731
    pts = imel(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / max(c - lo, 1e-9)
        down = (hi - freqs) / max(hi - c, 1e-9)
        fb[i] = np.clip(np.minimum(up, down), 0, None)
    return fb, pts[1:-1]


def log_mel(x: np.ndarray, sr: int, n_fft: int = 1024, hop_s: float = 0.01, n_mels: int = 128,
            fmin: float = 60.0, fmax: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Display log-mel spectrogram (dB). Returns (S[n_mels, frames], frame times s, mel centres Hz).
    This is a visualisation of the audio, not the model's internal front end."""
    x = np.asarray(x, np.float64)
    if x.ndim != 1 or x.size < n_fft:
        raise ValueError("segment too short for a spectrogram")
    from scipy.signal import stft
    hop = max(1, int(round(hop_s * sr)))
    f, t, Z = stft(x, sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False)
    fb, centres = mel_filterbank(sr, n_fft, n_mels, fmin, fmax)
    M = fb @ (np.abs(Z) ** 2)
    return 10 * np.log10(M + 1e-12), t, centres


def wav_bytes(x: np.ndarray, sr: int, max_sr: int = 48000) -> bytes:
    """16-bit WAV for st.audio; downsampled when the source rate is very high (e.g. 250 kHz)."""
    if sr > max_sr:
        x, sr = resample(np.asarray(x, np.float32), sr, max_sr), max_sr
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    y = x / peak * 0.9 if peak > 0 else x
    buf = io.BytesIO()
    sf.write(buf, y.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def validate_upload(name: str, data: bytes, max_mb: float = 200.0, max_duration_s: float = 3 * 3600,
                    min_duration_s: float = 5.0) -> dict:
    """Checks an uploaded file before anything is stored. Raises ValueError with a user-facing reason."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS - {".mp3"}:
        raise ValueError(f"unsupported file type {ext or '(none)'}; use one of {sorted(SUPPORTED_EXTENSIONS - {'.mp3'})}")
    if len(data) == 0:
        raise ValueError("the file is empty")
    if len(data) > max_mb * 1e6:
        raise ValueError(f"file larger than {max_mb:.0f} MB")
    try:
        info = sf.info(io.BytesIO(data))
    except Exception as ex:  # noqa: BLE001  (libsndfile raises several types)
        raise ValueError(f"the audio could not be decoded ({type(ex).__name__}); the file may be corrupted") from ex
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError("the audio has no samples")
    dur = info.frames / info.samplerate
    if dur < min_duration_s:
        raise ValueError(f"audio is {dur:.1f} s; at least {min_duration_s:.0f} s (one 5 s analysis window) is required")
    if dur > max_duration_s:
        raise ValueError(f"audio is {dur / 3600:.1f} h; the limit is {max_duration_s / 3600:.0f} h")
    if info.samplerate < 16000:
        raise ValueError(f"sample rate {info.samplerate} Hz is below 16 kHz; Perch expects content up to 16 kHz (32 kHz input)")
    with sf.SoundFile(io.BytesIO(data)) as f:
        probe = f.read(min(info.frames, info.samplerate * 10), dtype="float32", always_2d=True)
    if not np.isfinite(probe).all():
        raise ValueError("the audio contains NaN/inf samples")
    if np.max(np.abs(probe)) == 0:
        raise ValueError("the first 10 s are digital silence; the file may be empty or corrupted")
    return {"format": info.format, "subtype": info.subtype, "sample_rate": info.samplerate, "channels": info.channels,
            "duration_s": dur, "size_mb": len(data) / 1e6}
