"""Audio loading, metadata, resampling and validation, including corrupt/edge-case files."""

import numpy as np
import pytest
import soundfile as sf

from oceansentinel.data.audio_io import (AudioLoadError, iter_blocks, load_audio, read_metadata, resample,
                                         save_audio, to_mono)
from oceansentinel.data.validation import validate_audio

SR = 16000


def test_metadata_without_decoding(wav_factory):
    p = wav_factory(duration_s=1.5, sr=SR, channels=2)
    m = read_metadata(p)
    assert (m.sample_rate, m.channels, m.frames) == (SR, 2, int(1.5 * SR))
    assert m.duration_s == pytest.approx(1.5)
    assert m.format == "WAV" and m.size_bytes > 0


def test_load_mono_float32(wav_factory):
    clip = load_audio(wav_factory(channels=2))
    assert clip.samples.dtype == np.float32 and clip.samples.ndim == 1
    assert clip.duration_s == pytest.approx(2.0)


def test_load_keep_channels(wav_factory):
    clip = load_audio(wav_factory(channels=2), mono=False)
    assert clip.samples.shape == (2, 2 * SR)


def test_load_segment(wav_factory):
    clip = load_audio(wav_factory(duration_s=3.0), offset_s=1.0, duration_s=0.5)
    assert clip.samples.size == int(0.5 * SR) and clip.offset_s == 1.0


def test_offset_beyond_end(wav_factory):
    with pytest.raises(AudioLoadError, match="beyond end"):
        load_audio(wav_factory(duration_s=1.0), offset_s=5.0)


@pytest.mark.parametrize("orig,target", [(48000, 32000), (16000, 32000), (44100, 16000), (32000, 32000)])
def test_resample_lengths(orig, target):
    x = np.random.default_rng(0).standard_normal(orig).astype(np.float32)  # 1 second
    y = resample(x, orig, target)
    assert y.size == target and y.dtype == np.float32


def test_resample_preserves_tone_frequency():
    sr_in, sr_out = 48000, 16000
    t = np.arange(sr_in) / sr_in
    y = resample(np.sin(2 * np.pi * 1000 * t).astype(np.float32), sr_in, sr_out)
    peak_hz = np.argmax(np.abs(np.fft.rfft(y))) * sr_out / y.size
    assert abs(peak_hz - 1000) <= 1


def test_resample_antialiasing():
    """A 12 kHz tone must be removed when downsampling 48 kHz -> 16 kHz (Nyquist 8 kHz)."""
    sr = 48000
    t = np.arange(sr) / sr
    y = resample(np.sin(2 * np.pi * 12000 * t).astype(np.float32), sr, 16000)
    assert np.sqrt(np.mean(y**2)) < 0.01


def test_resample_invalid_rate():
    with pytest.raises(ValueError):
        resample(np.zeros(10, np.float32), 0, 16000)


def test_load_with_target_sr(wav_factory):
    clip = load_audio(wav_factory(sr=48000, duration_s=1.0), target_sr=32000)
    assert clip.sample_rate == 32000 and clip.samples.size == 32000


def test_to_mono_averages():
    x = np.stack([np.ones(4), -np.ones(4)]).astype(np.float32)
    assert np.allclose(to_mono(x), 0)


def test_iter_blocks_covers_file(wav_factory):
    p = wav_factory(duration_s=2.5)
    blocks = list(iter_blocks(p, block_s=1.0))
    assert [round(s, 3) for s, _ in blocks] == [0.0, 1.0, 2.0]
    assert sum(b.size for _, b in blocks) == int(2.5 * SR)


def test_save_rejects_empty_and_nan(tmp_path):
    with pytest.raises(ValueError):
        save_audio(tmp_path / "e.wav", np.zeros(0, np.float32), SR)
    with pytest.raises(ValueError):
        save_audio(tmp_path / "n.wav", np.array([0.0, np.nan], np.float32), SR)


def test_flac_roundtrip(tmp_path):
    x = (0.3 * np.sin(np.linspace(0, 100, SR))).astype(np.float32)
    p = save_audio(tmp_path / "a.flac", x, SR)
    assert np.allclose(load_audio(p).samples, x, atol=1e-3)


# ---------- error handling ----------

def test_missing_file(tmp_path):
    with pytest.raises(AudioLoadError, match="not found"):
        load_audio(tmp_path / "missing.wav")


def test_directory_instead_of_file(tmp_path):
    (tmp_path / "d.wav").mkdir()
    with pytest.raises(AudioLoadError, match="Not a file"):
        read_metadata(tmp_path / "d.wav")


def test_unsupported_extension(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    with pytest.raises(AudioLoadError, match="Unsupported"):
        load_audio(p)


def test_zero_byte_file(tmp_path):
    p = tmp_path / "empty.wav"
    p.write_bytes(b"")
    with pytest.raises(AudioLoadError, match="empty"):
        load_audio(p)


def test_corrupt_file(tmp_path):
    p = tmp_path / "corrupt.wav"
    p.write_bytes(b"RIFF\x00\x00\x00\x00WAVEgarbage" * 10)
    with pytest.raises(AudioLoadError, match="Corrupt"):
        load_audio(p)


def test_truncated_file_still_reads_or_errors_cleanly(wav_factory):
    p = wav_factory(duration_s=1.0)
    data = p.read_bytes()
    p.write_bytes(data[: len(data) // 2])  # header claims more frames than exist
    try:
        clip = load_audio(p)
        assert clip.samples.size > 0
    except AudioLoadError:
        pass  # either outcome is acceptable; an unhandled exception is not


def test_header_only_wav(tmp_path):
    p = tmp_path / "header_only.wav"
    sf.write(str(p), np.zeros(0, np.float32), SR)
    with pytest.raises(AudioLoadError, match="no samples"):
        load_audio(p)


# ---------- validation ----------

def test_valid_file_passes(wav_factory, audio_cfg):
    r = validate_audio(wav_factory(), audio_cfg)
    assert r.ok and r.issues == [] and r.stats["rms_dbfs"] < 0


@pytest.mark.parametrize("setup,code,ok", [
    ("missing", "MISSING", False),
    ("empty", "EMPTY", False),
    ("corrupt", "CORRUPT", False),
    ("txt", "UNSUPPORTED_FORMAT", False),
    ("header_only", "EMPTY", False),
])
def test_validation_file_errors(tmp_path, audio_cfg, setup, code, ok):
    p = tmp_path / ("a.txt" if setup == "txt" else "a.wav")
    if setup == "empty":
        p.write_bytes(b"")
    elif setup == "corrupt":
        p.write_bytes(b"not audio at all" * 20)
    elif setup == "txt":
        p.write_text("x")
    elif setup == "header_only":
        sf.write(str(p), np.zeros(0, np.float32), SR)
    r = validate_audio(p, audio_cfg)
    assert code in r.codes and r.ok is ok


def test_silence_flagged(wav_factory, audio_cfg):
    r = validate_audio(wav_factory(kind="silence"), audio_cfg)
    assert "SILENCE" in r.codes and r.ok  # warning, not error


def test_clipping_flagged(wav_factory, audio_cfg):
    r = validate_audio(wav_factory(kind="clipped"), audio_cfg)
    assert "CLIPPING" in r.codes


def test_too_short(wav_factory, audio_cfg):
    r = validate_audio(wav_factory(duration_s=0.1), audio_cfg)
    assert "TOO_SHORT" in r.codes and not r.ok


def test_too_long_is_warning(wav_factory, audio_cfg):
    cfg = {**audio_cfg, "max_duration_s": 1.0}
    r = validate_audio(wav_factory(duration_s=2.0), cfg)
    assert "TOO_LONG" in r.codes and r.ok


def test_sample_rate_mismatch_and_upsampling(wav_factory, audio_cfg):
    r = validate_audio(wav_factory(sr=16000), audio_cfg, expected_sample_rate=32000)
    assert {"SAMPLE_RATE_MISMATCH", "UPSAMPLING_REQUIRED"} <= r.codes and r.ok


def test_unusual_and_too_low_sample_rate(wav_factory, audio_cfg):
    r = validate_audio(wav_factory(sr=11025), audio_cfg)
    assert "SAMPLE_RATE_UNUSUAL" in r.codes and r.ok
    r = validate_audio(wav_factory(sr=4000), audio_cfg)
    assert "SAMPLE_RATE_TOO_LOW" in r.codes and not r.ok


def test_dc_offset_flagged(tmp_path, audio_cfg):
    p = save_audio(tmp_path / "dc.wav", np.full(SR, 0.2, np.float32), SR)
    assert "DC_OFFSET" in validate_audio(p, audio_cfg).codes


def test_long_recording_streams(tmp_path, audio_cfg):
    """10 minutes at 8 kHz validates via block streaming without errors."""
    sr = 8000
    p = tmp_path / "long.wav"
    with sf.SoundFile(str(p), "w", sr, 1, "PCM_16") as fh:
        rng = np.random.default_rng(1)
        for _ in range(10):
            fh.write((0.05 * rng.standard_normal(60 * sr)).astype(np.float32))
    r = validate_audio(p, audio_cfg)
    assert r.ok and r.metadata.duration_s == pytest.approx(600.0)
    assert r.stats["samples"] == 600 * sr


def test_report_serialisable(wav_factory, audio_cfg):
    import json
    json.dumps(validate_audio(wav_factory(), audio_cfg).to_dict())
