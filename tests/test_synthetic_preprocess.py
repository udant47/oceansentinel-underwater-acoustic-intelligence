"""Synthetic audio generation, framing and backbone input specs."""

import csv

import numpy as np
import pytest

from oceansentinel.data.audio_io import AudioClip, load_audio
from oceansentinel.data.synthetic import (SYNTHETIC_CLASSES, SyntheticEvent, click_train, colored_noise,
                                          generate_example, generate_scene, mix_at_snr, silence, tone,
                                          vessel_noise, whale_upsweep, write_synthetic_dataset)
from oceansentinel.data.validation import validate_audio
from oceansentinel.preprocess.base import BackboneInputSpec, frame_signal, peak_normalize, prepare_waveform
from oceansentinel.utils.config import load_config

SR = 16000


def _dominant_hz(x, sr):
    return np.argmax(np.abs(np.fft.rfft(x))) * sr / x.size


def test_tone_frequency():
    assert abs(_dominant_hz(tone(1000, 1.0, SR), SR) - 1000) <= 1


def test_tone_rejects_above_nyquist():
    with pytest.raises(ValueError):
        tone(9000, 1.0, SR)


def test_silence_and_zero_duration():
    assert not silence(1.0, SR).any()
    assert silence(0.0, SR).size == 0
    assert colored_noise(0.0, SR, 1.0, np.random.default_rng(0)).size == 0


def test_negative_duration_rejected():
    with pytest.raises(ValueError):
        silence(-1.0, SR)


def test_colored_noise_spectral_slope():
    x = colored_noise(10.0, SR, 2.0, np.random.default_rng(0))
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(x.size, 1 / SR)
    low, high = p[(f > 10) & (f < 100)].mean(), p[(f > 1000) & (f < 2000)].mean()
    assert low > 100 * high  # brown noise: strongly low-frequency weighted


def test_whale_upsweep_band():
    x = whale_upsweep(2.0, SR, 50, 250)
    assert 40 <= _dominant_hz(x, SR) <= 260


def test_click_train_is_sparse_and_high_frequency():
    x = click_train(1.0, SR, rate_hz=10, click_freq=5000)
    assert (np.abs(x) > 1e-3).mean() < 0.05
    assert _dominant_hz(x, SR) > 3000


def test_vessel_noise_low_frequency():
    x = vessel_noise(2.0, SR, np.random.default_rng(0))
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(x.size, 1 / SR)
    assert p[f < 1000].sum() > 0.9 * p.sum()
    assert np.max(np.abs(x)) <= 0.3 + 1e-6


def test_mix_at_snr_exact():
    rng = np.random.default_rng(0)
    s, n = tone(500, 1.0, SR), rng.standard_normal(SR).astype(np.float32)
    mixed = mix_at_snr(s, n, 6.0)
    snr = 10 * np.log10(np.mean(s**2) / np.mean((mixed - s) ** 2))
    assert snr == pytest.approx(6.0, abs=0.01)


def test_mix_shape_mismatch():
    with pytest.raises(ValueError):
        mix_at_snr(np.zeros(3), np.zeros(4), 0)


def test_generation_is_deterministic():
    a = generate_example("vessel_noise", 1.0, SR, np.random.default_rng(7))
    b = generate_example("vessel_noise", 1.0, SR, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_unknown_class():
    with pytest.raises(ValueError):
        generate_example("kraken", 1.0, SR, np.random.default_rng(0))


def test_scene_places_events():
    scene = generate_scene(10.0, SR, [SyntheticEvent("whale_upsweep", 2.0, 5.0)], seed=0)
    assert scene.size == 10 * SR
    energy = lambda a, b: np.mean(scene[int(a * SR):int(b * SR)] ** 2)  # noqa: E731
    assert energy(2.5, 4.5) > 5 * energy(6.0, 9.0)


def test_scene_rejects_out_of_bounds_event():
    with pytest.raises(ValueError):
        generate_scene(5.0, SR, [SyntheticEvent("ambient", 4.0, 6.0)])


def test_dataset_written_and_valid(tmp_path, audio_cfg):
    manifest = write_synthetic_dataset(tmp_path / "syn", SR, per_class=2, duration_s=1.0, seed=3)
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    assert len(rows) == 2 * len(SYNTHETIC_CLASSES)
    assert {r["label"] for r in rows} == set(SYNTHETIC_CLASSES)
    for r in rows:
        rep = validate_audio(manifest.parent / r["path"], audio_cfg, SR)
        assert rep.ok, rep.issues
        assert load_audio(manifest.parent / r["path"]).sample_rate == SR


# ---------- framing / backbone specs ----------

# 5.4 s -> 2: the trailing window (2.5-7.5 s) holds 2.9 s of real audio (>= 25%), so the last
# 0.4 s is not dropped. 5.2 s with min_fraction=0.6 (needs 3 s) -> trailing window dropped.
@pytest.mark.parametrize("n_s,expected", [(30.0, 11), (5.0, 1), (6.0, 2), (5.4, 2), (0.3, 1)])
def test_frame_counts(n_s, expected):
    sr = 1000
    w = frame_signal(np.ones(int(n_s * sr), np.float32), sr, 5.0, 2.5)
    assert w.frames.shape == (expected, 5000)
    assert w.end_s[-1] == pytest.approx(min(n_s, w.start_s[-1] + 5.0))


def test_frame_tail_dropped_below_min_fraction():
    w = frame_signal(np.ones(5200, np.float32), 1000, 5.0, 2.5, min_fraction=0.6)
    assert w.frames.shape[0] == 1
    w = frame_signal(np.ones(5200, np.float32), 1000, 5.0, 2.5, pad_last=False)
    assert w.frames.shape[0] == 1


def test_frame_padding_is_zero():
    w = frame_signal(np.ones(300, np.float32), 1000, 1.0, 0.5)
    assert w.frames.shape == (1, 1000) and w.frames[0, :300].all() and not w.frames[0, 300:].any()


def test_frame_empty_and_invalid():
    assert frame_signal(np.zeros(0, np.float32), 1000, 1.0, 0.5).frames.shape == (0, 1000)
    with pytest.raises(ValueError):
        frame_signal(np.zeros((2, 10), np.float32), 1000, 1.0, 0.5)
    with pytest.raises(ValueError):
        frame_signal(np.zeros(10, np.float32), 1000, 0.0, 0.5)


def test_frames_match_source():
    x = np.arange(10_000, dtype=np.float32)
    w = frame_signal(x, 1000, 2.0, 1.0)
    for i, s in enumerate(w.start_s):
        a = int(s * 1000)
        assert np.array_equal(w.frames[i], x[a:a + 2000])


@pytest.mark.parametrize("name", ["perch", "panns_cnn14", "ast"])
def test_prepare_waveform_per_backbone(project, name):
    spec = BackboneInputSpec.from_config(load_config(overrides=[f"configs/backbones/{name}.yaml"]).get("backbone"))
    clip = AudioClip(np.stack([tone(440, 3.0, 48000)] * 2), 48000)
    x = prepare_waveform(clip, spec)
    assert x.ndim == 1 and x.dtype == np.float32
    assert x.size == 3 * spec.sample_rate
    if spec.normalize == "peak":
        assert np.max(np.abs(x)) == pytest.approx(0.95, abs=1e-3)
    w = frame_signal(x, spec.sample_rate, spec.window_seconds, spec.hop_seconds)
    assert w.frames.shape == (1, spec.window_samples)


def test_spec_validation():
    with pytest.raises(ValueError):
        BackboneInputSpec.from_config({"name": "x", "framework": "pytorch", "sample_rate": 16000,
                                       "window_seconds": 0, "embedding_dim": 8})


def test_peak_normalize_silence_safe():
    assert not peak_normalize(np.zeros(10, np.float32)).any()


def test_unknown_normalize_mode():
    spec = BackboneInputSpec("x", "pytorch", 16000, 1.0, 1.0, "waveform", 8, normalize="loud")
    with pytest.raises(ValueError):
        prepare_waveform(AudioClip(np.zeros(16000, np.float32), 16000), spec)
