"""Backbone-specific input adapters with a common interface.

Each adapter turns a mono float32 waveform at the *source* rate plus window times into exactly the
tensor its pretrained model expects (verified against official code; see
docs/preprocessing/BACKBONE_SPEC.md). Adapters never touch files on disk.

    adapter = get_adapter("ast", cfg)
    batch = adapter.prepare(waveform, source_sr, [(0.0, 10.24), (5.12, 15.36)])
    batch.inputs.shape  # (2, 1024, 128)

* Perch 2.0: 32 kHz waveform frames of 160,000 samples, per-frame mean removal and peak
  normalisation to 0.25 (perch-hoplite ``TaxonomyModelTF``); spectrogram is computed inside the model.
* PANNs CNN14: 32 kHz waveform, no normalisation; the model computes STFT (1024/320, Hann, centred,
  reflect) and a 64-band Slaney mel log-power spectrogram (50-14000 Hz) internally. ``features()``
  reproduces that front end for inspection/XAI only.
* AST: 16 kHz waveform -> torchaudio Kaldi fbank (25 ms/10 ms, Hanning, 128 bins) -> pad/truncate
  to 1024 frames -> (x - mean) / (2 * std), as in Hugging Face ``ASTFeatureExtractor``.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from oceansentinel.data.audio_io import resample
from oceansentinel.preprocess.normalize import perch_hoplite_normalize


@dataclass
class AdapterBatch:
    inputs: np.ndarray                    # model-ready array
    sample_rate: int
    windows: list[tuple[float, float]]
    padded_samples: list[int]
    meta: dict[str, Any] = field(default_factory=dict)


class BackboneAdapter:
    name = "base"

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        self.cfg = dict(cfg)
        self.sample_rate = int(cfg["sample_rate"])

    def to_rate(self, waveform: np.ndarray, source_sr: int) -> np.ndarray:
        """Anti-aliased polyphase resampling of the whole (channel-selected) recording, once."""
        return resample(np.asarray(waveform, dtype=np.float32), source_sr, self.sample_rate)

    def _cut(self, x: np.ndarray, windows: Sequence[tuple[float, float]], length: int) -> tuple[np.ndarray, list[int]]:
        out = np.zeros((len(windows), length), dtype=np.float32)
        pads = []
        for i, (s, _) in enumerate(windows):
            a = int(round(s * self.sample_rate))
            seg = x[a:a + length]
            out[i, : len(seg)] = seg
            pads.append(length - len(seg))
        return out, pads

    def prepare(self, waveform: np.ndarray, source_sr: int, windows: Sequence[tuple[float, float]],
                already_resampled: bool = False) -> AdapterBatch:
        raise NotImplementedError

    @staticmethod
    def available() -> tuple[bool, str]:
        return True, "numpy only"


class PerchAdapter(BackboneAdapter):
    name = "perch"

    def prepare(self, waveform, source_sr, windows, already_resampled=False):
        x = waveform if already_resampled else self.to_rate(waveform, source_sr)
        n = int(self.cfg["window_samples"])
        frames, pads = self._cut(x, windows, n)
        if self.cfg.get("normalization") == "perch_hoplite":
            frames = perch_hoplite_normalize(frames, float(self.cfg.get("target_peak", 0.25)))
        return AdapterBatch(frames, self.sample_rate, list(windows), pads,
                            {"normalization": self.cfg.get("normalization"), "shape": "(N, 160000)"})


class PannsAdapter(BackboneAdapter):
    name = "panns_cnn14"

    def prepare(self, waveform, source_sr, windows, already_resampled=False):
        x = waveform if already_resampled else self.to_rate(waveform, source_sr)
        length = int(round((windows[0][1] - windows[0][0]) * self.sample_rate)) if windows else 0
        frames, pads = self._cut(x, windows, length)
        return AdapterBatch(frames, self.sample_rate, list(windows), pads,
                            {"normalization": "none", "shape": "(N, samples)"})

    def features(self, frames: np.ndarray) -> np.ndarray:
        """(N, samples) -> (N, 1, T, 64) log-mel exactly as Cnn14's front end (needs torch/torchaudio)."""
        import torch
        import torchaudio

        c = self.cfg
        x = torch.from_numpy(np.asarray(frames, dtype=np.float32))
        win = torch.hann_window(int(c["n_fft"]), periodic=True)
        spec = torch.stft(x, n_fft=int(c["n_fft"]), hop_length=int(c["hop_length"]), win_length=int(c["n_fft"]),
                          window=win, center=True, pad_mode="reflect", return_complex=True).abs() ** 2
        fb = torchaudio.functional.melscale_fbanks(int(c["n_fft"]) // 2 + 1, float(c["fmin"]), float(c["fmax"]),
                                                   int(c["n_mels"]), self.sample_rate, norm="slaney",
                                                   mel_scale="slaney")
        mel = torch.matmul(spec.transpose(1, 2), fb)                      # (N, T, 64)
        logmel = 10.0 * torch.log10(torch.clamp(mel, min=float(c["amin"])))
        return logmel.unsqueeze(1).numpy()

    @staticmethod
    def available():
        ok = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchaudio") is not None
        return True, "waveform output needs numpy; features() needs torch+torchaudio: " + ("present" if ok else "missing")


class ASTAdapter(BackboneAdapter):
    name = "ast"

    def prepare(self, waveform, source_sr, windows, already_resampled=False):
        import torch
        import torchaudio.compliance.kaldi as kaldi

        x = waveform if already_resampled else self.to_rate(waveform, source_sr)
        c = self.cfg
        n = int(round((windows[0][1] - windows[0][0]) * self.sample_rate)) if windows else 0
        frames, pads = self._cut(x, windows, n)
        max_len, n_mels = int(c["max_length"]), int(c["num_mel_bins"])
        out = np.zeros((len(frames), max_len, n_mels), dtype=np.float32)
        n_frames = []
        for i, w in enumerate(frames):
            fb = kaldi.fbank(torch.from_numpy(w).unsqueeze(0), sample_frequency=self.sample_rate,
                             window_type="hanning", num_mel_bins=n_mels)
            t = min(fb.shape[0], max_len)
            n_frames.append(int(fb.shape[0]))
            out[i, :t] = fb[:t].numpy()
            # rows beyond t stay 0 (HF pads the *fbank* with zeros before normalising)
        out = (out - float(c["mean"])) / (float(c["std"]) * 2.0)
        return AdapterBatch(out, self.sample_rate, list(windows), pads,
                            {"normalization": "AudioSet mean/std (HF)", "fbank_frames": n_frames,
                             "shape": f"(N, {max_len}, {n_mels})"})

    @staticmethod
    def available():
        ok = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchaudio") is not None
        return ok, "needs torch + torchaudio (kaldi fbank): " + ("present" if ok else "missing")


ADAPTERS = {"perch": PerchAdapter, "panns_cnn14": PannsAdapter, "ast": ASTAdapter}


def get_adapter(name: str, backbones_cfg: Mapping[str, Any]) -> BackboneAdapter:
    if name not in ADAPTERS:
        raise KeyError(f"Unknown backbone {name!r}; choose from {sorted(ADAPTERS)}")
    return ADAPTERS[name](backbones_cfg[name])
