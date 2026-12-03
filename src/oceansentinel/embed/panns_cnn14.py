"""PANNs CNN14 (inference only), ported from the official implementation.

Architecture copied from qiuqiangkong/audioset_tagging_cnn ``pytorch/models.py`` (MIT License,
Copyright (c) 2018-2020 Qiuqiang Kong). The front end re-implements torchlibrosa's ``Spectrogram``
(conv1d STFT, reflect-padded, centred) and ``LogmelFilterBank`` using the *checkpoint's own* stored
STFT kernels (``conv_real``/``conv_imag``) and mel matrix (``melW``), so the features are exactly those
the model was trained on. Training-only parts (SpecAugment, mixup, dropout) are omitted: in eval mode
they are identity operations in the original code.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool_size=(2, 2)) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class _STFT(nn.Module):
    def __init__(self, n_fft: int, hop: int) -> None:
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.conv_real = nn.Conv1d(1, n_fft // 2 + 1, n_fft, stride=hop, bias=False)
        self.conv_imag = nn.Conv1d(1, n_fft // 2 + 1, n_fft, stride=hop, bias=False)


class _Spectrogram(nn.Module):
    def __init__(self, n_fft: int, hop: int) -> None:
        super().__init__()
        self.stft = _STFT(n_fft, hop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:            # (B, L) -> (B, 1, T, F)
        x = F.pad(x[:, None, :], (self.stft.n_fft // 2, self.stft.n_fft // 2), mode="reflect")
        real = self.stft.conv_real(x).transpose(1, 2)[:, None]
        imag = self.stft.conv_imag(x).transpose(1, 2)[:, None]
        return real ** 2 + imag ** 2


class _LogMel(nn.Module):
    def __init__(self, n_freq: int, n_mels: int, amin: float = 1e-10, ref: float = 1.0) -> None:
        super().__init__()
        self.melW = nn.Parameter(torch.zeros(n_freq, n_mels), requires_grad=False)
        self.amin, self.ref = amin, ref

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mel = torch.matmul(x, self.melW)
        return 10.0 * torch.log10(torch.clamp(mel, min=self.amin)) - 10.0 * torch.log10(
            torch.tensor(max(self.amin, self.ref), dtype=mel.dtype, device=mel.device))


class Cnn14(nn.Module):
    """Returns the official 2048-d ``embedding`` (fc1 + ReLU) and the ``pooled`` conv features before fc1."""

    def __init__(self, n_fft: int = 1024, hop: int = 320, n_mels: int = 64, classes: int = 527) -> None:
        super().__init__()
        self.spectrogram_extractor = _Spectrogram(n_fft, hop)
        self.logmel_extractor = _LogMel(n_fft // 2 + 1, n_mels)
        self.bn0 = nn.BatchNorm2d(n_mels)
        chans = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(chans[i], chans[i + 1]))
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes, bias=True)

    def forward(self, wave: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.logmel_extractor(self.spectrogram_extractor(wave))     # (B, 1, T, 64)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(1, 6):
            x = getattr(self, f"conv_block{i}")(x, pool_size=(2, 2))
        x = self.conv_block6(x, pool_size=(1, 1))
        x = torch.mean(x, dim=3)
        pooled = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
        emb = F.relu_(self.fc1(pooled))
        return {"embedding": emb, "pooled": pooled, "clipwise": torch.sigmoid(self.fc_audioset(emb))}

    def logmel(self, wave: torch.Tensor) -> torch.Tensor:
        return self.logmel_extractor(self.spectrogram_extractor(wave))


def load_cnn14(path: str, device: str = "cpu") -> Cnn14:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model = Cnn14()
    missing, unexpected = model.load_state_dict(state, strict=True), None
    del missing, unexpected
    return model.eval().to(device)
