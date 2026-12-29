"""Log-mel + amplitude-envelope feature extraction.

Exact numbers (defaults): 16 kHz mono audio, n_fft=1024 (64 ms window),
hop=320 samples (20 ms -> 50 frames/second, matching the 20 ms token
time-bin so feature frames and onset bins share a grid), 128 mel bins
from 30 Hz to 8 kHz, natural log of mel power with a 1e-6 floor.

The amplitude envelope is the per-frame RMS computed on the same frame
grid (same centres as the STFT) and appended as one extra channel, so a
feature frame is a 129-vector: [128 log-mel bins, log-RMS envelope].
The envelope is onset-sensitive where log-mel smears transients.

Implemented directly on torch's STFT + an explicit mel filterbank
instead of librosa/torchaudio: one less heavy dependency, fully
deterministic, and every step is inspectable for the viva. The mel
filterbank uses the Slaney-style mel scale with area normalisation.

Normalisation statistics must come from the training split only
(see FeatureNormaliser); using val/test statistics would leak.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    n_fft: int = 1024
    hop_length: int = 320
    n_mels: int = 128
    f_min: float = 30.0
    f_max: float = 8000.0
    kind: str = "logmel"

    @property
    def frames_per_second(self) -> float:
        return self.sample_rate / self.hop_length

    @property
    def feature_dim(self) -> int:
        return self.n_mels + 1  # + envelope channel

    def n_frames(self, n_samples: int) -> int:
        # torch.stft with center=True
        return 1 + n_samples // self.hop_length


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(cfg: FeatureConfig) -> torch.Tensor:
    """Triangular mel filterbank, shape (n_mels, n_fft//2 + 1), area-normalised."""
    n_freqs = cfg.n_fft // 2 + 1
    fft_freqs = np.linspace(0, cfg.sample_rate / 2, n_freqs)
    mel_points = np.linspace(_hz_to_mel(np.array(cfg.f_min)), _hz_to_mel(np.array(cfg.f_max)), cfg.n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fb = np.zeros((cfg.n_mels, n_freqs), dtype=np.float64)
    for m in range(cfg.n_mels):
        left, centre, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = (fft_freqs - left) / max(centre - left, 1e-9)
        falling = (right - fft_freqs) / max(right - centre, 1e-9)
        fb[m] = np.maximum(0.0, np.minimum(rising, falling))
        fb[m] *= 2.0 / max(right - left, 1e-9)  # Slaney area normalisation
    return torch.tensor(fb, dtype=torch.float32)


_FILTERBANK_CACHE: dict[FeatureConfig, torch.Tensor] = {}


def extract_features(waveform: np.ndarray | torch.Tensor, cfg: FeatureConfig | None = None) -> torch.Tensor:
    """Waveform (1-D, cfg.sample_rate) -> features (n_frames, n_mels + 1)."""
    cfg = cfg or FeatureConfig()
    if cfg.kind == "cqt":
        return cqt_features(waveform, cfg)
    if cfg.kind != "logmel":
        raise ValueError("Expected logmel or cqt")
    if isinstance(waveform, np.ndarray):
        wave = torch.tensor(waveform, dtype=torch.float32)
    else:
        wave = waveform.to(torch.float32)
    if wave.ndim != 1:
        raise ValueError(f"expected 1-D waveform, got shape {tuple(wave.shape)}")
    if cfg not in _FILTERBANK_CACHE:
        _FILTERBANK_CACHE[cfg] = mel_filterbank(cfg)
    fb = _FILTERBANK_CACHE[cfg]

    window = torch.hann_window(cfg.n_fft)
    spectrum = torch.stft(
        wave, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
        window=window, center=True, return_complex=True,
        pad_mode="reflect" if wave.numel() > cfg.n_fft // 2 else "constant",
    )  # (n_freqs, n_frames)
    power = spectrum.abs() ** 2
    mel_power = fb @ power  # (n_mels, n_frames)
    log_mel = torch.log(mel_power + 1e-6).T  # (n_frames, n_mels)

    return torch.cat([log_mel, log_rms(wave, cfg)], dim=1)


def log_rms(wave, cfg):
    """RMS over centred windows on the shared time grid."""
    if wave.numel() > cfg.n_fft // 2:
        padded = torch.nn.functional.pad(
            wave.unsqueeze(0), (cfg.n_fft // 2, cfg.n_fft // 2), mode="reflect"
        ).squeeze(0)
    else:
        padded = torch.nn.functional.pad(wave, (cfg.n_fft // 2, cfg.n_fft // 2))
    frames = padded.unfold(0, cfg.n_fft, cfg.hop_length)  # (n_frames, n_fft)
    return 0.5 * torch.log(frames.square().mean(dim=1, keepdim=True) + 1e-12)


def cqt_features(waveform, cfg=None):
    """Direct constant-Q analysis with one Hann kernel per log-frequency bin."""
    cfg = cfg or FeatureConfig()
    wave = torch.as_tensor(waveform, dtype=torch.float32)
    if wave.ndim != 1 or not 0 < cfg.f_min < cfg.f_max <= cfg.sample_rate / 2:
        raise ValueError("Expected mono input and valid CQT frequency limits")
    ratio = (cfg.f_max / cfg.f_min) ** (1 / cfg.n_mels)
    powers = []
    for index in range(cfg.n_mels):
        freq = cfg.f_min * ratio ** index
        radius = max(1, round(cfg.sample_rate / (2 * freq * (ratio - 1))))
        t = torch.arange(-radius, radius + 1) / cfg.sample_rate
        window = torch.hann_window(len(t), periodic=False)
        phase = 2 * torch.pi * freq * t
        kernel = torch.stack([phase.cos(), phase.sin()]) * (window / window.sum())
        # Odd kernel: one extra right sample includes the final centre at len(wave).
        frames = torch.nn.functional.pad(wave, (radius, radius + 1)).unfold(0, len(t), cfg.hop_length)
        powers.append((frames @ kernel.T).square().sum(dim=1))
    return torch.cat([torch.log(torch.stack(powers, dim=1) + 1e-6), log_rms(wave, cfg)], dim=1)


class FeatureNormaliser:
    """Per-dimension standardisation fitted on training features only."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean = mean
        self.std = std.clamp(min=1e-5)

    @classmethod
    def fit(cls, feature_list: list[torch.Tensor]) -> "FeatureNormaliser":
        if not feature_list:
            raise ValueError("cannot fit normaliser on an empty list")
        stacked = torch.cat(feature_list, dim=0)
        return cls(stacked.mean(dim=0), stacked.std(dim=0))

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.mean) / self.std

    def state_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, state: dict[str, list[float]]) -> "FeatureNormaliser":
        return cls(torch.tensor(state["mean"]), torch.tensor(state["std"]))
