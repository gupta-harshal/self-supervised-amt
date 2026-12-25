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
    )  # (n_freqs, n_frames)
    power = spectrum.abs() ** 2
    mel_power = fb @ power  # (n_mels, n_frames)
    log_mel = torch.log(mel_power + 1e-6).T  # (n_frames, n_mels)

    # Envelope: RMS over each STFT window, same centres as the STFT frames.
    if wave.numel() > cfg.n_fft // 2:
        padded = torch.nn.functional.pad(
            wave.unsqueeze(0), (cfg.n_fft // 2, cfg.n_fft // 2), mode="reflect"
        ).squeeze(0)
    else:
        padded = torch.nn.functional.pad(wave, (cfg.n_fft // 2, cfg.n_fft // 2))
    frames = padded.unfold(0, cfg.n_fft, cfg.hop_length)  # (n_frames, n_fft)
    # unfold may yield one frame fewer/more than stft depending on length; align.
    n = min(frames.shape[0], log_mel.shape[0])
    envelope = torch.log(torch.sqrt((frames[:n] ** 2).mean(dim=1) + 1e-12)).unsqueeze(1)
    return torch.cat([log_mel[:n], envelope], dim=1)


def cqt_features(*args, **kwargs):  # pragma: no cover - explicit stub
    """CQT is the documented January feature ablation, not yet implemented.

    Raising loudly is deliberate: a silent fallback to log-mel would
    corrupt the CQT-vs-log-mel comparison.
    """
    raise NotImplementedError(
        "CQT features are planned as the January ablation (see docs/methodology.md); "
        "use log-mel (extract_features) for now."
    )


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
