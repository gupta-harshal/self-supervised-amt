import numpy as np
import pytest
import torch

from amt.features import FeatureConfig, FeatureNormaliser, extract_features
from amt.features.logmel import cqt_features


@pytest.fixture()
def cfg() -> FeatureConfig:
    return FeatureConfig()


def test_shape_and_frame_rate(cfg):
    wave = np.zeros(cfg.sample_rate * 4, dtype=np.float32)  # 4 s
    feats = extract_features(wave, cfg)
    assert cfg.frames_per_second == 50.0
    assert feats.shape[1] == 129
    assert abs(feats.shape[0] - 200) <= 1  # 4 s * 50 fps (+ centre frame)


def test_finite_for_silence_and_tone(cfg):
    silence = extract_features(np.zeros(16000, dtype=np.float32), cfg)
    t = np.arange(16000) / cfg.sample_rate
    tone = extract_features((0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), cfg)
    assert torch.isfinite(silence).all() and torch.isfinite(tone).all()
    # A 440 Hz tone must put more log-mel energy in some bin than silence.
    assert tone[:, :128].max() > silence[:, :128].max() + 1.0


def test_repeatable(cfg):
    rng = np.random.default_rng(0)
    wave = rng.standard_normal(32000).astype(np.float32) * 0.1
    assert torch.equal(extract_features(wave, cfg), extract_features(wave, cfg))


def test_envelope_tracks_amplitude(cfg):
    t = np.arange(32000) / cfg.sample_rate
    quiet = extract_features((0.01 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), cfg)
    loud = extract_features((0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), cfg)
    assert loud[:, 128].mean() > quiet[:, 128].mean() + 1.0


def test_normaliser_uses_fitted_stats_only(cfg):
    feats = [torch.randn(50, 129) * 3 + 5, torch.randn(50, 129) * 3 + 5]
    norm = FeatureNormaliser.fit(feats)
    out = norm(torch.cat(feats))
    assert out.mean(dim=0).abs().max() < 0.2
    assert (out.std(dim=0) - 1).abs().max() < 0.2
    restored = FeatureNormaliser.from_state_dict(norm.state_dict())
    assert torch.allclose(restored(feats[0]), norm(feats[0]), atol=1e-5)


def test_cqt_frequency_and_envelope():
    cfg = FeatureConfig(kind="cqt", f_min=55, f_max=3520, n_mels=72)
    wave = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    features = extract_features(wave, cfg)
    assert features.shape == (51, 73)
    assert features[25, :-1].argmax().item() == 36
    assert torch.allclose(features[:, -1], extract_features(wave)[:, -1])
    assert torch.isfinite(cqt_features(np.zeros(16000))).all()
