"""Torch dataset + collate over clips, and label-fraction subsetting."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from amt.data.clips import Clip
from amt.features import FeatureConfig, FeatureNormaliser, extract_features
from amt.tokenisation import NoteTokeniser


class ClipDataset(Dataset):
    """Pre-extracts features once (clips are small); items are dicts."""

    def __init__(
        self,
        clips: list[Clip],
        feature_cfg: FeatureConfig,
        tokeniser: NoteTokeniser,
        normaliser: FeatureNormaliser | None = None,
        max_tokens: int = 512,
    ) -> None:
        self.clips = clips
        self.tokeniser = tokeniser
        self.max_tokens = max_tokens
        raw = [extract_features(c.waveform, feature_cfg) for c in clips]
        # Normaliser is fitted by the caller on TRAIN features only and
        # passed in for val/test; fitting here would leak split statistics.
        self.normaliser = normaliser or FeatureNormaliser.fit(raw)
        self.features = [self.normaliser(f) for f in raw]

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict:
        clip = self.clips[idx]
        tokens = self.tokeniser.encode(clip.notes, max_tokens=self.max_tokens)
        return {
            "clip_id": clip.clip_id,
            "features": self.features[idx],
            "tokens": torch.tensor(tokens, dtype=torch.long),
            "notes": clip.notes,
        }


def collate(batch: list[dict]) -> dict:
    """Pad features with 0 (post-normalisation mean) and tokens with PAD."""
    max_t = max(b["features"].shape[0] for b in batch)
    feat_dim = batch[0]["features"].shape[1]
    features = torch.zeros(len(batch), max_t, feat_dim)
    feature_mask = torch.zeros(len(batch), max_t, dtype=torch.bool)  # True = pad
    for i, b in enumerate(batch):
        t = b["features"].shape[0]
        features[i, :t] = b["features"]
        feature_mask[i, t:] = True
    max_len = max(b["tokens"].shape[0] for b in batch)
    tokens = torch.zeros(len(batch), max_len, dtype=torch.long)  # PAD=0
    for i, b in enumerate(batch):
        tokens[i, : b["tokens"].shape[0]] = b["tokens"]
    return {
        "clip_ids": [b["clip_id"] for b in batch],
        "features": features,
        "feature_mask": feature_mask,
        "tokens": tokens,
        "notes": [b["notes"] for b in batch],
    }


def label_fraction_subset(clips: list[Clip], fraction: float, seed: int = 42) -> list[Clip]:
    """Deterministic labelled subset for the 100%/25%/10% ablation arms.

    Subsetting is by whole performance (all clips of a performance stay
    together) and uses a fixed seed so the SSL and non-SSL arms at a
    given fraction see exactly the same labelled data.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1.0:
        return list(clips)
    performances = sorted({c.performance_id for c in clips})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(performances))
    keep_n = max(1, int(round(len(performances) * fraction)))
    keep = {performances[i] for i in order[:keep_n]}
    return [c for c in clips if c.performance_id in keep]
