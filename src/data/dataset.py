"""PyTorch dataset and collation for fixed-window AMT examples."""
from __future__ import annotations

import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from amt.data.clips import AudioClip
from amt.features import FeatureConfig, FeatureNormaliser, extract_features
from amt.tokenisation import NoteTokeniser


class ClipDataset(Dataset):
    def __init__(self, clips, feature_cfg=None, tokeniser=None, normaliser=None, max_tokens=512):
        self.clips = list(clips)
        self.feature_cfg = feature_cfg or FeatureConfig()
        self.tokeniser = tokeniser or NoteTokeniser()
        self.max_tokens = max_tokens
        raw = [extract_features(c.waveform, self.feature_cfg) for c in self.clips]
        self.normaliser = normaliser or FeatureNormaliser.fit(raw)
        self._features = [self.normaliser(x) for x in raw]

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        clip = self.clips[index]
        return {
            "features": self._features[index],
            "tokens": torch.tensor(self.tokeniser.encode(clip.notes, self.max_tokens), dtype=torch.long),
            "notes": clip.notes,
            "clip_id": clip.clip_id,
        }


def collate(items):
    features = pad_sequence([x["features"] for x in items], batch_first=True)
    feature_lengths = torch.tensor([x["features"].shape[0] for x in items])
    feature_mask = torch.arange(features.shape[1]).unsqueeze(0) >= feature_lengths.unsqueeze(1)
    tokens = pad_sequence([x["tokens"] for x in items], batch_first=True, padding_value=0)
    return {
        "features": features, "feature_mask": feature_mask, "tokens": tokens,
        "notes": [x["notes"] for x in items], "clip_ids": [x["clip_id"] for x in items],
    }


def label_fraction_subset(clips, fraction: float, seed: int = 42):
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    grouped: dict[str, list[AudioClip]] = {}
    for clip in clips:
        grouped.setdefault(clip.performance_id, []).append(clip)
    ids = list(grouped)
    random.Random(seed).shuffle(ids)
    count = max(1, int(round(len(ids) * fraction)))
    selected = set(ids[:count])
    return [clip for clip in clips if clip.performance_id in selected]
