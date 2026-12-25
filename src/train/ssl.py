"""Self-supervised masked-span feature prediction.

Pretext task: mask contiguous spans of feature frames (~30% of frames,
5-frame = 100 ms spans) and regress the original (normalised) log-mel +
envelope features at masked positions with MSE. Span masking (rather
than independent frames) prevents trivial interpolation from immediate
neighbours and forces the encoder to model note onsets/sustains over
musically meaningful time scales — the same family as masked acoustic
modelling (Mockingjay) and masked spectrogram modelling, adapted to a
frame sequence. Known design risk, stated plainly: reconstructing
continuous features can reward timbre/recording cues; the reduced-label
ablation is exactly the experiment that tests whether the learned
representation nevertheless helps transcription.

Only the encoder transfers to fine-tuning; the regression head is
discarded (documented head, excluded from the encoder state dict).
"""
from __future__ import annotations

import torch
from torch import nn

from amt.models import Seq2SeqAMT


def span_mask(
    batch: int, length: int, mask_ratio: float = 0.30, span: int = 5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Bool (B,T) mask, True = masked. Contiguous spans, ~mask_ratio coverage."""
    mask = torch.zeros(batch, length, dtype=torch.bool)
    target = int(round(length * mask_ratio))
    for b in range(batch):
        covered = 0
        attempts = 0
        while covered < target and attempts < length * 4:
            start = int(torch.randint(0, max(1, length - span + 1), (1,), generator=generator))
            new = ~mask[b, start : start + span]
            covered += int(new.sum())
            mask[b, start : start + span] = True
            attempts += 1
    return mask


class MaskedFeatureModel(nn.Module):
    """Seq2SeqAMT encoder + linear feature-regression head (SSL only)."""

    def __init__(self, model: Seq2SeqAMT, feature_dim: int = 129) -> None:
        super().__init__()
        self.model = model
        self.regression_head = nn.Linear(model.d_model, feature_dim)

    def forward(self, features, feature_mask=None, masked_positions=None):
        memory = self.model.encode(features, feature_mask, masked_positions)
        return self.regression_head(memory)

    def loss(self, features, feature_mask=None, mask_ratio=0.30, span=5, generator=None):
        masked = span_mask(features.shape[0], features.shape[1], mask_ratio, span, generator)
        if feature_mask is not None:
            masked &= ~feature_mask
        predicted = self.forward(features, feature_mask, masked)
        if masked.sum() == 0:
            return predicted.sum() * 0.0, masked
        return ((predicted - features) ** 2)[masked].mean(), masked
