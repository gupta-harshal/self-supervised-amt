"""Supervised temporal piano-roll baseline for local 16 kHz audio."""
import numpy as np
import torch
from torch import nn
from scipy.ndimage import median_filter

from amt.tokenisation import NoteEvent

LOW = 24
KEYS = 84
RATE = 16000
HOP = 320


def spectrum(wave):
    """Sample a Hann spectrum at quarter-tone intervals; 50 frames/sec."""
    x = torch.as_tensor(wave, dtype=torch.float32)
    power = torch.stft(x, 4096, hop_length=HOP, win_length=2048,
                       window=torch.hann_window(2048), pad_mode="constant",
                       return_complex=True).abs().T
    midi = LOW + torch.arange(2 * KEYS) / 2
    bins = 440 * 2 ** ((midi - 69) / 12) * 4096 / RATE
    left = bins.long()
    mag = torch.lerp(power[:, left], power[:, left + 1], bins - left)
    return torch.log1p(100 * mag / mag.amax().clamp_min(1e-6))[:(len(x)+HOP-1)//HOP]


class RollNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(KEYS * 2, 192, 3, padding=1), nn.BatchNorm1d(192), nn.ReLU(),
            nn.Conv1d(192, 192, 3, padding=1), nn.BatchNorm1d(192), nn.ReLU(),
        )
        self.head = nn.Conv1d(192, KEYS, 1)

    def forward(self, x):
        return self.head(self.encoder(x.transpose(1, 2))).transpose(1, 2)


def decode_roll(prob, threshold, duration):
    """Join adjacent active frames; reject isolated spikes and clip the tail."""
    active = median_filter(prob, size=(3, 1), mode="nearest") >= threshold
    delta = np.diff(np.pad(active.astype(np.int8), ((1, 1), (0, 0))), axis=0)
    notes = []
    for key in range(KEYS):
        for start, stop in zip(np.flatnonzero(delta[:, key] == 1),
                               np.flatnonzero(delta[:, key] == -1)):
            onset, offset = start / 50, min(stop / 50, duration)
            if stop - start >= 3 and offset - onset >= 0.02:
                notes.append(NoteEvent(LOW + key, onset, offset, 80))
    return sorted(notes, key=lambda n: (n.onset, n.pitch))


@torch.inference_mode()
def predict_roll(state, wave):
    model = RollNet()
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    peak = float(np.max(np.abs(wave), initial=0))
    if not peak:
        return []
    # Overlap neighbouring windows; keep only central predictions.
    scores = []
    for start in range(0, len(wave), 64000):
        left = max(0, start - 3200)
        x = spectrum(wave[left:start + 67200])
        skip = (start - left) // HOP
        scores.append(model(x[None])[0, skip:skip + 200].sigmoid().numpy())
    return decode_roll(np.concatenate(scores), state["threshold"], len(wave) / RATE)
