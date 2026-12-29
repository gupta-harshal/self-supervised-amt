"""Shared audio clip representation and deterministic clip cutting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amt.tokenisation import NoteEvent


@dataclass(frozen=True)
class AudioClip:
    clip_id: str
    performance_id: str
    split: str
    waveform: np.ndarray
    notes: list[NoteEvent]


def make_clips(
    performance_id: str,
    split: str,
    waveform: np.ndarray,
    notes: list[NoteEvent],
    clip_seconds: float = 4.0,
    sample_rate: int = 16000,
) -> list[AudioClip]:
    """Cut a performance into fixed windows, retaining notes by onset.

    Notes that cross a boundary are clipped to the window. A note is included
    in the window where its onset occurs, which prevents duplicates and keeps
    the split deterministic.
    """
    wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if clip_seconds <= 0 or sample_rate <= 0:
        raise ValueError("clip_seconds and sample_rate must be positive")
    samples = int(round(clip_seconds * sample_rate))
    duration = len(wave) / sample_rate
    n_clips = max(1, int(np.ceil(duration / clip_seconds)))
    result: list[AudioClip] = []
    for index in range(n_clips):
        start = index * clip_seconds
        end = start + clip_seconds
        segment = np.zeros(samples, dtype=np.float32)
        raw = wave[index * samples : (index + 1) * samples]
        segment[: len(raw)] = raw
        local_notes: list[NoteEvent] = []
        for note in notes:
            if start <= note.onset < end:
                onset = note.onset - start
                offset = min(note.offset, end) - start
                if offset - onset >= 0.02:
                    local_notes.append(NoteEvent(note.pitch, onset, offset, note.velocity))
        result.append(AudioClip(f"{performance_id}#{index:04d}", performance_id, split, segment, local_notes))
    return result
