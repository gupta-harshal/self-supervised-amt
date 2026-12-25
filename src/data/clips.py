"""Fixed-length clip cutting with deterministic IDs.

Boundary rule (documented for the viva): a note belongs to the clip in
which its *onset* falls. Its offset is clipped to the clip end, so a
note ringing over the boundary is represented with a truncated duration
rather than duplicated into the next clip (duplication would create a
false onset). Notes already sounding at the clip start are not included
(no tie-section, unlike MT3) — a known limitation, listed in
docs/viva-notes.md; with 4 s clips it affects only clip-initial frames.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amt.tokenisation import NoteEvent


@dataclass
class Clip:
    clip_id: str
    performance_id: str
    split: str
    waveform: np.ndarray
    notes: list[NoteEvent]  # times relative to clip start


def make_clips(
    performance_id: str,
    split: str,
    waveform: np.ndarray,
    notes: list[NoteEvent],
    sample_rate: int = 16000,
    clip_seconds: float = 4.0,
    hop_seconds: float | None = None,
) -> list[Clip]:
    """Cut one performance into clips. Deterministic IDs: ``<perf>#<index>``."""
    hop = hop_seconds if hop_seconds is not None else clip_seconds
    clip_samples = int(round(clip_seconds * sample_rate))
    duration = len(waveform) / sample_rate
    clips: list[Clip] = []
    start, index = 0.0, 0
    while start + clip_seconds <= duration + 1e-9:
        end = start + clip_seconds
        clip_notes = [
            NoteEvent(n.pitch, n.onset - start, min(n.offset, end) - start, n.velocity)
            for n in notes
            if start <= n.onset < end and min(n.offset, end) - n.onset >= 0.02
        ]
        s0 = int(round(start * sample_rate))
        clips.append(Clip(
            clip_id=f"{performance_id}#{index:04d}",
            performance_id=performance_id,
            split=split,
            waveform=waveform[s0 : s0 + clip_samples].copy(),
            notes=clip_notes,
        ))
        start += hop
        index += 1
    return clips
