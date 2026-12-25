"""Deterministic SYNTHETIC polyphonic piano-like data — pipeline validation only.

MAESTRO audio (~120 GB, no official small subset) is not available in
this environment, so end-to-end runs use this generator: chord
progressions + melody rendered as harmonic tones with exponential
(pedal-ish) decay. Every result produced from this data is labelled
``synthetic`` in its run record and must never be reported as a MAESTRO
result. Its purpose is to prove the pipeline (features -> tokens ->
model -> decode -> mir_eval) and to sanity-check the SSL comparison
mechanics at small scale.

Split discipline mirrors MAESTRO: whole generated "performances" are
assigned to train/val/test, never clips from the same performance
across splits.
"""
from __future__ import annotations

import numpy as np

from amt.data.clips import Clip, make_clips
from amt.tokenisation import NoteEvent

# I–V–vi–IV in several keys: (root pitch class offsets of triads)
_PROGRESSION = [(0, 4, 7), (7, 11, 14), (9, 12, 16), (5, 9, 12)]


def generate_performance(rng: np.random.Generator, seconds: float = 8.0) -> list[NoteEvent]:
    key_root = int(rng.integers(0, 12))  # pitch class of tonic
    base = 48 + key_root  # around C3..B3 for chords
    notes: list[NoteEvent] = []
    t = 0.0
    bar = 0
    while t < seconds - 0.5:
        triad = _PROGRESSION[bar % len(_PROGRESSION)]
        chord_len = float(rng.choice([1.0, 1.0, 2.0]))
        for interval in triad:
            pitch = base + interval
            notes.append(NoteEvent(pitch, t, min(seconds, t + chord_len * float(rng.uniform(0.9, 1.3))),
                                   int(rng.integers(45, 85))))
            if rng.random() < 0.5:  # octave doubling, a classic AMT confuser
                notes.append(NoteEvent(pitch + 12, t, min(seconds, t + chord_len),
                                       int(rng.integers(35, 70))))
        # Melody: stepwise-ish line above the chord
        melody_pitch = base + 24 + int(rng.choice(triad))
        mt = t
        while mt < min(seconds, t + chord_len):
            step = float(rng.choice([0.25, 0.5, 0.5]))
            melody_pitch = int(np.clip(melody_pitch + rng.choice([-2, -1, 0, 1, 2, 4]), 60, 96))
            notes.append(NoteEvent(melody_pitch, mt, min(seconds, mt + step * float(rng.uniform(0.8, 1.6))),
                                   int(rng.integers(60, 115))))
            mt += step
        t += chord_len
        bar += 1
    return sorted(notes, key=lambda n: (n.onset, n.pitch))


def render(notes: list[NoteEvent], seconds: float, sample_rate: int = 16000,
           rng: np.random.Generator | None = None) -> np.ndarray:
    """Harmonic-tone rendering with exponential decay (pedal-ish tail)."""
    n = int(seconds * sample_rate)
    wave = np.zeros(n, dtype=np.float64)
    for note in notes:
        freq = 440.0 * 2.0 ** ((note.pitch - 69) / 12.0)
        start = int(note.onset * sample_rate)
        # ring past offset: decay tail up to 1.5 s beyond the key release
        end = min(n, int((note.offset + 1.5) * sample_rate))
        if end <= start:
            continue
        t = np.arange(end - start) / sample_rate
        amp = (note.velocity / 127.0) * 0.22
        tone = np.zeros_like(t)
        for harmonic, weight in ((1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10), (5, 0.05)):
            if freq * harmonic < sample_rate / 2:
                tone += weight * np.sin(2 * np.pi * freq * harmonic * t)
        # fast attack, decay faster after offset
        attack = np.minimum(1.0, t / 0.005)
        decay = np.exp(-t / 1.2)
        release_at = max(0.0, note.offset - note.onset)
        decay = np.where(t > release_at, decay * np.exp(-(t - release_at) / 0.25), decay)
        wave[start:end] += amp * attack * decay * tone
    if rng is not None:
        wave += rng.standard_normal(n) * 0.0015  # faint room noise
    peak = np.max(np.abs(wave)) or 1.0
    return (wave / max(peak, 1.0) * 0.9).astype(np.float32)


def synthetic_clips(
    n_train: int = 48, n_val: int = 12, n_test: int = 12,
    seed: int = 42, clip_seconds: float = 4.0, sample_rate: int = 16000,
) -> dict[str, list[Clip]]:
    """One 4 s clip per generated performance (performance-level splits)."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[Clip]] = {}
    for split, count in (("train", n_train), ("validation", n_val), ("test", n_test)):
        clips: list[Clip] = []
        for i in range(count):
            notes = generate_performance(rng, seconds=clip_seconds)
            wave = render(notes, clip_seconds, sample_rate, rng)
            perf_id = f"synthetic-{split}-{i:03d}"
            clips.extend(make_clips(perf_id, split, wave, notes, sample_rate, clip_seconds))
        out[split] = clips
    return out
