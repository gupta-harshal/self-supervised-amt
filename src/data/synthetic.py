"""Small deterministic polyphonic audio fixtures for development and CI."""
from __future__ import annotations

import numpy as np

from amt.data.clips import AudioClip
from amt.tokenisation import NoteEvent


def _performance(index: int, split: str, seed: int, clip_seconds: float) -> AudioClip:
    rng = np.random.default_rng(seed + index * 7919)
    sample_rate = 16000
    n_samples = int(round(clip_seconds * sample_rate))
    notes: list[NoteEvent] = []
    wave = np.zeros(n_samples, dtype=np.float32)
    # Vary voicings across performances, not just background noise.
    for slot, onset in enumerate(np.arange(0.20, clip_seconds - 0.35, 0.55)):
        root = 48 + ((index * 5 + slot * 7 + int(rng.integers(5))) % 25)
        for voice, pitch in enumerate((root, root + 4, root + 7)):
            duration = float(min(0.42 + 0.03 * ((slot + voice) % 3), clip_seconds - onset))
            velocity = int(55 + ((index + slot * 11 + voice * 17) % 65))
            notes.append(NoteEvent(pitch, float(onset), float(onset + duration), velocity))
            start = int(onset * sample_rate)
            stop = min(n_samples, int((onset + duration) * sample_rate))
            t = np.arange(max(0, stop - start), dtype=np.float32) / sample_rate
            frequency = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
            envelope = np.minimum(1.0, t / 0.015) * np.exp(-1.4 * t)
            wave[start:stop] += (velocity / 127.0) * envelope * (
                np.sin(2 * np.pi * frequency * t) + 0.25 * np.sin(4 * np.pi * frequency * t)
            )
    wave += rng.normal(0.0, 0.002, n_samples).astype(np.float32)
    peak = np.max(np.abs(wave))
    if peak > 0.95:
        wave *= 0.95 / peak
    return AudioClip(f"synthetic-{split}-{index:04d}", f"synthetic-{split}-{index:04d}", split, wave, notes)


def synthetic_clips(
    train_performances: int = 48,
    val_performances: int = 12,
    test_performances: int = 12,
    seed: int = 42,
    clip_seconds: float = 4.0,
) -> dict[str, list[AudioClip]]:
    counts = {"train": train_performances, "validation": val_performances, "test": test_performances}
    result = {}
    start = 0
    for split, count in counts.items():
        result[split] = [_performance(start + i, split, seed, clip_seconds) for i in range(count)]
        start += count
    return result
