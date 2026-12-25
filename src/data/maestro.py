"""MAESTRO v3.0.0 metadata, audio and MIDI loading.

The official train/validation/test split in the metadata CSV is used
unchanged. MAESTRO's splits already guarantee the same composition does
not appear in multiple subsets; we additionally never re-split
recordings ourselves, so there is no train/test leakage path.

MIDI parsing uses pretty_midi (note objects with start/end/velocity
directly, no manual note-on/off pairing bugs). Audio uses soundfile +
scipy polyphase resampling to 16 kHz mono.

Note on obtaining data: MAESTRO v3 audio is ~120 GB with no official
small audio subset (only full zip, 56 MB MIDI-only zip, and metadata).
This loader works unchanged on a locally-carved slice: point it at a
directory containing maestro-v3.0.0.csv plus the referenced wav/midi
files for whichever performances are present; missing files are
reported, not silently skipped.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from amt.tokenisation import NoteEvent

VALID_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class MaestroEntry:
    canonical_composer: str
    canonical_title: str
    split: str
    year: int
    midi_filename: str
    audio_filename: str
    duration: float

    @property
    def performance_id(self) -> str:
        return Path(self.audio_filename).stem


def load_maestro_metadata(csv_path: str | Path) -> list[MaestroEntry]:
    entries: list[MaestroEntry] = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            split = row["split"].strip()
            if split not in VALID_SPLITS:
                raise ValueError(f"unknown MAESTRO split {split!r}")
            entries.append(MaestroEntry(
                canonical_composer=row["canonical_composer"],
                canonical_title=row["canonical_title"],
                split=split,
                year=int(row["year"]),
                midi_filename=row["midi_filename"],
                audio_filename=row["audio_filename"],
                duration=float(row["duration"]),
            ))
    return entries


def load_midi_notes(midi_path: str | Path) -> list[NoteEvent]:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes = [
        NoteEvent(int(n.pitch), float(n.start), float(n.end), int(n.velocity))
        for instrument in pm.instruments
        for n in instrument.notes
    ]
    return sorted(notes, key=lambda n: (n.onset, n.pitch))


def load_waveform(audio_path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Load audio as mono float32 at target_sr."""
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd

    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        mono = resample_poly(mono, target_sr // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def pair_entries(
    root: str | Path, entries: list[MaestroEntry]
) -> tuple[list[MaestroEntry], list[str]]:
    """Split entries into (present, missing-file descriptions) under root."""
    root = Path(root)
    present, missing = [], []
    for e in entries:
        audio_ok = (root / e.audio_filename).exists()
        midi_ok = (root / e.midi_filename).exists()
        if audio_ok and midi_ok:
            present.append(e)
        else:
            missing.append(
                f"{e.performance_id}: audio={'ok' if audio_ok else 'MISSING'} "
                f"midi={'ok' if midi_ok else 'MISSING'}"
            )
    return present, missing
