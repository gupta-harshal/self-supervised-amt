"""MAESTRO v3 metadata and file-pairing helpers.

The loader is intentionally metadata-first: a checkout may contain the CSV
without the large audio archive, and missing files are reported explicitly so
the caller can choose the synthetic development fixture.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from amt.tokenisation import NoteEvent


@dataclass(frozen=True)
class MaestroEntry:
    split: str
    midi_path: Path
    audio_path: Path
    duration: float
    composer: str = ""
    title: str = ""
    year: int | None = None


def load_maestro_metadata(csv_path: str | Path) -> list[MaestroEntry]:
    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = csv.DictReader(fh)
        required = {"split", "midi_filename", "audio_filename"}
        missing = required - set(rows.fieldnames or [])
        if missing:
            raise ValueError(f"MAESTRO metadata missing columns: {sorted(missing)}")
        result = []
        for row in rows:
            result.append(MaestroEntry(
                split=row["split"],
                midi_path=Path(row["midi_filename"]),
                audio_path=Path(row["audio_filename"]),
                duration=float(row.get("duration") or 0.0),
                composer=row.get("canonical_composer", ""),
                title=row.get("canonical_title", ""),
                year=int(row["year"]) if row.get("year") else None,
            ))
    return result


def pair_entries(root: str | Path, entries: list[MaestroEntry]):
    root = Path(root)
    present, missing = [], []
    for entry in entries:
        midi = root / entry.midi_path
        audio = root / entry.audio_path
        (present if midi.exists() and audio.exists() else missing).append(entry)
    return present, missing


def load_midi_notes(path: str | Path) -> list[NoteEvent]:
    try:
        import pretty_midi
    except ImportError as exc:  # pragma: no cover - dependency is project-required
        raise RuntimeError("pretty_midi is required to read MAESTRO MIDI files") from exc
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = [
        NoteEvent(note.pitch, float(note.start), float(note.end), int(note.velocity))
        for instrument in midi.instruments for note in instrument.notes
    ]
    return sorted(notes, key=lambda n: (n.onset, n.pitch))


def load_audio(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("soundfile is required to read MAESTRO audio files") from exc
    wave, source_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if source_rate != sample_rate:
        from scipy.signal import resample_poly
        import math
        divisor = math.gcd(int(source_rate), int(sample_rate))
        wave = resample_poly(wave, sample_rate // divisor, source_rate // divisor).astype(np.float32)
    return np.asarray(wave, dtype=np.float32)
