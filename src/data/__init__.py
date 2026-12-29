"""Data loading, clipping, and small deterministic development fixtures."""

from amt.data.clips import AudioClip, make_clips
from amt.data.dataset import ClipDataset, collate, label_fraction_subset
from amt.data.maestro import MaestroEntry, load_maestro_metadata, load_midi_notes, pair_entries
from amt.data.synthetic import synthetic_clips


def load_splits(cfg, root):
    """Use only the requested source. Never substitute synthetic data."""
    from pathlib import Path
    from amt.data.maestro import load_audio

    data = cfg["data"]
    rate = cfg["features"]["sample_rate"]
    seconds = data["clip_seconds"]
    if seconds != cfg["tokenisation"]["clip_seconds"]:
        raise ValueError("Data and tokenisation clip lengths must match")
    if data["source"] == "synthetic":
        if rate != 16000:
            raise ValueError("Synthetic fixtures require 16 kHz")
        return synthetic_clips(**data["synthetic"], seed=cfg["seed"], clip_seconds=seconds)
    if data["source"] != "maestro":
        raise ValueError("Expected maestro or synthetic")
    folder = Path(root) / data["maestro_root"]
    entries = load_maestro_metadata(folder / "maestro-v3.0.0.csv")
    if "selected_audio" in data:
        selected_names = set(data["selected_audio"])
        entries = [e for e in entries if e.audio_path.as_posix() in selected_names]
        if len(entries) != len(selected_names) or {e.audio_path.as_posix() for e in entries} != selected_names:
            raise ValueError("Saved MAESTRO subset no longer matches the CSV")
        total = (folder / "maestro-v3.0.0.csv").stat().st_size
        total += sum((folder / p).stat().st_size for e in entries for p in (e.audio_path, e.midi_path))
        if total > 9_000_000_000 or total != data["selected_bytes"]:
            raise ValueError("MAESTRO subset size changed or exceeds budget")
    splits = {"train": [], "validation": [], "test": []}
    seen = set()
    limit = data.get("performances_per_split")
    for split in splits:
        selected = [e for e in entries if e.split == split][:limit]
        if not selected:
            raise ValueError(f"No performances for {split}")
        _, missing = pair_entries(folder, selected)
        if missing:
            raise FileNotFoundError(f"Missing audio or MIDI for {missing[0].audio_path}")
        for entry in selected:
            if entry.audio_path in seen or entry.midi_path in seen:
                raise ValueError("Duplicate performance in MAESTRO metadata")
            seen.update((entry.audio_path, entry.midi_path))
            splits[split].extend(make_clips(
                str(entry.audio_path), split, load_audio(folder / entry.audio_path, rate,
                                                       max_seconds=data.get("excerpt_seconds")),
                load_midi_notes(folder / entry.midi_path), seconds, rate))
    return splits

__all__ = [
    "AudioClip", "ClipDataset", "MaestroEntry", "collate", "label_fraction_subset",
    "load_maestro_metadata", "load_midi_notes", "make_clips", "pair_entries",
    "synthetic_clips",
]
