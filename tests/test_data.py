import csv

import numpy as np
import pytest
import torch

from amt.data.clips import make_clips
from amt.data.dataset import ClipDataset, collate, label_fraction_subset
from amt.data.maestro import load_maestro_metadata, load_midi_notes, pair_entries
from amt.data.synthetic import synthetic_clips
from amt.features import FeatureConfig
from amt.tokenisation import NoteEvent, NoteTokeniser


def test_clip_boundary_rule():
    wave = np.zeros(16000 * 8, dtype=np.float32)
    notes = [
        NoteEvent(60, 3.9, 5.0, 80),   # onset in clip 0, rings over boundary
        NoteEvent(62, 4.0, 4.5, 80),   # onset exactly at clip 1 start
        NoteEvent(64, 1.0, 1.01, 80),  # too short after clipping (<20 ms)
    ]
    clips = make_clips("perf", "train", wave, notes, clip_seconds=4.0)
    assert [c.clip_id for c in clips] == ["perf#0000", "perf#0001"]
    assert [(n.pitch, round(n.onset, 2), round(n.offset, 2)) for n in clips[0].notes] == [(60, 3.9, 4.0)]
    assert [n.pitch for n in clips[1].notes] == [62]


def test_synthetic_splits_are_performance_disjoint():
    data = synthetic_clips(6, 3, 3, seed=1)
    perfs = {split: {c.performance_id for c in clips} for split, clips in data.items()}
    assert perfs["train"].isdisjoint(perfs["validation"])
    assert perfs["train"].isdisjoint(perfs["test"])
    all_clips = [clip for split in data.values() for clip in split]
    assert len({tuple(c.notes) for c in all_clips}) == len(all_clips)
    assert len({c.waveform.tobytes() for c in all_clips}) == len(all_clips)
    for clips in data.values():
        for clip in clips:
            assert clip.waveform.shape[0] == 64000
            assert len(clip.notes) >= 8  # polyphonic, not a single line
            assert max(n.pitch for n in clip.notes) - min(n.pitch for n in clip.notes) >= 12


def test_synthetic_is_deterministic():
    a = synthetic_clips(2, 1, 1, seed=7)["train"][0]
    b = synthetic_clips(2, 1, 1, seed=7)["train"][0]
    assert np.array_equal(a.waveform, b.waveform)
    assert a.notes == b.notes


def test_maestro_metadata_preserves_official_split(tmp_path):
    path = tmp_path / "maestro-v3.0.0.csv"
    rows = [
        ["canonical_composer", "canonical_title", "split", "year", "midi_filename", "audio_filename", "duration"],
        ["Bach", "Fugue", "train", "2018", "2018/a.midi", "2018/a.wav", "123.4"],
        ["Chopin", "Etude", "test", "2019", "2019/b.midi", "2019/b.wav", "98.0"],
    ]
    with open(path, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    entries = load_maestro_metadata(path)
    assert [e.split for e in entries] == ["train", "test"]
    present, missing = pair_entries(tmp_path, entries)
    assert present == [] and len(missing) == 2  # reported, not silently skipped


def test_midi_round_trip(tmp_path):
    import pretty_midi

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes.append(pretty_midi.Note(velocity=90, pitch=60, start=0.1, end=0.6))
    inst.notes.append(pretty_midi.Note(velocity=70, pitch=64, start=0.1, end=0.9))
    pm.instruments.append(inst)
    path = tmp_path / "x.mid"
    pm.write(str(path))
    notes = load_midi_notes(path)
    assert [(n.pitch, n.velocity) for n in notes] == [(60, 90), (64, 70)]
    assert notes[0].onset == pytest.approx(0.1, abs=0.01)


def test_dataset_and_collate_shapes():
    clips = synthetic_clips(3, 1, 1, seed=3)["train"]
    ds = ClipDataset(clips, FeatureConfig(), NoteTokeniser(), max_tokens=256)
    batch = collate([ds[0], ds[1]])
    assert batch["features"].shape[0] == 2
    assert batch["features"].shape[2] == 129
    assert batch["tokens"].shape[0] == 2
    assert (batch["tokens"][:, 0] == 1).all()  # BOS


def test_label_fraction_subset_is_deterministic_and_performance_level():
    clips = synthetic_clips(20, 1, 1, seed=5)["train"]
    quarter = label_fraction_subset(clips, 0.25, seed=42)
    assert len({c.performance_id for c in quarter}) == 5
    assert quarter == label_fraction_subset(clips, 0.25, seed=42)
    assert len(label_fraction_subset(clips, 1.0)) == len(clips)
