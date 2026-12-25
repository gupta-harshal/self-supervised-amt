"""Note-level evaluation with mir_eval + frame-level F1 + MIDI export.

Protocol (matching the baselines): mir_eval
``transcription.precision_recall_f1_overlap`` with 50 ms onset
tolerance and 50-cent pitch tolerance. Two variants are reported:
onset-only F1 (offset_ratio=None) and onset+offset F1 (mir_eval
defaults: offset within max(20% of reference duration, 50 ms)).
Pitches are converted MIDI -> Hz because mir_eval expects Hz — passing
MIDI numbers is a classic silent bug.

Frame F1 is computed on a piano-roll at 20 ms hop over pitches 21..108
(frame active if a note covers the frame centre), micro-averaged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from amt.tokenisation import NoteEvent


def _to_mir_eval(notes: list[NoteEvent]):
    intervals = np.array([[n.onset, max(n.offset, n.onset + 1e-4)] for n in notes], dtype=float) \
        if notes else np.zeros((0, 2))
    pitches_hz = np.array([440.0 * 2.0 ** ((n.pitch - 69) / 12.0) for n in notes], dtype=float)
    return intervals, pitches_hz


def _prf(ref: list[NoteEvent], est: list[NoteEvent], offset_ratio) -> tuple[float, float, float]:
    import mir_eval

    if not ref and not est:
        return 1.0, 1.0, 1.0
    if not ref or not est:
        return 0.0, 0.0, 0.0
    ref_i, ref_p = _to_mir_eval(ref)
    est_i, est_p = _to_mir_eval(est)
    precision, recall, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_i, ref_p, est_i, est_p,
        onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=offset_ratio,
    )
    return float(precision), float(recall), float(f1)


def frame_f1(ref: list[NoteEvent], est: list[NoteEvent],
             clip_seconds: float = 4.0, hop: float = 0.02) -> float:
    n_frames = int(round(clip_seconds / hop))
    def roll(notes: list[NoteEvent]) -> np.ndarray:
        grid = np.zeros((n_frames, 88), dtype=bool)
        for n in notes:
            if not 21 <= n.pitch <= 108:
                continue
            start = int(np.floor(n.onset / hop))
            end = int(np.ceil(n.offset / hop))
            grid[max(0, start):min(n_frames, end), n.pitch - 21] = True
        return grid

    r, e = roll(ref), roll(est)
    tp = int((r & e).sum())
    fp = int((~r & e).sum())
    fn = int((r & ~e).sum())
    if tp == 0:
        return 1.0 if fp == 0 and fn == 0 else 0.0
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return float(2 * precision * recall / (precision + recall))


def evaluate_notes(ref: list[NoteEvent], est: list[NoteEvent],
                   clip_seconds: float = 4.0) -> dict[str, float]:
    p, r, f1 = _prf(ref, est, offset_ratio=None)
    p_off, r_off, f1_off = _prf(ref, est, offset_ratio=0.2)
    return {
        "note_precision": p, "note_recall": r, "note_f1": f1,
        "note_with_offset_precision": p_off,
        "note_with_offset_recall": r_off,
        "note_with_offset_f1": f1_off,
        "frame_f1": frame_f1(ref, est, clip_seconds),
        "n_reference_notes": len(ref),
        "n_estimated_notes": len(est),
    }


def aggregate_metrics(per_clip: list[dict]) -> dict[str, float]:
    """Macro-average over clips (stated explicitly wherever reported)."""
    if not per_clip:
        return {}
    keys = [k for k in per_clip[0] if not k.startswith("n_")]
    out = {k: float(np.mean([m[k] for m in per_clip])) for k in keys}
    out["n_clips"] = len(per_clip)
    out["n_reference_notes"] = int(sum(m["n_reference_notes"] for m in per_clip))
    out["n_estimated_notes"] = int(sum(m["n_estimated_notes"] for m in per_clip))
    out["averaging"] = "macro over clips"
    return out


def write_midi(notes: list[NoteEvent], path: str | Path) -> Path:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0, name="piano")
    for n in notes:
        instrument.notes.append(pretty_midi.Note(
            velocity=int(np.clip(n.velocity, 1, 127)), pitch=int(n.pitch),
            start=float(n.onset), end=float(max(n.offset, n.onset + 0.02)),
        ))
    pm.instruments.append(instrument)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
    return path
