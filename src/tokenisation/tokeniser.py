"""Note-event tokenisation for the seq2seq decoder.

Design (defensible choices, contrasted with MT3 in docs/viva-notes.md):
each note is a fixed 4-token group ``[pitch, onset, duration, velocity]``,
notes sorted deterministically by (onset, pitch). MT3 instead uses a
stateful time/on-off/pitch stream with 10 ms absolute-time tokens and no
velocity; for solo piano with MAESTRO velocities available, explicit
duration+velocity tokens make decoding and error analysis simpler and
keep every note self-contained (one bad token damages one note, not the
state of all following notes).

Vocabulary layout (non-overlapping ranges, reserved specials first):
    PAD=0, BOS=1, EOS=2,
    pitch:    88 values (MIDI 21..108, the piano range)
    onset:    clip_seconds / time_bin values (4.0/0.02 = 200)
    duration: same count as onset (durations capped at clip length)
    velocity: 16 bins of width 8 over MIDI velocity 0..127

Time bins are 20 ms, so onset/duration quantisation error is at most
10 ms — comfortably inside mir_eval's 50 ms onset tolerance, i.e. the
token resolution can never by itself cause a missed match.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NoteEvent:
    pitch: int          # MIDI note number
    onset: float        # seconds, relative to clip start
    offset: float       # seconds, relative to clip start
    velocity: int = 64  # MIDI velocity 0..127

    @property
    def duration(self) -> float:
        return max(0.0, self.offset - self.onset)


class NoteTokeniser:
    PAD, BOS, EOS = 0, 1, 2

    def __init__(
        self,
        pitch_min: int = 21,
        pitch_max: int = 108,
        time_bin_seconds: float = 0.02,
        clip_seconds: float = 4.0,
        velocity_bins: int = 16,
    ) -> None:
        if pitch_max < pitch_min:
            raise ValueError("pitch_max < pitch_min")
        self.pitch_min, self.pitch_max = pitch_min, pitch_max
        self.time_bin = float(time_bin_seconds)
        self.clip_seconds = float(clip_seconds)
        self.velocity_bins = int(velocity_bins)
        self.n_pitch = pitch_max - pitch_min + 1
        self.n_time = int(round(clip_seconds / time_bin_seconds))
        # Range starts
        self.pitch_start = 3
        self.onset_start = self.pitch_start + self.n_pitch
        self.duration_start = self.onset_start + self.n_time
        self.velocity_start = self.duration_start + self.n_time
        self.vocab_size = self.velocity_start + self.velocity_bins

    # -- helpers ---------------------------------------------------------
    def _time_bin(self, seconds: float) -> int:
        return min(self.n_time - 1, max(0, int(round(seconds / self.time_bin))))

    def token_type(self, token: int) -> str:
        if token in (self.PAD, self.BOS, self.EOS):
            return {self.PAD: "pad", self.BOS: "bos", self.EOS: "eos"}[token]
        if self.pitch_start <= token < self.onset_start:
            return "pitch"
        if self.onset_start <= token < self.duration_start:
            return "onset"
        if self.duration_start <= token < self.velocity_start:
            return "duration"
        if self.velocity_start <= token < self.vocab_size:
            return "velocity"
        return "invalid"

    # -- encode / decode -------------------------------------------------
    def encode(self, notes: list[NoteEvent], max_tokens: int | None = None) -> list[int]:
        ordered = sorted(notes, key=lambda n: (n.onset, n.pitch))
        tokens = [self.BOS]
        for note in ordered:
            if not (self.pitch_min <= note.pitch <= self.pitch_max):
                continue  # outside piano range: not representable, dropped
            vel_bin = min(self.velocity_bins - 1, max(0, note.velocity * self.velocity_bins // 128))
            tokens += [
                self.pitch_start + (note.pitch - self.pitch_min),
                self.onset_start + self._time_bin(note.onset),
                # duration at least one bin so offset > onset after decoding
                self.duration_start + max(0, self._time_bin(note.duration)),
                self.velocity_start + vel_bin,
            ]
        tokens.append(self.EOS)
        if max_tokens is not None and len(tokens) > max_tokens:
            # Truncate whole notes only, keep EOS: never emit a partial group.
            keep = 1 + 4 * ((max_tokens - 2) // 4)
            tokens = tokens[:keep] + [self.EOS]
        return tokens

    def decode(self, tokens: list[int]) -> list[NoteEvent]:
        """Decode with documented invalid-sequence rules.

        Scanning left to right: PAD/BOS are skipped, EOS stops decoding.
        A note is emitted only from a well-formed
        pitch/onset/duration/velocity group; any other token is skipped
        (resynchronisation), so a malformed group loses at most one note
        instead of corrupting the rest of the sequence.
        """
        notes: list[NoteEvent] = []
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok == self.EOS:
                break
            if tok in (self.PAD, self.BOS) or self.token_type(tok) != "pitch":
                i += 1
                continue
            group = tokens[i : i + 4]
            if len(group) < 4 or [self.token_type(t) for t in group] != [
                "pitch", "onset", "duration", "velocity",
            ]:
                i += 1  # malformed group: skip the pitch token and resync
                continue
            pitch = self.pitch_min + (group[0] - self.pitch_start)
            onset = (group[1] - self.onset_start) * self.time_bin
            duration = max(self.time_bin, (group[2] - self.duration_start) * self.time_bin)
            # centre of the velocity bin
            velocity = int((group[3] - self.velocity_start + 0.5) * 128 / self.velocity_bins)
            notes.append(NoteEvent(pitch, onset, onset + duration, min(127, velocity)))
            i += 4
        return sorted(notes, key=lambda n: (n.onset, n.pitch))
