import pytest

from amt.tokenisation import NoteEvent, NoteTokeniser


@pytest.fixture()
def tok() -> NoteTokeniser:
    return NoteTokeniser()


def test_vocab_layout_non_overlapping(tok):
    assert tok.vocab_size == 3 + 88 + 200 + 200 + 16
    types = [tok.token_type(t) for t in range(tok.vocab_size)]
    assert types.count("pitch") == 88
    assert types.count("onset") == 200
    assert types.count("duration") == 200
    assert types.count("velocity") == 16


def test_round_trip_within_quantisation(tok):
    notes = [
        NoteEvent(60, 0.0, 0.5, 80),
        NoteEvent(64, 0.013, 0.71, 100),   # onset off-grid by 13 ms
        NoteEvent(21, 1.0, 3.9, 1),        # lowest key, soft
        NoteEvent(108, 2.0, 2.2, 127),     # highest key, loud
    ]
    decoded = tok.decode(tok.encode(notes))
    assert len(decoded) == len(notes)
    for orig, dec in zip(sorted(notes, key=lambda n: (n.onset, n.pitch)), decoded):
        assert dec.pitch == orig.pitch
        assert abs(dec.onset - orig.onset) <= tok.time_bin / 2 + 1e-9
        assert abs(dec.duration - orig.duration) <= tok.time_bin / 2 + 1e-9
        assert abs(dec.velocity - orig.velocity) <= 8  # half a velocity bin


def test_quantisation_error_below_eval_tolerance(tok):
    # 20 ms bins -> max 10 ms error, inside mir_eval's 50 ms tolerance.
    assert tok.time_bin / 2 < 0.05


def test_deterministic_sort_and_specials(tok):
    notes = [NoteEvent(72, 0.5, 1.0), NoteEvent(60, 0.5, 1.0), NoteEvent(65, 0.0, 0.4)]
    tokens = tok.encode(notes)
    assert tokens[0] == tok.BOS and tokens[-1] == tok.EOS
    assert tok.encode(notes) == tok.encode(list(reversed(notes)))
    assert [n.pitch for n in tok.decode(tokens)] == [65, 60, 72]


def test_out_of_range_pitch_dropped(tok):
    tokens = tok.encode([NoteEvent(20, 0.0, 0.5), NoteEvent(109, 0.0, 0.5), NoteEvent(60, 0.0, 0.5)])
    assert [n.pitch for n in tok.decode(tokens)] == [60]


def test_decode_resyncs_after_malformed_group(tok):
    good = tok.encode([NoteEvent(60, 0.0, 0.5, 64)])[1:-1]
    malformed = [tok.pitch_start + 5, tok.pitch_start + 6]  # pitch, pitch: invalid
    decoded = tok.decode([tok.BOS] + malformed + good + [tok.EOS, 9999])
    assert [n.pitch for n in decoded] == [60]


def test_decode_stops_at_eos_and_skips_pad(tok):
    tokens = tok.encode([NoteEvent(60, 0.0, 0.5)])
    assert len(tok.decode(tokens + tokens)) == 1
    assert len(tok.decode([tok.PAD, tok.PAD] + tokens)) == 1
    assert tok.decode([tok.BOS, tok.EOS]) == []


def test_truncation_keeps_whole_notes(tok):
    notes = [NoteEvent(60 + i, i * 0.1, i * 0.1 + 0.05) for i in range(20)]
    tokens = tok.encode(notes, max_tokens=14)
    assert len(tokens) <= 14 and tokens[-1] == tok.EOS
    assert len(tok.decode(tokens)) == 3
