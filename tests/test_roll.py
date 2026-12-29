import numpy as np
import torch
from amt.models.pianoroll import spectrum, decode_roll, RollNet, predict_roll
from scripts.train_roll import mixture


def test_pitch_roll():
    x = spectrum(np.zeros(64000, dtype=np.float32))
    assert x.shape == (200, 168) and torch.isfinite(x).all()
    assert RollNet()(x[None]).shape == (1, 200, 84)
    p = np.zeros((200, 84))
    p[198, 0] = 1
    p[180:, 36] = 1
    p[186, 36] = 0
    notes = decode_roll(p, .5, 3.97)
    assert [(n.pitch, n.onset, n.offset) for n in notes] == [(60, 3.6, 3.97)]


def test_roll_silence():
    state = dict(model_state_dict=RollNet().state_dict(), threshold=.5)
    assert not predict_roll(state, np.zeros(64001, dtype=np.float32))


def test_exercise_reproducibility():
    a, notes = mixture({}, 42, piano=False)
    b, again = mixture({}, 42, piano=False)
    assert np.array_equal(a,b) and notes == again
    assert not np.array_equal(a,mixture({}, 43, piano=False)[0])
    assert all(0 <= n.onset < n.offset <= 4 for n in notes)
