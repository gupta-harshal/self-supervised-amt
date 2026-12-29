import numpy as np
import soundfile as sf
import torch

from amt.config import load_config
from amt.data import load_splits
from amt.eval.metrics import write_midi
from amt.tokenisation import NoteEvent


def test_local_maestro_splits(tmp_path):
    cfg = load_config("configs/default.yaml")
    cfg["data"]["maestro_root"] = str(tmp_path)
    rows = ["split,audio_filename,midi_filename"]
    for split in ("train", "validation", "test"):
        rows.append(f"{split},{split}.wav,{split}.mid")
        sf.write(tmp_path / f"{split}.wav", np.zeros((8000, 2)), 8000)
        write_midi([NoteEvent(60, 0.1, 0.4)], tmp_path / f"{split}.mid")
    (tmp_path / "maestro-v3.0.0.csv").write_text("\n".join(rows))
    for split, clips in load_splits(cfg, tmp_path).items():
        assert clips[0].split == split
        assert clips[0].waveform.shape == (64000,)
        assert clips[0].notes[0].pitch == 60


def test_transcription_timing(tmp_path, monkeypatch):
    from scripts.transcribe import transcribe, build_model, NoteTokeniser
    cfg = load_config("configs/smoke.yaml")
    tok = NoteTokeniser()
    model = build_model(cfg, tok, 129)
    checkpoint = tmp_path / "test.pt"
    torch.save({"config": cfg, "model_state_dict": model.state_dict(),
                "extra": {"normaliser": {"mean": [0.] * 129, "std": [1.] * 129}}}, checkpoint)
    monkeypatch.setattr(type(model), "greedy_decode",
                        lambda *a, **kw: [tok.encode([NoteEvent(60, 0.1, 0.8)])])
    audio = tmp_path / "input.wav"
    sf.write(audio, np.full(72000, 0.1), 16000)
    events = transcribe(checkpoint, audio)
    assert [n.onset for n in events] == [0.1, 4.1]
    assert events[-1].offset == 4.5
