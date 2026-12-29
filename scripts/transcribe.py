"""Transcribe a local recording using a supervised AMT checkpoint."""
import argparse
from pathlib import Path

import torch

from amt.data import make_clips
from amt.data.maestro import load_audio
from amt.eval.metrics import write_midi
from amt.features import FeatureConfig, FeatureNormaliser, extract_features
from amt.tokenisation import NoteEvent, NoteTokeniser
from scripts.run_experiment import build_model


@torch.inference_mode()
def transcribe(checkpoint, audio):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("architecture") == "rollnet":
        from amt.models.pianoroll import predict_roll
        return predict_roll(state, load_audio(audio, 16000))
    cfg = state["config"]
    if "normaliser" not in state["extra"]:
        raise ValueError("Use a supervised checkpoint with saved training statistics")
    norm = FeatureNormaliser.from_state_dict(state["extra"]["normaliser"])
    features = FeatureConfig(**cfg["features"])
    options = cfg["tokenisation"].copy()
    limit = options.pop("max_tokens")
    tokeniser = NoteTokeniser(**options)
    model = build_model(cfg, tokeniser, features.feature_dim)
    model.load_state_dict(state["model_state_dict"])
    wave = load_audio(audio, features.sample_rate)
    seconds = cfg["data"]["clip_seconds"]
    duration = len(wave) / features.sample_rate
    notes = []
    for i, clip in enumerate(make_clips("input", "inference", wave, [], seconds, features.sample_rate)):
        if not clip.waveform.any():
            continue
        x = norm(extract_features(clip.waveform, features))
        tokens = model.greedy_decode(x.unsqueeze(0), max_tokens=limit)[0]
        for event in tokeniser.decode(tokens):
            onset = i * seconds + event.onset
            offset = min(duration, i * seconds + event.offset)
            if offset - onset >= 0.02 - 1e-9:
                notes.append(NoteEvent(event.pitch, onset, offset, event.velocity))
    return notes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".mid", ".midi"} or args.output.exists():
        parser.error("Choose a new .mid or .midi output file")
    torch.set_num_threads(4)
    events = transcribe(args.checkpoint, args.audio)
    print(f"{len(events)} predicted notes: {write_midi(events, args.output)}")
