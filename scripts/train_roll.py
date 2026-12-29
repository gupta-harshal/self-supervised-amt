"""Train on random polyphonic exercises, not recorded performances."""
from pathlib import Path
import json
import copy
import numpy as np
import torch
from scipy.signal import resample_poly

from amt.data import synthetic_clips
from amt.data.maestro import load_audio
from amt.models.pianoroll import RollNet, spectrum, decode_roll, LOW, KEYS, RATE
from amt.tokenisation import NoteEvent
from amt.eval.metrics import evaluate_notes, aggregate_metrics, write_midi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rollnet"
SEED = 20261229


def load_bank():
    bank = {}
    for octave in range(1, 8):
        for offset, name in enumerate(("C", "Ds", "Fs", "A")):
            key = 12 * (octave + 1) + 3 * offset
            x = load_audio(ROOT / "data" / "salamander" / f"{name}{octave}.mp3", RATE)
            x = x / np.max(np.abs(x))
            x = x[np.argmax(np.abs(x) > 0.025):][:24000]
            for shift in range(3):
                bank[key + shift] = resample_poly(x, 1000, round(1000 * 2**(shift/12)))
    return bank


def mixture(bank, index, piano=True):
    rng = np.random.default_rng(SEED + index)
    wave = np.zeros(64000, dtype=np.float32)
    notes = []
    until = {}
    t = rng.uniform(0.05, 0.3)
    while t < 3.82:
        count = int(rng.integers(1, 5))
        lo, hi = (36, 89) if rng.random() < .75 else (LOW, LOW + KEYS)
        for p in rng.choice(np.arange(lo, hi), count, replace=False):
            p = int(p)
            if until.get(p, -1) > t - .08:
                continue
            vel = int(rng.integers(45, 120))
            start = round(RATE * t)
            n = min(64000 - start, int(RATE * rng.uniform(.18, .95)))
            u = np.arange(n) / RATE
            if piano:
                signal = bank[p][:n]
                n = len(signal)
                u = u[:n]
                signal = signal * np.minimum(1, (n - np.arange(n)) / 480)
            else:
                phase = 2 * np.pi * 440 * 2**((p - 69)/12) * u
                signal = (np.sin(phase) + rng.uniform(.1, .4) * np.sin(2*phase))
                signal *= np.minimum(1, u/.015) * np.exp(-1.4*u)
            wave[start:start+n] += signal * (vel / 127)
            until[p] = (start + n) / RATE
            notes.append(NoteEvent(p, start/RATE, until[p], vel))
        t += rng.uniform(.25, .68)
    wave += rng.normal(0, .002, len(wave))
    wave *= .9 / max(.01, np.max(np.abs(wave)))
    return wave, notes


def dataset(bank, start, size, mixed=False):
    xs, ys, refs = [], [], []
    for i in range(start, start+size):
        wave, notes = mixture(bank, i, not mixed or i % 3 != 0)
        y = torch.zeros(200, KEYS)
        for n in notes:
            y[round(n.onset*50):round(n.offset*50), n.pitch-LOW] = 1
        xs.append(spectrum(wave))
        ys.append(y)
        refs.append(notes)
    return torch.stack(xs), torch.stack(ys), refs


@torch.no_grad()
def scores(model, x):
    model.eval()
    return torch.cat([model(b).sigmoid() for b in x.split(32)]).numpy()


def evaluate(prob, refs, threshold):
    return aggregate_metrics([evaluate_notes(r, decode_roll(p, threshold, 4))
                              for p, r in zip(prob, refs)])


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    ckpt = ROOT / "checkpoints" / "rollnet.pt"
    ckpt.parent.mkdir(exist_ok=True)
    bank = load_bank()
    print("Loaded isolated keys; generating 1200 training clips", flush=True)
    x, y, refs = dataset(bank, 0, 1200, True)
    vx, vy, val = dataset(bank, 2000, 80)
    model = RollNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.))
    history = []
    best = float("inf")
    for epoch in range(16):
        model.train()
        total = 0.
        for ids in torch.randperm(len(x)).split(32):
            optimizer.zero_grad()
            loss = loss_fn(model(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
            total += loss.item()*len(ids)
        model.eval()
        with torch.no_grad():
            value = loss_fn(model(vx), vy).item()
        history.append(dict(epoch=epoch+1, train=total/len(x), validation=value))
        print(history[-1], flush=True)
        if value < best:
            best, selected, weights = value, epoch+1, copy.deepcopy(model.state_dict())
            torch.save(dict(architecture="rollnet", model_state_dict=weights,
                            threshold=.5, epoch=selected), ckpt)
    model.load_state_dict(weights)
    prob = scores(model, vx)
    grid = {t:evaluate(prob, val, t)["note_f1"] for t in (.35,.45,.55,.65,.75,.85)}
    threshold = max(grid, key=grid.get)
    torch.save(dict(architecture="rollnet", model_state_dict=weights,
                    threshold=threshold, epoch=selected), ckpt)
    tx, _, test = dataset(bank, 3000, 120)
    old = synthetic_clips()["test"]
    metrics = dict(seed=SEED, train_clips=len(x), train_notes=sum(map(len,refs)),
                   parameters=sum(p.numel() for p in model.parameters()), epoch=selected,
                   threshold=threshold, validation_grid=grid, history=history,
                   validation=evaluate(prob,val,threshold),
                   sampled_piano_test=evaluate(scores(model,tx),test,threshold),
                   original_test=evaluate(scores(model,torch.stack([spectrum(c.waveform) for c in old])),
                                          [c.notes for c in old],threshold))
    (OUT / "metrics.json").write_text(json.dumps(metrics,indent=2))
    print(metrics["sampled_piano_test"], metrics["original_test"], flush=True)
    import soundfile as sf
    wave, notes = mixture(bank, 3000)
    sf.write(ckpt.parent / "rollnet-demo.wav",wave,RATE,subtype="FLOAT")
    write_midi(notes,ckpt.parent / "rollnet-reference.mid")


if __name__ == "__main__":
    main()
