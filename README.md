# Self-Supervised AMT

**New supervised baseline:** RollNet scored 82.70% macro note F1 on 120
held-out generated piano mixtures, not MAESTRO. See the
[updated handoff](PROJECT_HANDOFF.md) for data attribution, results and setup.
The samples are [Salamander Grand Piano V2 by Alexander Holm](https://github.com/Tonejs/audio/tree/master/salamander)
([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), resampled, pitch-shifted and mixed.

```powershell
& .\.venv\Scripts\python.exe -m scripts.transcribe checkpoints/rollnet.pt input.wav output.mid
```

**Teaching machines to listen to music and write it down.**

This project tests whether masked audio pretraining improves polyphonic piano transcription. Local experiments use synthetic chords. The MAESTRO loader accepts paired recordings and MIDI, but no real-performance benchmark is claimed.

## Overview

Automatic Music Transcription (AMT) converts a raw audio recording into a symbolic score: a set of note events, each described by pitch, onset time, offset time and velocity. Polyphonic audio, where many notes sound at once and their harmonics overlap, is the hard case, and it is the case this project works on.

Two ideas define the approach:

1. **Sequence-to-sequence modelling.** Instead of labelling every time frame independently, a transformer encoder-decoder generates note events as a token sequence, the way a translator generates words. The model learns note durations and musical structure jointly instead of bolting them on afterwards with thresholds.
2. **Self-supervised pretraining.** Audio aligned with exact note labels is rare and expensive to capture; unlabelled audio is abundant. Pretraining on structure in unlabelled audio first, then fine-tuning on a small labelled set, attacks the real bottleneck of AMT: labels, not audio.

## Pipeline

```
Audio (waveform)
      |
Feature extraction      CQT / log-mel spectrogram + amplitude envelope
      |
SSL pretraining         Masked feature prediction on unlabelled audio
      |
Transformer enc-dec     Fine-tuned on MAESTRO
      |
Note events             Pitch, onset, offset, velocity  ->  MIDI
```

## Dataset

**MAESTRO (v3.0.0)** — roughly 1,276 performances and 200 hours of piano audio with note-aligned MIDI, captured on Disklavier pianos at international competitions. It is the standard AMT benchmark, which makes results directly comparable with published baselines. The standard train / validation / test split is used unchanged.

MAESTRO is piano-only, so the supervised task is piano transcription. The self-supervised stage is where broader unlabelled audio enters the design.

## Evaluation

Evaluation follows the protocol of the baselines, using `mir_eval`:

- Note-wise precision, recall and F1 with a 50 ms onset tolerance
- Note F1 with offsets (onset + offset both scored)
- Frame-level F1

**Core ablation:** the identical model with vs without self-supervised pretraining. That single comparison is the project's central claim.
**Secondary ablation:** CQT vs log-mel input features.

Baselines for comparison: Onsets and Frames (Hawthorne et al., 2018) and an MT3-style T5 seq2seq model (Gardner et al., 2022).

## Repository structure

```
configs/       default.yaml (paper-scale design) and smoke.yaml (CPU runs)
notebooks/     Feature exploration notebooks (DSP groundwork)
scripts/       run_experiment.py (full suite), evaluate.py (regenerate metrics)
src/           importable package `amt` (pip install -e .)
  data/        MAESTRO loader, clip cutting, synthetic generator, dataset/collate
  features/    Log-mel or constant-Q spectrum plus a log-RMS envelope
  tokenisation/ Pitch/onset/duration/velocity note tokens
  models/      Transformer encoder-decoder
  train/       SSL masked-span pretraining, supervised loops, checkpoints
  eval/        mir_eval note/frame metrics, MIDI export
tests/         pytest suite (features, tokenisation, data, model, SSL, metrics)
results/       Per-run config/metrics/history/manifests (see results/README.md)
references.bib BibTeX for all cited work
```

## Implementation

Implemented and tested end-to-end:

- Literature survey: complete (15 core works, see `papers/`)
- Data pipeline: MAESTRO v3 metadata/official-split loader, audio/MIDI pairing,
  deterministic clip cutting; plus a clearly-labelled synthetic polyphonic
  generator used for pipeline validation while MAESTRO audio is unavailable
  in the dev environment (~120 GB, no official small subset)
- Features: log-mel (16 kHz, 128 bins, 20 ms hop) + amplitude-envelope channel
- Tokenisation: pitch/onset/duration/velocity groups, 20 ms time bins
- Model: transformer encoder-decoder (default 4+4 layers, d_model 256)
- SSL: masked-span (30%, 100 ms spans) feature prediction, encoder transfer
- Training: supervised loop, 100%/25%/10% label fractions, validation-based
  checkpoint selection; evaluation with mir_eval (50 ms onset tolerance)
- Honest synthetic runs committed under `results/` — pipeline validation
  only, **not MAESTRO results**. No MAESTRO metric is claimed yet.
- Constant-Q ablation, checkpoint-based WAV-to-MIDI inference and matched comparisons

## Synthetic results (29 December 2026)

Held-out note F1, macro-averaged over 12 four-second clips (252 notes).
Seed 42; 48 training and 12 validation clips. Each pair uses the same
labelled performances and selects checkpoints by validation loss.

| Features | Labels | From scratch | Pretrained |
|---|---:|---:|---:|
| Log-mel | 100% | 0.099 | 0.079 |
| Log-mel | 25% | 0.086 | **0.095** |
| Log-mel | 10% | 0.093 | 0.083 |
| CQT | 100% | **0.127** | 0.091 |
| CQT | 25% | 0.112 | 0.075 |
| CQT | 10% | 0.083 | 0.080 |

Pretraining improved only the 25% log-mel comparison. The best observed
score was 0.127 without pretraining. The full-label log-mel baseline
predicted 252 notes, matching the reference count, but achieved only 9.9%
note recall. The regular chord rhythm makes note counts easy to
learn without learning which pitches sound. One seed and a small synthetic
test set cannot establish an advantage on real performances.

[Log-mel metrics](results/recovered-mel-summary.json) ·
[CQT metrics](results/recovered-cqt-summary.json)

## Reproduce

```bash
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest tests/ -q
python -m scripts.run_experiment --prefix my-mel
python -m scripts.run_experiment --features cqt --prefix my-cqt --skip-overfit
python -m scripts.compare results/my-mel-summary.json results/my-cqt-summary.json
python -m scripts.evaluate --run-id my-mel-baseline-100pct
python -m scripts.transcribe checkpoints/my-mel-baseline-100pct.pt input.wav output.mid
```

Run from the repository root with Python 3.11. Use a fresh prefix to preserve
prior experiments. The transcription command reads a local recording, mixes
to mono, resamples to 16 kHz and joins predictions from four-second windows.
Notes stop at window boundaries. Synthetic checkpoints are demonstrations,
not accurate piano transcribers. Older checkpoints lack training statistics.

### Local MAESTRO subset (10 GB storage budget)

Point the following commands at a local v3 folder containing the metadata CSV
and at least one complete WAV/MIDI pair per official split. Keep the relative
year folders in the CSV. The full archive is not needed. No recordings are
downloaded, copied or deleted. The cap applies to selected files, not to
unrelated files already on disk.

```powershell
& .\.venv\Scripts\python.exe -m scripts.run_experiment --maestro-root data/maestro-v3.0.0 --check-data
& .\.venv\Scripts\python.exe -m scripts.run_experiment --maestro-root data/maestro-v3.0.0 --prefix piano-pilot
& .\.venv\Scripts\python.exe -m scripts.evaluate --run-id piano-pilot-baseline-100pct --split validation
& .\.venv\Scripts\python.exe -m scripts.transcribe checkpoints/piano-pilot-baseline-100pct.pt input.wav prediction.mid
```

The subset selector counts the CSV plus both files of every selected pair
against 9,000,000,000 bytes, leaving 1 GB for the small-model run. It takes
the smallest pair per split, then fills remaining slots in seeded random
order up to 40 train, 4 validation and 4 test. Only the first 32 seconds per
performance are read to bound CPU and RAM usage (at most 384 four-second
clips). This is a pilot, not an official benchmark. Inspect the printed note
counts for silent excerpts. The run saves the selection in its YAML and trains
scratch and SSL models with all selected training labels. Compare validation
note F1 before choosing which checkpoint to use; the other checkpoint ends
in `-ssl-100pct.pt`. Use a new prefix for subsequent runs.

### Alternative larger model

For a local MAESTRO pilot, place the CSV and its year folders under
`data/maestro-v3.0.0/`, then run
`python -m scripts.run_experiment --config configs/default.yaml --prefix pilot`.
The pilot loads one performance per official split into RAM. With only one
training performance all fractions select that performance. Increase
`performances_per_split` only as memory permits; use at least ten per split
for distinct 10%, 25% and 100% subsets. Missing pairs raise an error.

Checkpoint binaries stay in local `checkpoints/` (gitignored); committed
`checkpoint-manifest.json` files record SHA-256/size/epoch/config hash.

## Tech stack

Python, PyTorch (CPU), pretty_midi, mir_eval, soundfile, SciPy/NumPy.
Log-mel is implemented directly on torch STFT + an explicit mel
filterbank (no librosa dependency) for determinism and inspectability.

## References

Papers in [papers/](papers/); BibTeX in [references.bib](references.bib).

## Author

Harshal Gupta — B.Tech, Computer Science & Engineering (Data Science & AI), Indian Institute of Information Technology Ranchi
