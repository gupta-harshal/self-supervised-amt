# Self-Supervised AMT

**Teaching machines to listen to music and write it down.**

Self-supervised sequence-to-sequence audio transformers for automatic polyphonic music transcription, where mathematics meets art: signal processing and deep learning decode raw sound into structured notes. The model is pretrained on unlabelled audio, fine-tuned on MAESTRO, and evaluated with note-level F1.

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
docs/          Literature survey, methodology, experiment log, viva notes
notebooks/     Feature exploration notebooks (DSP groundwork)
scripts/       run_experiment.py (full suite), evaluate.py (regenerate metrics)
src/           importable package `amt` (pip install -e .)
  data/        MAESTRO loader, clip cutting, synthetic generator, dataset/collate
  features/    Log-mel + amplitude envelope (CQT = January ablation stub)
  tokenisation/ Pitch/onset/duration/velocity note tokens
  models/      Transformer encoder-decoder
  train/       SSL masked-span pretraining, supervised loops, checkpoints
  eval/        mir_eval note/frame metrics, MIDI export
tests/         pytest suite (features, tokenisation, data, model, SSL, metrics)
results/       Per-run config/metrics/history/manifests (see results/README.md)
references.bib BibTeX for all cited work
```

## Status (25 December 2026)

Implemented and tested end-to-end:

- Literature survey: complete (15 core works, see `docs/literature-survey.md`)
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
- Next: MAESTRO-scale training, CQT ablation, error analysis, real-audio demo
  (see `docs/experiment-log.md` and `docs/viva-notes.md`)

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest tests/ -q
python scripts/run_experiment.py            # synthetic suite, writes results/
python scripts/evaluate.py --run-id 2026-12-25-synthetic-baseline-100pct
```

Checkpoint binaries stay in local `checkpoints/` (gitignored); committed
`checkpoint-manifest.json` files record SHA-256/size/epoch/config hash.

## Tech stack

Python, PyTorch (CPU), pretty_midi, mir_eval, soundfile, SciPy/NumPy.
Log-mel is implemented directly on torch STFT + an explicit mel
filterbank (no librosa dependency) for determinism and inspectability.

## References

Full survey in [docs/literature-survey.md](docs/literature-survey.md); BibTeX in [references.bib](references.bib).

## Author

Harshal Gupta — B.Tech, Computer Science & Engineering (Data Science & AI), Indian Institute of Information Technology Ranchi
