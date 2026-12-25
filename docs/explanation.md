# Self-Supervised AMT — What Was Built and Why

*Explanation document generated from the committed run records in
`results/`. Every number below is read from those records; synthetic
results are labelled synthetic and are not MAESTRO results.*

## 1. The one-paragraph summary

Your repository went from research design (literature, methodology,
scaffolding) to a complete, tested, end-to-end implementation: MAESTRO
data pipeline, log-mel + envelope features, note tokenisation,
transformer encoder-decoder, self-supervised masked-span pretraining,
supervised fine-tuning with label-fraction ablations, and mir_eval
evaluation. Because MAESTRO audio (~120 GB, no official small subset)
was not available in the development environment, the committed runs
use a deterministic synthetic polyphonic dataset for pipeline
validation. They prove the machinery works and give a first read on the
SSL comparison mechanics; they do not estimate MAESTRO performance.

## 2. Architecture and decisions you must be able to defend

- **Features:** 16 kHz mono, log-mel with n_fft 1024, hop 320 (20 ms,
  50 frames/s), 128 mel bins (30 Hz-8 kHz), plus a log-RMS amplitude
  envelope channel on the same frame grid (129-dim frames). Log-mel
  first because it is standard for seq2seq AMT (MT3), simpler and
  faster than CQT; CQT is the January ablation and currently raises a
  clear NotImplementedError rather than faking a result. Implemented on
  torch STFT + explicit mel filterbank (no librosa) for determinism.
- **Tokenisation:** each note is `[pitch, onset, duration, velocity]`;
  pitch 88 values (MIDI 21-108), onset/duration in 20 ms bins (200 each
  over a 4 s clip; max quantisation error 10 ms, inside mir_eval's
  50 ms tolerance), velocity 16 bins; vocabulary 507 with PAD/BOS/EOS.
  Contrast MT3: stateful time/on-off/pitch tokens at 10 ms, tie
  sections, no velocity. Ours keeps notes self-contained (one bad token
  damages one note) and uses MAESTRO velocities; the cost is dropping
  notes already sounding at clip boundaries.
- **Model:** transformer encoder-decoder, default 4+4 layers,
  d_model 256 (CPU smoke runs: 2+2 layers, d_model 128,
  1073275 parameters). Sinusoidal positions,
  causal decoder mask, padding masks, teacher forcing, greedy decoding.
- **SSL:** mask contiguous spans (~30% of frames, 5-frame/100 ms spans),
  regress the original normalised features at masked positions (MSE).
  Span masking prevents trivial neighbour interpolation and forces
  modelling of onsets/sustains. Only the encoder transfers; the
  regression head is discarded. Risk stated plainly: continuous
  regression can reward timbre cues — the reduced-label ablation is the
  test of whether it nevertheless helps transcription.
- **Leakage discipline:** official MAESTRO split unchanged; synthetic
  splits by whole performance; normalisation from training data only;
  label subsets by whole performance with fixed seed (identical labelled
  data for SSL and non-SSL arms); checkpoint selection by validation
  loss only.

## 3. What actually ran (real numbers, synthetic data)

Data: 48 train / 12 validation / 12 test synthetic performances, one
4 s clip each (chord progressions + melody, harmonic tones, pedal-ish
decay, octave doublings). Config: `configs/smoke.yaml`, seed 42.

- **Overfit gate:** one batch of 8 clips, 80 steps, loss
  6.2250 -> 0.0101.
  Proves finite logits, gradient flow, checkpoint save/reload path.
- **SSL pretraining:** 12 epochs on
  48 unlabelled clips, masked-feature
  MSE 1.1609 -> 0.5750.
- **Supervised arms** (test split, macro-averaged over 12 clips,
  mir_eval 50 ms onset tolerance):

| Arm | Labelled clips | Best epoch | Best val loss | Note P | Note R | Note F1 | Note+offset F1 | Frame F1 |
|---|---|---|---|---|---|---|---|---|
| baseline-100pct | 48 | 17 | 2.4022 | 0.2694 | 0.2511 | 0.2584 | 0.1199 | 0.3873 |
| baseline-25pct | 12 | 23 | 3.3465 | 0.1430 | 0.1330 | 0.1369 | 0.0579 | 0.1957 |
| ssl-100pct | 48 | 19 | 2.4157 | 0.2929 | 0.2781 | 0.2837 | 0.1296 | 0.4019 |
| ssl-25pct | 12 | 23 | 3.4242 | 0.1463 | 0.1429 | 0.1436 | 0.0714 | 0.2275 |

### What these numbers do and do not mean

They mean the full pipeline — features, tokens, model, SSL transfer,
greedy decoding, mir_eval scoring, MIDI export — works end-to-end and
learns real structure from audio (note F1 well above chance on held-out
synthetic performances). They do **not** estimate MAESTRO performance:
synthetic harmonic tones are far cleaner than Disklavier recordings
with pedal and hall reverb, the model is the small smoke config, and
48 training clips is tiny. Any SSL-vs-baseline gap at this scale is a
mechanics check, not evidence for or against the paper claim. The claim
is tested properly only by the MAESTRO reduced-label comparison.

## 4. Reproduce it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e . --no-deps
python -m pytest tests/ -q
python scripts/run_experiment.py
python scripts/evaluate.py --run-id 2026-12-25-synthetic-baseline-100pct
```

Each `results/<run_id>/` holds config, metrics, history, loss curve and
a checkpoint manifest (SHA-256, size, epoch, config hash). Checkpoint
binaries live in local `checkpoints/` (gitignored).

## 5. Viva defence points

See `docs/viva-notes.md` for full answers: why seq2seq, why MAESTRO and
its piano-only limit, log-mel vs CQT, tokenisation, what is masked in
SSL, leakage prevention, 50 ms tolerance, failure modes (octave errors,
soft onsets under pedal, offset/reverb, error compounding), and what
would falsify the SSL claim (no SSL benefit at 25%/10% labels under
identical conditions).

## 6. What remains

**For 30 December (Panel III):** present the design, the implemented
pipeline, the synthetic end-to-end evidence with its limits stated, and
the January plan. Do not quote synthetic F1 as MAESTRO performance.

**For 15 January (AIAQ-2027):** obtain MAESTRO (full download or a
locally carved slice; loader already handles partial presence),
train baseline vs SSL at 100%/25%/10% labels with the default config,
CQT ablation if compute allows, error analysis by pitch/onset density,
beam-search decoding, audio-in/MIDI-out demo on a held-out real clip,
and write the paper with numbers traced to run IDs.
