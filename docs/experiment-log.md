# Experiment Log

## 2026-12-25 — Implementation + synthetic pipeline-validation suite

**Context.** Repository was research-design complete, implementation
scaffolding only. MAESTRO audio was unavailable in the development
environment: v3.0.0 is ~120 GB (101 GB compressed) with no official
small audio subset — official downloads are the full zip, a 56 MB
MIDI-only zip, and metadata (magenta.tensorflow.org/datasets/maestro).
Licence CC BY-NC-SA 4.0. Therefore end-to-end runs use the deterministic
synthetic generator (`src/data/synthetic.py`), labelled synthetic in
every run record. **No number below is a MAESTRO result.**

**Setup.** `configs/smoke.yaml`, seed 42, CPU (4 threads). Synthetic
data: 48 train / 12 validation / 12 test performances, one 4 s clip
each, performance-level splits. Features: log-mel 16 kHz, 128 bins,
20 ms hop + envelope (129-dim). Tokens: pitch/onset/duration/velocity,
20 ms bins, vocab 507. Model: 2+2 layers, d_model 128, 1,073,275
parameters (default paper config is 4+4 layers, d_model 256).
Evaluation: mir_eval note P/R/F1, 50 ms onset tolerance, macro-averaged
over clips; checkpoint selection by validation loss only.

### Runs (all under `results/`, aggregate in `results/summary.json`)

| Run | Result |
|---|---|
| `2026-12-25-synthetic-overfit-gate` | One batch (8 clips), 80 steps: loss 6.2250 → 0.0101 |
| `2026-12-25-synthetic-ssl-pretrain` | 12 epochs, 48 unlabelled clips, 28.9 s: masked MSE 1.1609 → 0.5750 |
| `2026-12-25-synthetic-baseline-100pct` | Best epoch 17, val loss 2.4022, test note F1 **0.2584** (P 0.2694, R 0.2511), note+offset F1 0.1199, frame F1 0.3873 |
| `2026-12-25-synthetic-baseline-25pct` | Best epoch 23, val loss 3.3465, test note F1 **0.1369**, note+offset F1 0.0579, frame F1 0.1957 |
| `2026-12-25-synthetic-ssl-100pct` | Best epoch 19, val loss 2.4157, test note F1 **0.2837** (P 0.2929, R 0.2781), note+offset F1 0.1296, frame F1 0.4019 |
| `2026-12-25-synthetic-ssl-25pct` | Best epoch 23, val loss 3.4242, test note F1 **0.1436**, note+offset F1 0.0714, frame F1 0.2275 |

Reproducibility check: `scripts/evaluate.py --run-id
2026-12-25-synthetic-ssl-25pct` regenerated test note F1 0.1436
exactly from checkpoint + saved config. Test suite: 34 passed.

### Interpretation (careful)

- The pipeline learns: held-out synthetic note F1 0.26–0.28 at 100%
  labels with a small model and 48 training clips; halving labels to
  25% roughly halves F1, as expected.
- SSL-initialised arms scored higher test note F1 than their non-SSL
  controls at both label fractions (+0.025 at 100%, +0.007 at 25%),
  but validation losses were slightly worse and the test set is 12
  clips — this is a mechanics sanity check, **not** statistical
  evidence for the paper claim.
- Note+offset F1 is much lower than onset F1: duration/offset
  prediction is the weakest part, consistent with pedal-tail ambiguity
  in the synthetic rendering and known AMT failure modes.

### Bugs found and fixed during the run

- Initial supervised loss ~19.6 (exploding logits from default N(0,1)
  token embeddings scaled by √d_model, no final decoder norm). Fixed
  with small embedding init + decoder LayerNorm; initial loss became
  6.2250 ≈ ln(507), as theory predicts.
- Tokeniser config carried `max_tokens`, which is not a constructor
  argument; scripts now filter it.

## Next experiments (January, for AIAQ-2027)

1. Obtain MAESTRO (full download or carved slice; `src/data/maestro.py`
   already handles partial presence and reports missing files).
2. Arms A–D from the roadmap: baseline/SSL × 100%/25% labels, then 10%;
   default config (4+4, d_model 256); identical budgets and evaluation.
3. CQT vs log-mel ablation (implement `cqt_features`).
4. Error analysis: octave errors, soft-onset misses, offset errors,
   by pitch range and onset density.
5. Beam-search decoding; audio-in/MIDI-out demo on a held-out real clip.
