# Viva Defence Notes

Answers grounded in what is actually implemented in this repository.
Where something is not yet done, it says so plainly.

## Why seq2seq instead of frame classification?

Frame classifiers (e.g. Onsets & Frames) label every time frame
independently and need hand-tuned thresholds/post-processing to turn
frame activations into note events with durations. A seq2seq model
generates note events directly as tokens, so onset, duration and
velocity are modelled jointly and the decoder can use musical context
(chord structure, repetition) through self-attention. The cost is
autoregressive decoding: errors can compound, and there is no explicit
frame-level alignment guarantee. That trade-off is the design bet of
this project, following MT3's demonstration that seq2seq transcription
works at scale.

## Why MAESTRO, and what does piano-only data limit?

MAESTRO v3.0.0 is the standard AMT benchmark: ~200 hours, 1,276
performances, audio/MIDI aligned to ~3 ms, with velocities and pedal
positions, and official splits constructed so the same composition does
not appear in multiple subsets. Using it unchanged makes results
comparable with published baselines. The limitation is real: it is solo
piano, mostly classical repertoire, recorded on Disklaviers in
competition halls. A model fine-tuned only on MAESTRO should not be
claimed to transcribe other instruments or genres; the SSL stage is
where broader unlabelled audio enters the design.

**Current status, honestly:** MAESTRO audio (~120 GB; no official small
audio subset exists — only the full zip, a 56 MB MIDI-only zip, and
metadata) was not available in the development environment. The loader
in `src/data/maestro.py` implements the official-split pipeline and is
tested on metadata/MIDI fixtures; the end-to-end runs committed under
`results/` use a clearly-labelled synthetic polyphonic dataset for
pipeline validation. No MAESTRO metric is claimed anywhere in this repo
yet.

## Why log-mel first; what might CQT improve or worsen?

Log-mel is simpler, faster, and standard for seq2seq AMT (MT3 uses
log-mel input). Exact settings: 16 kHz, n_fft 1024, hop 320 (20 ms,
50 frames/s), 128 mel bins 30 Hz–8 kHz, plus a log-RMS amplitude
envelope channel aligned to the same frame grid for onset sensitivity.
CQT bins are log-frequency spaced like pitch itself, which may make
pitch/harmonic structure easier to learn, especially at low pitches;
but CQT smears onsets in time (long low-frequency windows) and is more
expensive. It is the planned January ablation; `cqt_features` currently
raises `NotImplementedError` rather than silently falling back.

## How are onset, offset and velocity tokenised?

Each note is a fixed 4-token group `[pitch, onset, duration, velocity]`,
notes sorted by (onset, pitch). Pitch: 88 values (MIDI 21–108). Onset
and duration: 20 ms bins over the 4 s clip (200 values each), so maximum
quantisation error is 10 ms — inside mir_eval's 50 ms onset tolerance,
meaning token resolution alone cannot cause a missed match. Velocity:
16 bins of width 8. PAD/BOS/EOS are reserved IDs; all ranges are
non-overlapping (vocabulary 507). This differs from MT3, which uses a
stateful time/on-off/pitch stream (10 ms absolute-time tokens, tie
sections for notes crossing segment boundaries) and no velocity tokens.
For solo piano with MAESTRO velocities, self-contained note groups make
decoding and error analysis simpler and contain damage from a bad token
to one note. The known cost: notes already sounding at a clip boundary
are dropped (no tie section); a note belongs to the clip containing its
onset, with offset clipped to the clip end.

## What exactly is masked in SSL, and why should it learn note structure?

Contiguous spans of feature frames: ~30% of frames, in 5-frame (100 ms)
spans, replaced by a learned mask embedding. The encoder must regress
the original normalised log-mel + envelope features at masked positions
(MSE). Span masking blocks trivial interpolation from neighbouring
frames; reconstructing a 100 ms hole requires modelling onsets, sustains
and harmonic decay — i.e. note structure — rather than local texture.
The stated risk: continuous-feature regression can also reward timbre
and recording-condition cues (the reason MERT uses teacher
pseudo-labels instead). That is precisely what the reduced-label
ablation tests: if SSL features only encode timbre, fine-tuning at 25%
labels should show no benefit over the non-SSL control.

## How do you prevent train/test leakage?

Three layers: (1) MAESTRO's official split is used unchanged and
recordings are never re-split; (2) the synthetic validation data splits
by whole generated performance, never by clip; (3) feature
normalisation statistics are fitted on the training split only, label
fraction subsets are drawn by whole performance with a fixed seed (so
SSL and non-SSL arms see identical labelled data), and checkpoint
selection/early stopping use validation loss only — the test split is
evaluated once, after selection.

## Why 50 ms onset tolerance?

It is the mir_eval / community-standard protocol used by the baselines
(Onsets & Frames, MT3-style evaluations), so numbers are comparable.
50 ms is roughly the perceptual threshold for onset asynchrony in
ensemble playing and comfortably above MAESTRO's ~3 ms alignment error
and our 10 ms maximum token quantisation error. Offset scoring follows
mir_eval defaults: within max(20% of reference duration, 50 ms).

## What are the main failure modes?

Octave errors (harmonics of a note masquerade as the note an octave up —
the synthetic generator deliberately includes octave doublings), soft
onsets masked by sustain pedal/reverb, offset errors in reverberant
passages, repeated-note merging, and autoregressive error compounding
in greedy decoding. Error analysis by pitch range/onset density is part
of the January plan; the committed synthetic runs already expose the
pipeline to octave-doubled, pedal-tailed audio.

## What result would falsify the SSL claim?

If, at reduced label fractions (25%, ideally 10%), the SSL-initialised
model does not beat the identical non-SSL model on held-out note F1
(same architecture, data, budget, evaluation), the claim that masked-
span pretraining helps AMT under label scarcity is falsified for this
setup — regardless of how well the SSL regression loss itself decreases.

## What is complete today, and what is the January plan?

Complete: data pipeline (MAESTRO loader + synthetic generator), log-mel
+ envelope features, tokenisation, transformer encoder-decoder
(4+4 layers, d_model 256 default; smaller CPU smoke config), SSL
masked-span pretraining with encoder transfer, supervised training with
label fractions and validation-based checkpoint selection, mir_eval
evaluation + MIDI export, tests, and honest synthetic end-to-end runs
with committed configs/logs/manifests. Not yet: MAESTRO-scale training
and metrics, CQT ablation, beam search, error analysis at scale, demo
on real audio. January: obtain/carve a MAESTRO slice, run baseline vs
SSL at 100%/25%/10% labels, CQT ablation if compute allows, error
analysis, audio-in/MIDI-out demo, paper write-up for AIAQ-2027
(15 January 2027).
