# features

Set `features.kind` to `logmel` (default) or `cqt`. Both produce 201 frames
for four seconds at 16 kHz and a 320-sample hop. The final channel is log-RMS.

Implemented components:

- Amplitude envelope extraction (onset-sensitive channel)
- STFT and spectrogram computation
- Mel spectrogram
- Constant-Q transform (CQT)
- Feature normalisation and sequence framing for the encoder

The working question for every feature: how does it behave on *polyphonic* audio, where overlapping notes smear exactly the structure single-note analysis relies on? Exploration lives in `notebooks/`; settled code lands here.
