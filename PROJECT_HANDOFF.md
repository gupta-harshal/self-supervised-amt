# Self-supervised automatic music transcription
## Updated experiment: RollNet, supervised piano-roll transcription

**Presentation guidance:** Present this as a follow-up to the original self-supervised Transformer study below. The original 12.70% note F1 is the best **Transformer** result, not the best project result. The new model changes the architecture, target, input features and dataset together. This is not evidence that self-supervision caused the gain. No MAESTRO recordings were used. The current test suite passes 40 tests.

| Evaluation set | Clips | Reference / predicted notes | Precision | Recall | Note F1 | Offset-aware F1 | Frame F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| New held-out sampled-piano mixtures | 120 | 2,339 / 2,684 | 78.23% | 88.20% | **82.70%** | 61.06% | 84.39% |
| Original synthetic triads | 12 | 252 / 264 | 90.00% | 94.05% | **91.92%** | 88.87% | 93.15% |

These are macro averages over clips with the original mir_eval protocol. On the same original clips the change from 12.70% to 91.92% is **+79.22 percentage points**. The old test set was already known during development. Prefer the 120-clip result for the new experiment. Neither set tests an unseen instrument, pianist, room or sustained performance.

**Data provenance.** [Salamander Grand Piano V2, Alexander Holm, via Tone.js](https://github.com/Tonejs/audio/tree/master/salamander), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Downloaded 28 isolated key samples (1,879,794 bytes; C, D-sharp, F-sharp and A in octaves 1–7). Downmixed, resampled, trimmed, normalised, shifted by zero to two semitones and mixed into random polyphonic exercises. No downloaded songs. Rebuild with the 28 MP3 files named C1.mp3, Ds1.mp3, Fs1.mp3, A1.mp3 and similarly through octave 7 under data/salamander/. Training builds examples in memory; no large rendered dataset is required.

**Design.** Seed 20261229 plus clip index. Train: 1,200 four-second clips (80 minutes, 24,212 notes, 25× the original training clip count), including 800 sampled-piano mixtures and 400 oscillator mixtures. Validation: 80 sampled clips. Test: 120 sampled clips. Indices 0–1199, 2000–2079 and 3000–3119 respectively. Each sampled split uses the same underlying sound bank with distinct generated arrangements. Attacks are 0.25–0.68 s apart with one to four candidate keys per attack, variable durations, levels and background noise. Some notes overlap across attacks.

**Why a new model?** Pitch was the weakest Transformer attribute. RollNet predicts 84 simultaneous key probabilities at each 20 ms step instead of generating one token at a time. A 4,096-point STFT with a 2,048-sample Hann window yields magnitudes interpolated at 168 quarter-tone positions, peak-normalised and log-compressed. Two temporal width-3 convolutions with 192 channels, batch normalisation and ReLU feed a 1×1 output convolution. **224,724 parameters**. Weighted binary cross-entropy (positive weight 5), AdamW, learning rate 0.002, batch size 32, 16 epochs. Epoch 15 had the lowest validation loss (0.109995). Among thresholds 0.35–0.85 in steps of 0.10, 0.85 gave the highest validation note F1 (82.71%). The decision rule applies a three-frame median filter and retains runs of at least three active frames. MIDI range 24–107; velocity is fixed at 80, not estimated. Repeated strikes without a sufficient gap may merge. The lower offset-aware F1 suggests note endings need further work.

**Demo:** the first new test clip has 17 reference notes; the exported MIDI contains 18 predictions, of which 16 match pitch and onset. This is one example, not the headline score. [Input WAV](checkpoints/rollnet-demo.wav) · [Reference MIDI](checkpoints/rollnet-reference.mid) · [Prediction](checkpoints/rollnet-predicted.mid) · [Training curves and metrics in JSON](results/rollnet/metrics.json) · [Training code](scripts/train_roll.py) · [Model](src/models/pianoroll.py).

From the project root, use a new output filename. Inference requires only the checkpoint and a recording; training requires the sound bank. Retraining replaces the RollNet checkpoint and metrics.

```powershell
& .\.venv\Scripts\python.exe -m scripts.transcribe checkpoints/rollnet.pt input.wav output.mid
# Optional retraining
& .\.venv\Scripts\python.exe -m scripts.train_roll
```

---

### RollNet results for presentation charts

Use **82.70% note F1 on 120 held-out generated mixtures** as the primary result. RollNet does not generate tokens, so the Transformer's teacher-forced token accuracy does not apply. The following values come from [the saved run](results/rollnet/metrics.json). P = precision, R = recall. Offset-aware matching requires the onset, pitch **and** end time to agree. All scores are macro averages over clips.

| Metric | Validation mixtures | Test mixtures | Original triads |
|---|---:|---:|---:|
| Clips | 80 | 120 | 12 |
| Reference notes | 1686 | 2339 | 252 |
| Predicted notes | 1916 | 2684 | 264 |
| Note P | 78.2812% | 78.2298% | 89.9961% |
| Note R | 88.1987% | 88.2042% | 94.0476% |
| Note F1 | 82.7114% | 82.6954% | 91.9177% |
| Offset-aware P | 56.6720% | 57.9148% | 87.0536% |
| Offset-aware R | 63.6874% | 64.9128% | 90.8730% |
| Offset-aware F1 | 59.8091% | 61.0576% | 88.8667% |
| Frame F1 | 83.4625% | 84.3884% | 93.1469% |

**Error analysis.** On the 120 test clips the model predicted 345 more events than the reference count. That is the net excess, not the number of false positives. Recall exceeded precision by 9.97 percentage points. Requiring correct offsets reduced F1 by 21.64 points, making note endings a priority for improvement. Do not derive total matched notes by multiplying macro recall by 2,339: these clips contain unequal numbers of notes.

**Single-clip MIDI check.** Reading back the exported demo gave 16 matches, 2 false positives and 1 missed note. Precision was 88.89%, recall 94.12%, note F1 91.43%, offset-aware F1 80.00%, and frame F1 93.31%. These figures describe the first example only.

### Learning curves and checkpoint selection

Plot the two loss columns against epoch on the same axes. These are weighted binary cross-entropy losses, not percentages. Epochs are numbered from 1 here. Training loss kept falling at epoch 16, but validation loss rose slightly, so the model retains epoch 15.

```csv
epoch,train_loss,validation_loss
1,0.34313193321228025,0.2436627298593521
2,0.18759145259857177,0.18877579271793365
3,0.14392683962980907,0.16311000287532806
4,0.11850608239571253,0.14607280492782593
5,0.1020895950992902,0.13947837054729462
6,0.09007319410641988,0.1324622631072998
7,0.08123474737008413,0.12523438036441803
8,0.07382303923368454,0.12426029145717621
9,0.06911617765824,0.12039763480424881
10,0.064303710659345,0.11763165146112442
11,0.0603886549671491,0.11245254427194595
12,0.05798325106501579,0.11635147035121918
13,0.05488275642196337,0.11324834078550339
14,0.0522877936065197,0.1128334254026413
15,0.05016539722681045,0.10999462008476257
16,0.04733624135454496,0.11050083488225937
```

With the weights fixed, the decision threshold was selected using validation note F1 only. Plot the following as a separate curve. The best tested value was at the upper edge of the search; values above 0.85 were not tested.

| Decision threshold | Validation note F1 |
|---:|---:|
| 0.35 | 59.2902% |
| 0.45 | 66.5576% |
| 0.55 | 72.6249% |
| 0.65 | 76.8720% |
| 0.75 | 80.5789% |
| 0.85 | 82.7114% |

### RollNet architecture and training objective

A four-second clip at 16 kHz produces 64,000 samples. The front end keeps 200 frames at a 320-sample hop. It interpolates adjacent FFT magnitudes at frequencies corresponding to MIDI 24, 24.5, …, 107.5 and applies ln(1 + 100 × magnitude / max(peak, 0.000001)). The model transposes the resulting tensor into channels-first order. B denotes batch size.

| Layer | Output shape | Trainable parameters |
|---|---|---:|
| Quarter-tone spectrum, transposed | B × 168 × 200 | 0 |
| Conv1d, 168 → 192, kernel 3, padding 1 | B × 192 × 200 | 96,960 |
| BatchNorm1d + ReLU | B × 192 × 200 | 384 |
| Conv1d, 192 → 192, kernel 3, padding 1 | B × 192 × 200 | 110,784 |
| BatchNorm1d + ReLU | B × 192 × 200 | 384 |
| Conv1d, 192 → 84, kernel 1 | B × 84 × 200 | 16,212 |
| Transpose and inference sigmoid | B × 200 × 84 | 0 |
| **Total** | **16,800 key–time scores per clip** | **224,724** |

A convolution contributes output channels × (input channels × kernel width + 1). Batch normalisation learns one scale and bias per channel. Running statistics are buffers. RollNet has about 79.1% fewer parameters than the 1,073,275-parameter Transformer; this is not a measured speedup.

Each target is 1 while a key is active and 0 otherwise. Start and end times are rounded to the nearest frame, with the end excluded. For target y and sigmoid score p, the loss per cell is **−5y ln(p) − (1−y) ln(1−p)**. The positive weight gives active keys more influence than silent cells. Independent sigmoids allow several pitches at once; a single softmax over keys would force competition between them.

For longer inputs, the inference code reads four-second blocks with up to 200 ms of context on each side, joins the central scores, then decodes once. Three consecutive active frames after filtering represent at least 60 ms on the frame grid. This suppresses short spikes but can remove short attacks. Completely silent input returns no events.

**Checkpoint verification:** the local RollNet checkpoint measured 907,379 bytes. SHA-256: `8753ada8f01acb60b0e7768cb8c60f830d373dcac89f37a9cd3ebf2da17af7a3`. It is separate from the 15 historical Transformer checkpoints below.

### How to adapt the original slide plan

1. After the Transformer error analysis, introduce RollNet as a supervised comparison motivated by poor pitch recognition. Show the spectrum → temporal convolutions → independent key scores → MIDI diagram.
2. Show the training curves and selection of epoch 15. Keep the threshold sweep as a backup slide.
3. Compare 12.70% and 91.92% only on the original triads. Present 82.70% on the larger test set separately, alongside 61.06% offset-aware F1. Do not attribute the difference solely to training-set size or architecture.
4. Close with the exported demo and the need for an unseen-piano evaluation. The original SSL finding remains unchanged: pretraining helped in one of six matched Transformer comparisons.

## Original Transformer experiment · historical results and slide notes

## Can masked audio pretraining help a Transformer transcribe polyphonic piano?

**Minor project · Harshal Gupta · B.Tech, Computer Science & Engineering (Data Science & AI) · Indian Institute of Information Technology Ranchi**  
**Evidence snapshot:** 29 December 2026 | Standalone technical brief, presentation source and viva notes

> **Main finding.** With all 48 synthetic training clips labelled, a Transformer trained from scratch on constant-Q features matched 32 of 252 held-out notes. Its note F1 was **0.1270**, the highest observed across 12 runs. Pretraining helped in only one of six matched comparisons. This demonstrates a working experimental pipeline, not reliable transcription of real piano performances.

**For the presentation author:** Use sections 1–3 for the core story, 4–8 for technical slides, 9–11 for evidence and interpretation, and 12–15 for delivery and reproducibility. The appendices contain chart data, verification code, test inventory and references. The file is self-contained; relative links are optional paths into the project. No supervisor, roll number, institutional logo or evaluation date was supplied. Do not invent them.

## 1. Abstract and research question

Automatic music transcription (AMT) converts recorded sound into a machine-readable description of notes. Unlike pitch tracking for a single voice, piano transcription must identify simultaneous pitches, determine when each starts and stops, and distinguish a new key strike from an existing note's harmonics. Collecting precisely aligned audio and labels requires time or specialist instruments. This project tests whether learning structure from audio without using note targets can reduce the amount of labelled data needed.

The system represents four seconds of sound as a sequence of spectral frames with an additional energy channel. An encoder learns to reconstruct masked intervals. Its weights initialise a Transformer that predicts discrete note attributes through an autoregressive decoder. The control uses the same architecture without pretraining. Two spectral representations and three label budgets produce six matched pairs. All reported model experiments use synthetic triads; a separate MAESTRO data path has been tested with local fixtures, not with the full corpus.

The results distinguish learning a regular output pattern from recognising pitch. The most accurate teacher-forced model predicted 563 of 1,020 test targets correctly, including every onset and duration token, but just nine of 252 pitch tokens. The best freely decoded note score came from a different model. A plausible explanation is that the generator's rigid timing lets the decoder learn the order of events without adequately using the acoustic evidence. A shuffled-audio control would test that explanation; it has not been run.

### Research design

- **Primary question:** At a fixed label budget and feature representation, does pretraining increase held-out note F1?
- **Secondary question:** Does a logarithmic frequency grid help more than a mel representation at the same input width?
- **Hypothesis, not conclusion:** Masked prediction might teach the encoder recurring spectral patterns, especially useful when annotation is scarce. The competing explanation is that reconstructing energy and timbre does not require separating simultaneous pitches.
- **Independent variables:** input representation, encoder initialisation, fraction of training performances whose labels enter supervised optimisation.
- **Primary outcome:** macro note F1 under pitch and onset matching. Secondary outcomes: precision, recall, offset-aware F1, frame F1, teacher-forced token accuracy, cross-entropy and reconstruction MSE.
- **Controls:** same generation seed, split, token vocabulary, architecture, optimiser settings, validation rule and greedy decoding. SSL has additional computation; this is not a compute-matched comparison. Smaller subsets also give fewer updates per epoch.
- **Contribution:** an inspectable experimental implementation, controlled comparisons, checkpointed inference and an analysis of failure modes. No claim of a new Transformer architecture, a state-of-the-art result or a proven reduction in annotation cost.

## 2. Numbers to use on the main slides

| Question | Answer | Correct interpretation |
|---|---|---|
| What was trained? | 1,073,275 parameters | Base encoder–decoder in each measured run |
| How many experiments? | 12 supervised + 2 SSL + 1 sanity check | 15 checkpoint files, not 15 independent trials |
| How much audio? | 72 × 4 seconds = 288 seconds | 4 min 48 s of synthetic signals; 48/12/12 train/validation/test |
| Best test note F1? | **0.126984 = 12.70%** | CQT, scratch, 100% labels; not classification accuracy |
| Highest test token accuracy? | **55.20%** | CQT, pretrained, 100%, correct prefix supplied; not note accuracy |
| Best SSL improvement? | **+0.92 percentage points** | Log-mel, 25% labels, F1 8.62% → 9.54% |
| How often did SSL help? | 1 of 6 comparisons | Single seed. No significance or generalisation claim |
| Does the code work? | 36 tests passed; all 15 checkpoint hashes matched | Software verification, not evidence of high predictive quality |
| Real MAESTRO accuracy? | **Not measured** | No MAESTRO training, test predictions or benchmark ranking |

### What the output means

A note event stores MIDI pitch, onset in seconds, offset in seconds and velocity. Duration is offset minus onset. MIDI records performance instructions, not recorded sound. A synthesiser determines playback timbre. This project does not infer a printed score with key, time signature, bar lines, enharmonic spelling, hand assignment or pedal marks. It does not separate instruments, transcribe vocals or generate an accompaniment. Potential applications include editable piano-roll drafts, practice feedback and music indexing, but the measured accuracy does not justify unattended use.

## 3. System walkthrough and diagram

```text
                  Four-second mono audio · 16 kHz · 64,000 samples
                                          |
                    log-mel OR constant-Q power + log-RMS envelope
                                          |
                    201 frames × 129 channels · train-only scaling
                                          |
            +-----------------------------+----------------------------+
            |                                                          |
 A. Pretraining (optional)                                  B. Supervised learning
 project frames → hide spans                                projected full frames
 bidirectional Transformer encoder    -- weights only -->   Transformer encoder
 linear 129-channel regression head                         cross-attention ↑
 masked MSE vs original features                            causal Transformer decoder
 discard regression head                                    ↑ gold prefix in training
                                                            ↓ 507 next-token logits
                                                           greedy loop at inference
                                                                      |
                                              validate groups → note events → MIDI
```

**Diagram instructions:** show two alternative spectral front ends, not two concatenated spectrograms. Use a dashed arrow for transferred weights. The baseline bypasses stage A. Show reference MIDI feeding the training targets and evaluation, never the inference input. Distinguish acoustic frames, which occur regularly, from output tokens, which represent a variable number of events.

**One example through the network:** a four-second clip contains seven three-note chords. Its 21 events become 84 attribute tokens plus beginning and end markers. A teacher-forced batch of eight uses audio [8,201,129], encoder memory [8,201,128], stored targets [8,86], decoder inputs [8,85] and logits [8,85,507]. A mask for feature padding is [8,201]. At deployment, only the beginning marker is supplied initially; subsequent inputs are the model's own predictions.

## 4. Data, labels and split integrity

### 4.1 What generated the reported numbers

| Split | Performance indices | Clips | Seconds | Notes | Purpose |
|---|---|---:|---:|---:|---|
| Training | 0–47 | 48 | 192 | 1,008 | Fit scalers, pretrain, select labelled subsets |
| Validation | 48–59 | 12 | 48 | 252 | Select checkpoint by cross-entropy |
| Test | 60–71 | 12 | 48 | 252 | Report generalisation within the generator |
| Total | 0–71 | 72 | 288 | 1,512 | One four-second clip per performance |

The synthetic source is procedural, not a collection of piano recordings. Each performance uses a NumPy generator seeded by 42 + 7919 × index. Seven chord attacks begin at 0.20 s, spaced 0.55 s apart. Each root is in MIDI 48–72; the added intervals are four and seven semitones. The generator therefore uses only major triads and a much narrower range than the 88-key vocabulary. Root selection combines performance index, chord position and a random integer from 0 through 4. Durations cycle through 420, 450 and 480 ms. Velocities vary deterministically from 55 through 119.

For pitch p, frequency is **440 × 2^((p−69)/12) Hz**. Each tone combines its fundamental with a second harmonic at one quarter amplitude. It has a 15 ms linear attack and exponential decay exp(−1.4t), scaled by velocity/127. Gaussian noise has standard deviation 0.002. Peaks above 0.95 are rescaled. Real piano recordings have much richer harmonics, variable rhythms, resonances, pedals and microphone effects.

**Leakage control.** Restarting performance indices in each split could produce identical content under different names. The revised generator advances indices across all splits. The handoff audit checked that the 72 full waveform byte strings and 72 complete note lists were each unique. That does not imply independent musical styles or unseen chord types. The historical December 25 runs used a different generator and are excluded throughout.

**Label budgets.** Shuffle distinct training performance IDs deterministically with seed 42, take the first max(1, round(N × fraction)), then retain every clip of the chosen performances. This gives nested subsets of 48, 12 and 5 performances (1,008, 252 and 105 notes). “10%” actually means 5/48 = 10.42%. Both arms use the full training split for feature statistics; only the SSL arm additionally learns a reconstruction task on those 48 clips. Labels exist in the synthetic files but are not used in the SSL loss. No additional unlabeled corpus was used.

### 4.2 MAESTRO: intended real-data path, not the measured dataset

[Official MAESTRO v3 dataset description and split statistics](https://magenta.tensorflow.org/datasets/maestro). The corpus pairs Yamaha Disklavier piano recordings with MIDI at approximately 3 ms alignment. The official split keeps different performances of a composition together. Original audio is stereo, 44.1–48 kHz. The full archive is about 101 GB compressed. MIDI alone cannot supply the required acoustic input.

| Official v3 split | Performances | Hours | Notes, millions |
|---|---:|---:|---:|
| Train | 962 | 159.2 | 5.66 |
| Validation | 137 | 19.4 | 0.64 |
| Test | 177 | 20.0 | 0.74 |
| Official total | 1,276 | 198.7 | 7.04 |

These are publisher statistics, not data processed here. Split hours are independently rounded. Do not mix v2 and v3 counts or compare the synthetic F1 directly with published MAESTRO F1.

### 4.3 Detailed guide to [maestro.py](src/data/maestro.py) and its callers

| Component | Input → output | Behaviour and edge cases |
|---|---|---|
| MaestroEntry | CSV row → frozen record | Split, MIDI/audio paths, duration, composer, title and optional year. It represents metadata, not loaded sound. |
| load_maestro_metadata | Path → list of entries | UTF-8 with optional BOM; CSV DictReader. Requires split, midi_filename and audio_filename columns. Missing columns raise ValueError. Empty duration becomes 0.0, missing composer/title empty strings, missing year None. |
| pair_entries | Root + entries → present, missing | Both relative files must exist. Reports unavailable pairs rather than constructing false labels. Does not itself verify alignment or file integrity. |
| load_midi_notes | MIDI path → sorted events | pretty_midi reads notes from every instrument. Sort by onset then pitch. Uses key start/end and velocity; pedal controller data are not applied to extend note ends. |
| load_audio | Sound file → float32 mono vector | SoundFile reads samples. Stereo channels are averaged. If rates differ, SciPy resample_poly uses up=target/gcd and down=source/gcd. Example: 44,100→16,000 uses 160/441. |
| load_splits | Config + project root → split dictionary | Reads maestro-v3.0.0.csv under the chosen root, respects split names, checks selected pairs, rejects repeated audio or MIDI paths and missing splits. No silent synthetic fallback. |
| make_clips | Waveform + events → AudioClip records | Zero-pad final segment. Include onset in [start,end), subtract start, cap offset at end and drop events shorter than 20 ms after clipping. A note starting at exactly 4.0 s belongs to clip two. |
| ClipDataset / collate | Clips → model batches | Precompute features, scale with training statistics, encode events. Right-pad variable sequences; true in the feature mask means ignore. PAD token is zero. |

The default MAESTRO configuration selects the **first one performance per split**, not a random or full benchmark. All label budgets then select the same training performance. Loading a long corpus eagerly retains waveforms and features in RAM. Scaling requires a lazy clip index, streaming or cached features, online training statistics, memory profiling and adequate compute. An integration test writes a miniature CSV, stereo WAV and MIDI for each split; this validates plumbing, not real music quality. Clip boundaries lose sustained tails; zeros in a padded last clip are treated as waveform content, not automatically excluded by the batch mask.

## 5. Signal processing: what the model hears

### Sampling and windowing

At 16,000 samples/s the Nyquist frequency is 8,000 Hz. A 1,024-sample window spans 64 ms; a 320-sample hop advances by 20 ms, or 50 steps/s. Adjacent windows overlap by 704 samples (68.75%). The centred analysis includes time zero and the final boundary, so T = 1 + floor(64,000/320) = 201. There are 200 time intervals, not 201 independent 20 ms slots. The one-sided FFT has 513 bins spaced 15.625 Hz apart. Bin spacing is not the same thing as the ability to resolve two nearby tones.

### Log-mel path

1. Centre a Hann window on each frame. Reflect samples at the edges for ordinary clips. A window reduces discontinuities at the analysis boundary.
2. Compute the short-time Fourier transform: X[m,k] = Σₙ x[mH+n−N/2] w[n] exp(−j2πkn/N). Use power |X|², discarding phase.
3. Space triangular filters using m(f) = 2595 log₁₀(1+f/700), with inverse f(m) = 700(10^(m/2595)−1). This is the HTK-style frequency formula with Slaney-style area scaling 2/(right−left). There are 128 bands between 30 and 8,000 Hz.
4. For each band take ln(Σₖ filter[k] × power[k] + 10⁻⁶). This compresses dynamic range. It is natural log power, not a calibrated decibel level.

### Constant-Q path

Musical intervals correspond to frequency ratios: an octave doubles frequency. Set r = (8000/30)^(1/128), fᵢ = 30 rⁱ for i=0…127. The upper endpoint is exclusive. The ratio Q ≈ 1/(r−1) is constant. A low-frequency bin needs more time to observe enough cycles; high bins can use shorter windows. The implementation sets radius = max(1, round(16000/[2fᵢ(r−1)])), takes an odd-length Hann window normalised by its sum, and projects samples onto cosine and sine at fᵢ. Log power is ln(cosProjection² + sinProjection² + 10⁻⁶). Frames are zero-padded at the edges and evaluated on the same hop grid.

This is direct kernel evaluation, not a call to librosa or an FFT-derived mel bank. The configuration reuses the name n_mels for the number of CQT bins. This grid gives about 15.88 bins per octave, **not** one bin per piano key. Comparing front ends also changes window length, edge handling and spectral scaling. Both retain 129 channels.

### Amplitude envelope and scaling

The exploratory notebook investigates amplitude envelopes. A peak envelope uses max |x| within a frame. The actual network uses **log RMS**, not peak amplitude: ½ ln(mean(x²) + 10⁻¹²) over a centred 1,024-sample rectangular frame. RMS measures local signal energy and helps expose attacks; by itself it cannot identify the notes in a chord. The same channel is appended to either spectrum. For each channel, fit μ and sample standard deviation σ on concatenated training frames, then use (x−μ)/max(σ,10⁻⁵) everywhere. Saved supervised checkpoints include these statistics. No envelope-removal experiment establishes its independent benefit.

## 6. Turning note events into a language

For each clip, sort notes by (onset, pitch). Emit BOS, four tokens per representable note, then EOS. Simultaneous pitches share an onset bin and are serialised low to high. Sorting removes arbitrary permutations of the same chord.

| Attribute | Token IDs inclusive | Count | Encoding |
|---|---:|---:|---|
| PAD / BOS / EOS | 0 / 1 / 2 | 3 | Padding, beginning, end |
| Pitch | 3–90 | 88 | 3 + MIDI pitch − 21; outside 21–108 excluded |
| Onset | 91–290 | 200 | 91 + quantised local start |
| Duration | 291–490 | 200 | 291 + quantised length |
| Velocity | 491–506 | 16 | 491 + floor(velocity/8), clamped |
| **Total** | **0–506** | **507** | One shared categorical vocabulary |

Time index = clamp(round(seconds/0.02),0,199). Interior rounding error is at most 10 ms per time attribute. Near the upper boundary the maximum represented value is 3.98 s, so clipping can exceed 10 ms. Offsets add onset and duration errors. A decoded duration is at least one bin. Velocity is restored at the centre of its bin; velocity is not an exact loudness measurement.

**Worked single-event example:** MIDI pitch 60, onset 0.50 s, offset 1.00 s, velocity 80 → [BOS,42,116,316,501,EOS] = [1,42,116,316,501,2]. Decoding returns pitch 60, start 0.50, end 1.00 and velocity 84. This is a quantisation illustration, not a measured prediction.

The target limit keeps whole events only: floor((limit−2)/4) gives 63 notes at 256 tokens and 127 at 512. Actual synthetic sequences have 21 notes. Greedy inference is not grammar-constrained. The parser skips misplaced tokens, stops at EOS, requires a valid four-token group and sorts emitted events. It cannot repair an incorrect but well-formed pitch. Dense passages may lose labels to truncation.

## 7. Transformer architecture and parameter accounting

The encoder sees the complete clip in both temporal directions. The decoder looks only at earlier output positions, while cross-attention can use the entire audio memory. This is an offline model, not a demonstrated streaming transcriber. The underlying attention mechanism follows [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762).

**Scaled dot-product attention:** Attention(Q,K,V) = softmax(QKᵀ/√dₖ + mask)V. Queries express what a position needs, keys determine relevance and values supply information. Scaling controls the magnitude of attention logits. In encoder self-attention Q,K,V come from frame representations. In decoder cross-attention Q comes from the decoder and K,V from audio memory. Four heads of width 32 jointly form a 128-dimensional representation in the measured model.

**Position and layers.** Fixed positions use sin(pos/10000^(2i/d)) and cos(pos/10000^(2i/d)) for alternating dimensions. They are buffers, not trainable parameters; the table holds 4,096 positions. Each encoder block uses pre-layer normalisation, multi-head self-attention, residual connections and a two-linear-layer ReLU feed-forward subnetwork. Decoder blocks add cross-attention. Both stacks have a final layer norm. The token embedding is scaled by √d. The PAD row starts at zero. The output projection is separate from the input embedding.

| Setting | Measured CPU configuration | Larger MAESTRO design, not trained here |
|---|---:|---:|
| Input / vocabulary | 129 / 507 | 129 / 507 |
| Width d / feed-forward width | 128 / 512 | 256 / 1,024 |
| Encoder + decoder blocks | 2 + 2 | 4 + 4 |
| Attention heads / head width | 4 / 32 | 8 / 32 |
| Dropout | 0.10 | 0.10 |
| Max tokens | 256 | 512 |
| SSL epochs / supervised maximum | 12 / 25 | 20 / 30 |
| Learning rate, both stages | 0.001 | 0.0003 |
| Batch size / weight decay | 8 / 0.01 | 8 / 0.01 |
| Early stopping patience | 8 | 6 |
| Label smoothing | 0 | 0 |

### Parameter counts verified by instantiating both configurations

| Component | Measured model | Larger design |
|---|---:|---:|
| Input projection | 16,640 | 33,280 |
| Learned mask vector | 128 | 256 |
| Encoder blocks | 396,544 | 3,159,040 |
| Encoder final norm | 256 | 512 |
| Token embedding | 64,896 | 129,792 |
| Decoder blocks | 529,152 | 4,213,760 |
| Decoder final norm | 256 | 512 |
| Output head | 65,403 | 130,299 |
| Positional tables | 0 | 0 |
| **Base total** | **1,073,275** | **7,667,451** |

A biased linear map a→b has ab+b parameters. One attention module has 4d²+4d parameters for Q, K, V and output. A feed-forward pair contributes 2d·d_ff + d_ff + d. Each layer norm adds 2d. An encoder block has one attention module and two norms; a decoder block has two attention modules and three norms. Example: the measured output layer has 128×507+507 = 65,403 parameters.

**Pretraining accounting:** the transferred input projection, mask vector, encoder and final encoder norm sum to 413,568 parameters. The temporary 128→129 head adds 16,641. Thus 430,209 parameters lie on the SSL prediction path; the wrapper contains 1,089,916 including the inactive decoder. The saved SSL base model excludes the regression head. The base count includes the mask vector even when no supervised positions are masked. FP32 base weights alone occupy 4,293,100 bytes (~4.09 MiB); optimiser state and metadata make checkpoints larger.

Encoder attention has a T² score grid per head; decoder self-attention has L² and cross-attention LT. The current greedy loop recomputes the decoder prefix rather than caching keys and values. Parameter count alone is not a speed measurement.

## 8. Learning and inference

### 8.1 Sanity check

Eight training clips are reused for 80 AdamW steps at learning rate 0.003. Cross-entropy falls from 6.288718 to 0.019575. Random uniform predictions would give ln(507) ≈ 6.23. This check shows that gradients can fit one fixed batch. It does not estimate performance on new examples. The check records whether loss decreased, not whether a formal target score was reached.

### 8.2 Masked feature prediction

Project frames to d dimensions. Replace selected vectors with a learned mask embedding before adding positions. Sample contiguous five-frame spans (100 ms on the hop grid) until approximately 30% coverage: round(201 × 0.30) = 60 frames targeted. Overlap is allowed; the final span may overshoot. Ignore padded positions. Predict all 129 channels from the encoder using a temporary linear head.

**Loss:** L_SSL = Σ over masked frames and channels (prediction−target)² / (number of masked frames × 129). Only masked positions contribute. The target comes from the original normalised audio features, not MIDI. Contiguous masking makes copying the immediately adjacent frame harder, though overlapping windows still share information. Transfer the final encoder-side weights; discard the head and initialise a fresh supervised decoder. The encoder is fine-tuned, not frozen.

### 8.3 Supervised objective

Given frames X and tokens y, model P(y|X) = ∏ₜ P(yₜ | previous tokens, X). During teacher forcing, the input is the reference sequence excluding its last token; the target excludes BOS. Minimise average negative log probability of the correct next token, ignoring PAD. EOS is scored. Both main stages use AdamW, gradient norm clipping at 1.0 and fixed learning rates. There is no scheduled sampling or beam search in these runs.

Training uses seed 42 for model initialisation and loader shuffling; the masking generator uses 43. At 48/12/5 labelled clips there are 6/2/1 supervised batches per epoch. Keep a copy when validation loss improves by more than 10⁻⁶. Stop after eight consecutive non-improvements or 25 epochs, then restore the best weights. Saved optimiser state may correspond to the last epoch rather than the restored weights; use these checkpoints for inference, not exact training resumption. Test note F1 is reported after selection. Comparing all 12 test outcomes is descriptive, not an independent confirmation of a winner.

### 8.4 Inference and export

Read a local recording, downmix and resample, cut non-overlapping windows, skip completely zero windows, apply the checkpoint scaler and encode. Start at BOS, select the largest next-token logit, append it and repeat until EOS or the length limit. Parse events, shift by window start, cap at the recording end and discard very short results. The exporter writes one piano track (program 0), velocities 1–127 and a minimum note length of 20 ms. It does not merge ties across windows. The training labels clip at window boundaries; a generated onset plus duration can exceed a window because the parser does not enforce the sum. The standalone exporter caps at the recording end, not every internal boundary.

## 9. How performance is measured

**Use two distinct slides for note F1 and token accuracy.** A correct duration following a gold prefix is much easier than discovering an entire note from sound. The model is not a 55%-accurate piano transcriber.

- Convert pitches from MIDI numbers to Hz. Use [mir_eval transcription matching](https://mir-eval.readthedocs.io/latest/api/transcription.html) to match predicted and reference notes one-to-one within 50 ms of onset and 50 cents of pitch. A semitone is 100 cents; integer MIDI estimates therefore need the same key. Onset-only F1 still requires pitch.
- With offsets enabled the end time must also be within max(50 ms, 20% of reference duration). A 450 ms reference allows 90 ms. Neither note metric scores velocity.
- TP = matched notes; FP = unmatched estimates; FN = unmatched references. Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN). The code returns 1 for two empty sets and 0 when just one is empty.
- Frame F1 uses a Boolean time × 88-key piano roll. Each note activates floor(onset/hop) through ceil(offset/hop) exclusive, clipped to the roll. It measures overlap across active time–pitch cells, not just attacks. It uses 200 steps per four seconds, unlike the 201 centred acoustic frames.
- Compute metrics per clip, then average clips equally. Reported macro F1 need not equal the harmonic mean of averaged precision and recall. Each synthetic clip has 21 references, so total matches can be recovered as round(252 × macro recall). This shortcut is invalid for unequal reference counts.
- Token accuracy = correct argmax next-token predictions / non-PAD targets under the **correct prior tokens**. Each test sequence has 84 attribute targets and one EOS. Across 12 clips that is 1,020 targets. Test token scores below were measured separately from the saved checkpoints during this handoff; the original run summaries report decoded metrics. No sequence-level exact-match score was recorded.

## 10. Complete experiment results

Mel = log-mel with log RMS. CQT = constant-Q with log RMS. Scratch = supervised from random initialisation. SSL = supervised after masked pretraining. All scores except explicit percentages are on a 0–1 scale; loss values are not percentages. Tables use unrounded inputs for calculations.

### 10.1 Test results: free-running greedy decoding

| Input | Labels | Init | P | R | Note F1 | Offset P | Offset R | Offset F1 | Frame F1 | Predicted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CQT | 100% | Scratch | 0.1270 | 0.1270 | 0.1270 | 0.1270 | 0.1270 | 0.1270 | 0.1330 | 252 |
| CQT | 100% | SSL | 0.0913 | 0.0913 | 0.0913 | 0.0913 | 0.0913 | 0.0913 | 0.0995 | 252 |
| CQT | 25% | Scratch | 0.1225 | 0.1032 | 0.1118 | 0.1225 | 0.1032 | 0.1118 | 0.1102 | 215 |
| CQT | 25% | SSL | 0.0754 | 0.0754 | 0.0754 | 0.0754 | 0.0754 | 0.0754 | 0.0783 | 252 |
| CQT | 10% | Scratch | 0.0994 | 0.0714 | 0.0830 | 0.0994 | 0.0714 | 0.0830 | 0.0812 | 176 |
| CQT | 10% | SSL | 0.0920 | 0.0714 | 0.0804 | 0.0920 | 0.0714 | 0.0804 | 0.0788 | 196 |
| Mel | 100% | Scratch | 0.0992 | 0.0992 | 0.0992 | 0.0992 | 0.0992 | 0.0992 | 0.1033 | 252 |
| Mel | 100% | SSL | 0.0794 | 0.0794 | 0.0794 | 0.0794 | 0.0794 | 0.0794 | 0.0831 | 252 |
| Mel | 25% | Scratch | 0.0895 | 0.0833 | 0.0862 | 0.0895 | 0.0833 | 0.0862 | 0.0900 | 234 |
| Mel | 25% | SSL | 0.0957 | 0.0952 | 0.0954 | 0.0957 | 0.0952 | 0.0954 | 0.0983 | 250 |
| Mel | 10% | Scratch | 0.1123 | 0.0794 | 0.0929 | 0.1123 | 0.0794 | 0.0929 | 0.0904 | 168 |
| Mel | 10% | SSL | 0.1000 | 0.0714 | 0.0833 | 0.1000 | 0.0714 | 0.0833 | 0.0806 | 181 |

### 10.2 Matched differences and error counts

| Input | Labels | Scratch F1 | SSL F1 | SSL minus scratch (pp) | Scratch TP/FP/FN | SSL TP/FP/FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CQT | 100% | 0.1270 | 0.0913 | -3.57 | 32/220/220 | 23/229/229 |
| CQT | 25% | 0.1118 | 0.0754 | -3.64 | 26/189/226 | 19/233/233 |
| CQT | 10% | 0.0830 | 0.0804 | -0.26 | 18/158/234 | 18/178/234 |
| Mel | 100% | 0.0992 | 0.0794 | -1.98 | 25/227/227 | 20/232/232 |
| Mel | 25% | 0.0862 | 0.0954 | 0.92 | 21/213/231 | 24/226/228 |
| Mel | 10% | 0.0929 | 0.0833 | -0.96 | 20/148/232 | 18/163/234 |

**Worked interpretation:** for the CQT scratch full-label run, 32 matches, 220 false positives and 220 false negatives give 32/252 = 0.126984 recall. It predicted the correct total number of notes, but most were unmatched. For the same setting with SSL, only 23 matched. The counts show mismatches, not a causal separation of pitch and timing errors.

### 10.3 Test results: teacher-forced diagnostic

Each attribute column is **correct out of 252**. EOS is out of 12. CE is cross-entropy in natural-log units. The audit used a single batch of all 12 test clips, evaluation mode, saved normalisation and no gradient tracking.

| Input | Labels | Init | Correct / 1020 | Accuracy | Pitch | Onset | Duration | Velocity | EOS | CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CQT | 100% | Scratch | 549 | 53.82% | 13 | 252 | 252 | 20 | 12 | 1.4458 |
| CQT | 100% | SSL | 563 | 55.20% | 9 | 252 | 252 | 38 | 12 | 1.4248 |
| CQT | 25% | Scratch | 540 | 52.94% | 7 | 252 | 252 | 17 | 12 | 1.6165 |
| CQT | 25% | SSL | 534 | 52.35% | 8 | 252 | 252 | 10 | 12 | 1.5913 |
| CQT | 10% | Scratch | 514 | 50.39% | 3 | 244 | 252 | 3 | 12 | 2.3628 |
| CQT | 10% | SSL | 508 | 49.80% | 2 | 242 | 252 | 0 | 12 | 2.2957 |
| Mel | 100% | Scratch | 542 | 53.14% | 11 | 252 | 252 | 15 | 12 | 1.4499 |
| Mel | 100% | SSL | 559 | 54.80% | 7 | 252 | 252 | 36 | 12 | 1.4316 |
| Mel | 25% | Scratch | 541 | 53.04% | 9 | 252 | 252 | 16 | 12 | 1.6128 |
| Mel | 25% | SSL | 536 | 52.55% | 10 | 252 | 252 | 10 | 12 | 1.5898 |
| Mel | 10% | Scratch | 511 | 50.10% | 2 | 242 | 252 | 3 | 12 | 2.3529 |
| Mel | 10% | SSL | 517 | 50.69% | 2 | 248 | 252 | 3 | 12 | 2.2669 |

**Why the gap is so large:** for full-label CQT + SSL, 252 onset + 252 duration + 12 EOS = 516 correct targets before counting pitch or velocity. These three categories alone account for 50.59% of all targets. Only 9/252 = 3.57% of pitch positions were right and 38/252 = 15.08% of velocity positions were right. Total = 563/1,020 = 55.20%. Teacher forcing scores the pitch at a specific sequence position. Free-running note matching can pair a pitch with any eligible reference in the chord irrespective of its serial order. The two counts are not interchangeable.

### 10.4 Validation results: free-running decoding

| Input | Labels | Init | P | R | Note F1 | Offset P | Offset R | Offset F1 | Frame F1 | Predicted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CQT | 100% | Scratch | 0.1151 | 0.1151 | 0.1151 | 0.1151 | 0.1151 | 0.1151 | 0.1235 | 252 |
| CQT | 100% | SSL | 0.1111 | 0.1111 | 0.1111 | 0.1111 | 0.1111 | 0.1111 | 0.1195 | 252 |
| CQT | 25% | Scratch | 0.0780 | 0.0675 | 0.0723 | 0.0780 | 0.0675 | 0.0723 | 0.0739 | 222 |
| CQT | 25% | SSL | 0.0675 | 0.0675 | 0.0675 | 0.0675 | 0.0675 | 0.0675 | 0.0702 | 222 |
| CQT | 10% | Scratch | 0.1056 | 0.0714 | 0.0850 | 0.1056 | 0.0714 | 0.0850 | 0.0820 | 170 |
| CQT | 10% | SSL | 0.0916 | 0.0714 | 0.0802 | 0.0916 | 0.0714 | 0.0802 | 0.0780 | 195 |
| Mel | 100% | Scratch | 0.1151 | 0.1151 | 0.1151 | 0.1151 | 0.1151 | 0.1151 | 0.1206 | 252 |
| Mel | 100% | SSL | 0.0992 | 0.0992 | 0.0992 | 0.0992 | 0.0992 | 0.0992 | 0.1020 | 252 |
| Mel | 25% | Scratch | 0.0911 | 0.0833 | 0.0870 | 0.0911 | 0.0833 | 0.0870 | 0.0894 | 221 |
| Mel | 25% | SSL | 0.1005 | 0.0992 | 0.0998 | 0.1005 | 0.0992 | 0.0998 | 0.1018 | 250 |
| Mel | 10% | Scratch | 0.1246 | 0.0833 | 0.0998 | 0.1246 | 0.0833 | 0.0998 | 0.0961 | 164 |
| Mel | 10% | SSL | 0.0976 | 0.0754 | 0.0850 | 0.0976 | 0.0754 | 0.0850 | 0.0830 | 194 |

### 10.5 Checkpoint selection and training diagnostics

Epoch indices below are **zero-based**. “Run” is the actual count of completed epochs. Training metrics are accumulated during the selected epoch, not recomputed after restoration. Seconds are the runner's per-arm timers, not isolated hardware benchmarks or inference latency.

| Input | Labels | Init | Clips | Best index | Run | Train CE | Val CE | Train token acc. | Val token acc. | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CQT | 100% | Scratch | 48 | 7 | 16 | 1.4329 | 1.4865 | 56.52% | 52.25% | 78.7 |
| CQT | 100% | SSL | 48 | 8 | 17 | 1.4016 | 1.4618 | 56.32% | 52.55% | 36.6 |
| CQT | 25% | Scratch | 12 | 19 | 25 | 1.3352 | 1.7020 | 61.96% | 51.86% | 27.1 |
| CQT | 25% | SSL | 12 | 19 | 25 | 1.3444 | 1.6582 | 60.78% | 52.35% | 15.6 |
| CQT | 10% | Scratch | 5 | 24 | 25 | 1.5039 | 2.3721 | 70.12% | 49.02% | 18.2 |
| CQT | 10% | SSL | 5 | 24 | 25 | 1.4913 | 2.3321 | 69.41% | 49.22% | 14 |
| Mel | 100% | Scratch | 48 | 7 | 16 | 1.4356 | 1.4906 | 56.54% | 51.76% | 39.8 |
| Mel | 100% | SSL | 48 | 8 | 17 | 1.4045 | 1.4732 | 56.08% | 52.35% | 81.4 |
| Mel | 25% | Scratch | 12 | 19 | 25 | 1.3517 | 1.6932 | 60.88% | 52.16% | 50.5 |
| Mel | 25% | SSL | 12 | 19 | 25 | 1.3447 | 1.6534 | 61.57% | 52.35% | 28.2 |
| Mel | 10% | Scratch | 5 | 24 | 25 | 1.5200 | 2.3607 | 68.47% | 48.73% | 22.9 |
| Mel | 10% | SSL | 5 | 24 | 25 | 1.4934 | 2.2790 | 68.47% | 50.20% | 19 |

### 10.6 SSL reconstruction and sanity check

| Input | Epochs | Initial MSE | Final MSE | Relative decrease | Timer (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CQT | 12 | 1.1064 | 0.8835 | 20.15% | 35.4 |
| Mel | 12 | 1.1184 | 0.5494 | 50.88% | 16.7 |

| Epoch index | Mel MSE | CQT MSE |
| --- | ---: | ---: |
| 0 | 1.1184 | 1.1064 |
| 1 | 1.0262 | 1.0437 |
| 2 | 1.0309 | 1.0665 |
| 3 | 0.9655 | 1.0146 |
| 4 | 0.9253 | 0.9912 |
| 5 | 0.8114 | 0.9619 |
| 6 | 0.6888 | 0.9412 |
| 7 | 0.6325 | 0.9165 |
| 8 | 0.6140 | 0.9149 |
| 9 | 0.5811 | 0.8820 |
| 10 | 0.5621 | 0.8928 |
| 11 | 0.5494 | 0.8835 |

The reconstruction objective improved for both front ends, but lower MSE did not consistently transfer to better transcription. The targets differ between front ends; their MSE values are not measures of pitch quality. The overfit check is separate from both SSL histories.

## 11. What the evidence supports

1. **Pitch is the clearest measured weakness.** In the teacher-forced audit the best pitch count was 13/252, despite reliable timing attributes. All 12 models got every duration token correct. Fixed chord timing and repeating durations make position-based shortcuts plausible.
2. **Pretraining was not reliably beneficial.** At 25% labels, Mel improved from 0.0862 to 0.0954. The other five paired differences were negative. One positive change is not proof of sample efficiency.
3. **The front end interacts with training.** CQT scratch beat Mel scratch at 100% and 25% but not at 10%. At 100%, its advantage was 2.78 percentage points. Do not claim CQT universally wins.
4. **Offset scoring did not further reduce the test results.** Reference durations vary by just 60 ms, smaller than even the shortest reference's 84 ms tolerance. Equal scores on these fixtures do not demonstrate realistic sustain estimation.
5. **Validation loss and application quality answer different questions.** Teacher forcing rewards all token types; a model can reduce CE by predicting easy timing tokens without recovering more pitches. A lower loss need not imply higher decoded F1.
6. **Uncertainty is substantial.** Only one seed, 12 test clips, one generator and highly related note events. No confidence intervals, repeated-seed estimates, real piano trials or listening study. External systems were not trained or scored in this experiment.

### Proposed experiments, in priority order

| Next question | Controlled change | What would be informative? |
|---|---|---|
| Does the model listen? | Shuffle audio across clips while keeping targets; compare against unshuffled predictions and a decoder-only control | Little change would support a timing shortcut |
| Is pitch learning starved? | Vary chord types, inversions, rhythm, rests, dynamics, polyphony and timbre; report accuracy by attribute | Pitch gains without relying on fixed schedules |
| Does the decoder cause errors? | Compare greedy decoding with type-constrained decoding; log invalid groups, early EOS and duplicate notes | Distinguish malformed syntax from acoustic mistakes |
| Can SSL help at scale? | Pretrain on more diverse training-only material; match optimiser steps and sweep mask span | Repeat paired runs across seeds; report paired differences and uncertainty |
| Does it transfer to piano? | Use official MAESTRO splits, lazy feature caching, pedal-aware targets and boundary handling | Report a separate real-audio table and error analysis |
| Which feature matters? | Compare each front end with and without RMS under identical budgets | Isolate the contribution of the envelope |

## 12. Suggested presentation: 14 slides for about 10 minutes

| # | Slide headline | Visual and speaking point |
|---|---|---|
| 1 | Can a model learn to transcribe from less labelled audio? | Title, student and institution. Open with the difference between hearing a chord and naming every key. |
| 2 | A recording is not a score | Waveform → labelled rectangles on a piano roll. Define pitch, onset, duration and velocity. |
| 3 | Why existing approaches matter | Compare frame labelling, event generation and masked pretraining. Cite Onsets and Frames, MT3 and the Transformer paper. |
| 4 | One question, six fair comparisons | Draw a 2 × 3 grid for representation and label budget, each cell containing scratch vs SSL. Explain the extra SSL compute. |
| 5 | What we actually trained on | Show 48/12/12 and 288 seconds. Place MAESTRO in a separate future-benchmark box. |
| 6 | Two ways to represent sound | Show fixed vs variable windows, then a shared RMS channel. Annotate 64,000 → 201 × 129. |
| 7 | Each note becomes four tokens | Walk through the single event in section 6. Explain why 507 is vocabulary size, not sequence length. |
| 8 | The encoder listens; the decoder predicts | Use section 3 diagram. Emphasise 2+2 blocks, 4 heads, width 128 and 1.073M parameters. |
| 9 | Hide 100 ms spans and predict the missing features | Draw a masked strip and plot section 10.6. State that improving reconstruction is not the same as reading pitches. |
| 10 | How a note earns credit | Visualise ±50 ms around a reference onset; explain pitch matching and the stricter offset condition. |
| 11 | Scratch training won five comparisons | Grouped bar chart from section 10.2. Point out the one Mel 25% exception. |
| 12 | Why 55.20% token accuracy can coexist with poor transcription | Plot 9, 252, 252 and 38 out of 252 for CQT SSL 100%. Explain correct prefixes and repetitive timing. |
| 13 | A working demo with visible mistakes | Compare a held-out reference and predicted piano roll. Use the same run and clip. Do not imply the MIDI is ground truth. |
| 14 | What we learned and how to test it next | Summarise weak pitch recognition, propose shuffled-audio control and a real-data evaluation. |

**Backup slides:** parameter arithmetic; full validation table; MAESTRO loader and split policy; token quantisation; transfer boundary; bibliography. Keep method names consistent. For a shorter talk combine 3+4, 6+7 and 8+9.

**Chart specifications.** Plot scratch and SSL in consistent contrasting colours. Group pairs by front end, then 100%, 25%, 10%. Start F1 bars at zero, label the scale explicitly (e.g. 0–0.15), and use one scale for both panels. Use a separate chart for token percentages. Label MSE curves as reconstruction loss, not accuracy. Use a footer reading “Synthetic triads · 12 test clips · one seed”. Mark any schematic spectrogram or piano roll as illustrative unless generated from the actual files. Do not fabricate screenshots or error bars.

**Opening script:** “A piano chord produces one waveform, but a useful transcription has to describe several keys at once. I wanted to know whether a model could first learn from the sound alone, then use fewer labelled examples to identify those keys. I tested that question by changing one training stage while keeping the transcription architecture fixed.”

**Closing script:** “The system can train, decode and export MIDI, but the results expose a gap between learning timing and recognising notes. Pretraining improved only one of six comparisons. The most useful next test is to shuffle audio between targets and see how much pitch recognition changes, before scaling to real piano recordings.”

## 13. Live demo and operational guide

Run from the project root. On the existing Windows setup the local environment is already populated. Activation is optional when using the explicit interpreter path.

```powershell
# Verify software and regenerate the comparison from existing summaries
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m scripts.compare results/recovered-mel-summary.json results/recovered-cqt-summary.json

# Re-evaluate an existing supervised checkpoint from its saved configuration
& .\.venv\Scripts\python.exe -m scripts.evaluate --run-id recovered-cqt-baseline-100pct

# Use a fresh output filename each time
& .\.venv\Scripts\python.exe -m scripts.transcribe checkpoints/recovered-cqt-baseline-100pct.pt checkpoints/example.wav checkpoints/presentation-demo.mid
```

[Example input](checkpoints/example.wav) is the first test clip saved as float WAV. The previously exported [example MIDI](checkpoints/example.mid) used the **Mel scratch 100%** checkpoint and contained 21 predicted notes. The command above instead uses CQT scratch 100%. Compare its output with the [same clip's reference](checkpoints/recovered-cqt-baseline-100pct-demo-reference.mid) and [saved CQT prediction](checkpoints/recovered-cqt-baseline-100pct-demo-predicted.mid). Open both MIDI tracks in a piano-roll editor using the same scale. Count aligned rectangles at matching pitches; do not judge by number of rectangles alone. Predictions for one clip are not the 12-clip average.

If copied elsewhere, the local checkpoints and WAV/MIDI files may be absent because they are ignored by Git. A manifest proves identity but cannot reconstruct the weights. Recreate the runs under new names, then use those IDs. For another recording substitute a local input path. Only supervised checkpoints with saved normalisation work for the transcription command. The command refuses an existing output file.

### Rebuild from a fresh environment

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install -e . --no-deps
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m scripts.run_experiment --prefix replication-mel
& .\.venv\Scripts\python.exe -m scripts.run_experiment --features cqt --prefix replication-cqt --skip-overfit
& .\.venv\Scripts\python.exe -m scripts.compare results/replication-mel-summary.json results/replication-cqt-summary.json
```

For a separate real-data pilot with an available local corpus, use the default YAML and a new prefix, e.g. `python -m scripts.run_experiment --config configs/default.yaml --prefix maestro-pilot`. Expected layout: data/maestro-v3.0.0/maestro-v3.0.0.csv plus relative year folders. This is a usage example, not a completed run.

**Recorded environment:** python = 3.11.9; platform = Windows-10-10.0.26200-SP0; numpy = 2.4.6; torch = 2.16.0+cpu; scipy = 1.17.1; pretty_midi = 0.2.11.post0; mir_eval = 0.8.2; soundfile = 0.14.0; torch_threads = 4; device = cpu. Hardware model, RAM, GPU throughput, energy, latency and real-time factor were not recorded. Dependencies have version ranges rather than a complete lockfile. Fixed seeds and four CPU threads improve repeatability; bitwise determinism across machines is not guaranteed.

## 14. Viva questions and concise answers

**Why use a Transformer rather than classify each frame?** It generates related note attributes in sequence and can attend to distant frames. The cost is sequential decoding and possible error propagation. No head-to-head frame-model experiment was performed.

**Is it truly self-supervised if the data have labels?** The pretext loss uses original audio features as targets and never compares against note labels. The second stage is supervised. The full system is not label-free.

**What transfers?** The acoustic input projection, learned mask vector, encoder blocks and final encoder norm. The reconstruction head is removed. A fresh decoder learns the event language.

**Why compare at 10%, 25% and 100%?** To test label efficiency. The percentages describe labelled training performances, not fractions of test data or the audio used for pretraining.

**Why not use ordinary accuracy on a piano roll?** Most key–time cells are silent. Predicting silence can give misleadingly high accuracy. Precision, recall and F1 focus on positive events.

**Why do we need both frame and note metrics?** Sustaining much of a correct note can earn frame credit while a late onset fails note matching. Conversely, a correct attack with a wrong length can pass onset-only evaluation.

**Why did loss fall while note F1 stayed low?** The loss rewards easy and difficult tokens alike, using correct prefixes. Decoded F1 requires matching both time and pitch after the model feeds back its own choices.

**Did the network overfit?** It intentionally memorised one batch in the sanity check. That alone does not diagnose the main runs. Compare training and validation histories; weak held-out pitch recognition can also indicate insufficient data or shortcuts.

**Why is there a 201st frame but no 201st onset class?** Centred windows include a boundary at exactly four seconds. Events beginning at that boundary belong to the next clip.

**Is CQT always better?** No. Its best result was higher, but the ordering changes with label budget and initialisation.

**Why not report MAESTRO numbers?** The project has a loader and a fixture test, not a completed official benchmark. The published corpus size is not the experiment size.

**What makes this different from MT3?** The project uses piano-only, fixed four-attribute groups and a small custom Transformer. It does not reproduce MT3's multitrack training or report its performance as a local baseline.

**What is the strongest defensible conclusion?** A functional AMT prototype exposed a measurable weakness in pitch recognition. The tested reconstruction objective did not consistently improve transcription on these synthetic clips.

## 15. Evidence map and implementation details

| Location | What to inspect |
|---|---|
| [Project overview](README.md) · [package definition](pyproject.toml) · [dependencies](requirements.txt) | Scope and installation. The import namespace amt maps to src. |
| [CPU settings](configs/smoke.yaml) · [larger design](configs/default.yaml) · [config helpers](src/config.py) | Configuration, seed, environment and hash |
| [Exploration notebook](Feature%20Engineering%20and%20Testing/amplitude_envelope.ipynb) | Earlier amplitude-envelope experiments with local paths; not required by training |
| [Synthetic source](src/data/synthetic.py) · [MAESTRO](src/data/maestro.py) · [split loader](src/data/__init__.py) | Data generation, metadata and pairing |
| [Clips](src/data/clips.py) · [dataset](src/data/dataset.py) | Boundaries, batching, label subsets |
| [Features](src/features/logmel.py) · [tokeniser](src/tokenisation/tokeniser.py) | Both spectral front ends, scaling, event grammar |
| [Network](src/models/seq2seq.py) · [SSL](src/train/ssl.py) · [loops](src/train/loops.py) | Model, masking, transfer, losses, stopping |
| [Checkpoints](src/train/checkpoint.py) · [metrics](src/eval/metrics.py) | State, SHA-256, mir_eval and MIDI |
| [Runner](scripts/run_experiment.py) · [evaluation](scripts/evaluate.py) · [comparison](scripts/compare.py) · [inference](scripts/transcribe.py) | Experiment orchestration and command-line entry points |
| [Mel summary](results/recovered-mel-summary.json) · [CQT summary](results/recovered-cqt-summary.json) | Primary recorded results; each run also has config.yaml, history.csv, metrics.json, loss-curve.svg and checkpoint-manifest.json |
| [Tests](tests/) · [bibliography](references.bib) | Verification and related research |

**Reporting caveats:** the runner iterates label_fractions with a default of 1.0, 0.25 and 0.10. The singular label_fraction value in the YAML is not the source of each arm's actual budget; read the metrics and checkpoint extras. The evaluation implementation uses 50 ms onset tolerance and 20 ms frame hop directly, so changing only the YAML evaluation block is insufficient. The feature selector defaults to logmel if absent. The two December 29 summaries, not the older generic summary, are authoritative for this document.

## Appendix A. Full chart data

CSV below contains actual supervised history rows. Epochs start at zero. Use the run ID to group curves. Plot training and validation CE together for a single run; do not average mismatched epochs after early stopping. Token accuracy columns are fractions. Values are rounded to six decimals.

```csv
run_id,epoch,train_loss,val_loss,train_token_accuracy,val_token_accuracy
recovered-cqt-baseline-100pct,0,5.254390,4.511248,0.074755,0.131373
recovered-cqt-baseline-100pct,1,4.161143,3.620018,0.146569,0.242157
recovered-cqt-baseline-100pct,2,3.219503,2.701822,0.388725,0.500000
recovered-cqt-baseline-100pct,3,2.407562,2.051195,0.530637,0.512745
recovered-cqt-baseline-100pct,4,1.886979,1.736129,0.545098,0.516667
recovered-cqt-baseline-100pct,5,1.624606,1.586801,0.555637,0.521569
recovered-cqt-baseline-100pct,6,1.500382,1.517707,0.564216,0.521569
recovered-cqt-baseline-100pct,7,1.432918,1.486500,0.565196,0.522549
recovered-cqt-baseline-100pct,8,1.394587,1.488007,0.567402,0.520588
recovered-cqt-baseline-100pct,9,1.361865,1.509344,0.570588,0.515686
recovered-cqt-baseline-100pct,10,1.338791,1.530095,0.570098,0.521569
recovered-cqt-baseline-100pct,11,1.307281,1.587184,0.581373,0.518627
recovered-cqt-baseline-100pct,12,1.278740,1.598228,0.588971,0.518627
recovered-cqt-baseline-100pct,13,1.245993,1.629169,0.592892,0.524510
recovered-cqt-baseline-100pct,14,1.203010,1.643453,0.611029,0.527451
recovered-cqt-baseline-100pct,15,1.150811,1.662627,0.629902,0.535294
recovered-cqt-baseline-10pct,0,6.322585,5.484590,0.000000,0.082353
recovered-cqt-baseline-10pct,1,5.488229,5.186227,0.082353,0.082353
recovered-cqt-baseline-10pct,2,5.146592,4.985377,0.082353,0.084314
recovered-cqt-baseline-10pct,3,4.934173,4.812205,0.087059,0.093137
recovered-cqt-baseline-10pct,4,4.740315,4.653699,0.094118,0.102941
recovered-cqt-baseline-10pct,5,4.569875,4.501608,0.105882,0.111765
recovered-cqt-baseline-10pct,6,4.417396,4.348033,0.110588,0.139216
recovered-cqt-baseline-10pct,7,4.250726,4.188849,0.141176,0.158824
recovered-cqt-baseline-10pct,8,4.063440,4.025544,0.160000,0.169608
recovered-cqt-baseline-10pct,9,3.861137,3.869855,0.176471,0.226471
recovered-cqt-baseline-10pct,10,3.667042,3.723201,0.256471,0.300000
recovered-cqt-baseline-10pct,11,3.453011,3.568582,0.329412,0.343137
recovered-cqt-baseline-10pct,12,3.246502,3.408646,0.385882,0.384314
recovered-cqt-baseline-10pct,13,3.039575,3.269346,0.418824,0.423529
recovered-cqt-baseline-10pct,14,2.853816,3.128990,0.472941,0.473529
recovered-cqt-baseline-10pct,15,2.667820,3.020950,0.555294,0.469608
recovered-cqt-baseline-10pct,16,2.501943,2.896454,0.576471,0.483333
recovered-cqt-baseline-10pct,17,2.319208,2.791604,0.597647,0.484314
recovered-cqt-baseline-10pct,18,2.189433,2.703937,0.614118,0.480392
recovered-cqt-baseline-10pct,19,2.057792,2.623010,0.614118,0.481373
recovered-cqt-baseline-10pct,20,1.932834,2.552767,0.632941,0.482353
recovered-cqt-baseline-10pct,21,1.805680,2.498897,0.654118,0.481373
recovered-cqt-baseline-10pct,22,1.691676,2.454438,0.670588,0.489216
recovered-cqt-baseline-10pct,23,1.591555,2.403371,0.691765,0.486275
recovered-cqt-baseline-10pct,24,1.503939,2.372095,0.701176,0.490196
recovered-cqt-baseline-25pct,0,6.040690,5.184147,0.027451,0.082353
recovered-cqt-baseline-25pct,1,5.117620,4.810039,0.085294,0.093137
recovered-cqt-baseline-25pct,2,4.752051,4.504752,0.096078,0.109804
recovered-cqt-baseline-25pct,3,4.437167,4.206091,0.121569,0.157843
recovered-cqt-baseline-25pct,4,4.122677,3.892022,0.157843,0.184314
recovered-cqt-baseline-25pct,5,3.777988,3.582312,0.209804,0.319608
recovered-cqt-baseline-25pct,6,3.432275,3.244131,0.352941,0.401961
recovered-cqt-baseline-25pct,7,3.069014,2.966461,0.439216,0.457843
recovered-cqt-baseline-25pct,8,2.771190,2.732203,0.484314,0.505882
recovered-cqt-baseline-25pct,9,2.505957,2.515876,0.527451,0.507843
recovered-cqt-baseline-25pct,10,2.291160,2.341729,0.551961,0.500000
recovered-cqt-baseline-25pct,11,2.097038,2.171159,0.552941,0.504902
recovered-cqt-baseline-25pct,12,1.926611,2.062180,0.561765,0.506863
recovered-cqt-baseline-25pct,13,1.795657,1.939938,0.562745,0.516667
recovered-cqt-baseline-25pct,14,1.676577,1.860939,0.576471,0.516667
recovered-cqt-baseline-25pct,15,1.584543,1.798314,0.577451,0.517647
recovered-cqt-baseline-25pct,16,1.493595,1.749484,0.594118,0.516667
recovered-cqt-baseline-25pct,17,1.433428,1.720696,0.612745,0.520588
recovered-cqt-baseline-25pct,18,1.375684,1.709450,0.620588,0.519608
recovered-cqt-baseline-25pct,19,1.335223,1.701994,0.619608,0.518627
recovered-cqt-baseline-25pct,20,1.281385,1.708123,0.617647,0.516667
recovered-cqt-baseline-25pct,21,1.238695,1.717724,0.647059,0.519608
recovered-cqt-baseline-25pct,22,1.190763,1.752421,0.651961,0.520588
recovered-cqt-baseline-25pct,23,1.154693,1.784733,0.658824,0.516667
recovered-cqt-baseline-25pct,24,1.107951,1.812890,0.669608,0.519608
recovered-cqt-ssl-100pct,0,5.277752,4.509436,0.075735,0.121569
recovered-cqt-ssl-100pct,1,4.117192,3.517704,0.172304,0.332353
recovered-cqt-ssl-100pct,2,3.114805,2.621777,0.427941,0.501961
recovered-cqt-ssl-100pct,3,2.348490,2.000611,0.531863,0.525490
recovered-cqt-ssl-100pct,4,1.856648,1.697741,0.543873,0.530392
recovered-cqt-ssl-100pct,5,1.608516,1.556002,0.557108,0.532353
recovered-cqt-ssl-100pct,6,1.492363,1.491103,0.561029,0.521569
recovered-cqt-ssl-100pct,7,1.434272,1.462353,0.562500,0.522549
recovered-cqt-ssl-100pct,8,1.401634,1.461846,0.563235,0.525490
recovered-cqt-ssl-100pct,9,1.375347,1.467394,0.566912,0.517647
recovered-cqt-ssl-100pct,10,1.359839,1.494455,0.568137,0.520588
recovered-cqt-ssl-100pct,11,1.342117,1.533802,0.568382,0.515686
recovered-cqt-ssl-100pct,12,1.321971,1.585822,0.570588,0.518627
recovered-cqt-ssl-100pct,13,1.304348,1.613978,0.581373,0.523529
recovered-cqt-ssl-100pct,14,1.272673,1.633860,0.586029,0.519608
recovered-cqt-ssl-100pct,15,1.240095,1.676854,0.603431,0.522549
recovered-cqt-ssl-100pct,16,1.178345,1.668298,0.635539,0.530392
recovered-cqt-ssl-10pct,0,6.363259,5.526307,0.000000,0.082353
recovered-cqt-ssl-10pct,1,5.527228,5.201400,0.082353,0.082353
recovered-cqt-ssl-10pct,2,5.166346,5.001226,0.082353,0.083333
recovered-cqt-ssl-10pct,3,4.949657,4.828617,0.087059,0.096078
recovered-cqt-ssl-10pct,4,4.752977,4.665883,0.101176,0.104902
recovered-cqt-ssl-10pct,5,4.576570,4.504539,0.127059,0.116667
recovered-cqt-ssl-10pct,6,4.407379,4.340240,0.122353,0.127451
recovered-cqt-ssl-10pct,7,4.225096,4.172072,0.141176,0.163725
recovered-cqt-ssl-10pct,8,4.017590,4.000974,0.183529,0.206863
recovered-cqt-ssl-10pct,9,3.797760,3.835112,0.216471,0.272549
recovered-cqt-ssl-10pct,10,3.596860,3.682242,0.301176,0.326471
recovered-cqt-ssl-10pct,11,3.374143,3.501540,0.378824,0.371569
recovered-cqt-ssl-10pct,12,3.175106,3.343824,0.418824,0.416667
recovered-cqt-ssl-10pct,13,2.972334,3.181091,0.470588,0.448039
recovered-cqt-ssl-10pct,14,2.770288,3.032540,0.505882,0.465686
recovered-cqt-ssl-10pct,15,2.594108,2.958174,0.560000,0.481373
recovered-cqt-ssl-10pct,16,2.441463,2.809744,0.574118,0.489216
recovered-cqt-ssl-10pct,17,2.281117,2.728843,0.578824,0.497059
recovered-cqt-ssl-10pct,18,2.155524,2.662277,0.590588,0.496078
recovered-cqt-ssl-10pct,19,2.020350,2.584019,0.607059,0.498039
recovered-cqt-ssl-10pct,20,1.896608,2.498041,0.616471,0.501961
recovered-cqt-ssl-10pct,21,1.789648,2.446152,0.625882,0.497059
recovered-cqt-ssl-10pct,22,1.665834,2.435779,0.637647,0.490196
recovered-cqt-ssl-10pct,23,1.585611,2.362316,0.670588,0.488235
recovered-cqt-ssl-10pct,24,1.491331,2.332068,0.694118,0.492157
recovered-cqt-ssl-25pct,0,6.088507,5.202910,0.027451,0.082353
recovered-cqt-ssl-25pct,1,5.139626,4.827808,0.085294,0.097059
recovered-cqt-ssl-25pct,2,4.766456,4.511489,0.102941,0.115686
recovered-cqt-ssl-25pct,3,4.434137,4.195356,0.119608,0.148039
recovered-cqt-ssl-25pct,4,4.096922,3.857557,0.170588,0.215686
recovered-cqt-ssl-25pct,5,3.728246,3.531331,0.240196,0.335294
recovered-cqt-ssl-25pct,6,3.370922,3.187002,0.357843,0.425490
recovered-cqt-ssl-25pct,7,3.017270,2.896138,0.456863,0.464706
recovered-cqt-ssl-25pct,8,2.730222,2.657956,0.501961,0.503922
recovered-cqt-ssl-25pct,9,2.462463,2.438141,0.529412,0.520588
recovered-cqt-ssl-25pct,10,2.244243,2.261546,0.547059,0.515686
recovered-cqt-ssl-25pct,11,2.053155,2.091304,0.548039,0.522549
recovered-cqt-ssl-25pct,12,1.890404,1.972626,0.551961,0.523529
recovered-cqt-ssl-25pct,13,1.766175,1.872382,0.566667,0.518627
recovered-cqt-ssl-25pct,14,1.653504,1.803532,0.568627,0.515686
recovered-cqt-ssl-25pct,15,1.566280,1.737813,0.578431,0.519608
recovered-cqt-ssl-25pct,16,1.492651,1.704387,0.592157,0.518627
recovered-cqt-ssl-25pct,17,1.436672,1.684264,0.601961,0.516667
recovered-cqt-ssl-25pct,18,1.384279,1.668679,0.605882,0.518627
recovered-cqt-ssl-25pct,19,1.344372,1.658192,0.607843,0.523529
recovered-cqt-ssl-25pct,20,1.300309,1.668407,0.613726,0.520588
recovered-cqt-ssl-25pct,21,1.261514,1.700680,0.627451,0.520588
recovered-cqt-ssl-25pct,22,1.221662,1.707254,0.637255,0.524510
recovered-cqt-ssl-25pct,23,1.191507,1.731234,0.634314,0.521569
recovered-cqt-ssl-25pct,24,1.152767,1.780670,0.647059,0.520588
recovered-mel-baseline-100pct,0,5.253518,4.510634,0.074510,0.111765
recovered-mel-baseline-100pct,1,4.141487,3.565271,0.161765,0.313725
recovered-mel-baseline-100pct,2,3.165158,2.669112,0.398775,0.506863
recovered-mel-baseline-100pct,3,2.388683,2.042000,0.535784,0.515686
recovered-mel-baseline-100pct,4,1.867458,1.711849,0.547304,0.524510
recovered-mel-baseline-100pct,5,1.617566,1.579407,0.556127,0.516667
recovered-mel-baseline-100pct,6,1.501013,1.521394,0.558088,0.516667
recovered-mel-baseline-100pct,7,1.435627,1.490618,0.565441,0.517647
recovered-mel-baseline-100pct,8,1.397617,1.496710,0.566422,0.520588
recovered-mel-baseline-100pct,9,1.366048,1.520978,0.568382,0.514706
recovered-mel-baseline-100pct,10,1.345617,1.561073,0.569608,0.523529
recovered-mel-baseline-100pct,11,1.320081,1.604126,0.575980,0.517647
recovered-mel-baseline-100pct,12,1.296810,1.605243,0.580882,0.523529
recovered-mel-baseline-100pct,13,1.271527,1.658104,0.585784,0.519608
recovered-mel-baseline-100pct,14,1.230480,1.674776,0.597794,0.526471
recovered-mel-baseline-100pct,15,1.187266,1.679311,0.623039,0.532353
recovered-mel-baseline-10pct,0,6.316691,5.483956,0.000000,0.082353
recovered-mel-baseline-10pct,1,5.483339,5.188845,0.082353,0.082353
recovered-mel-baseline-10pct,2,5.144574,4.986281,0.082353,0.085294
recovered-mel-baseline-10pct,3,4.933123,4.811205,0.087059,0.094118
recovered-mel-baseline-10pct,4,4.736820,4.651034,0.094118,0.107843
recovered-mel-baseline-10pct,5,4.565118,4.496322,0.101176,0.117647
recovered-mel-baseline-10pct,6,4.409597,4.338014,0.115294,0.142157
recovered-mel-baseline-10pct,7,4.235612,4.171836,0.141176,0.174510
recovered-mel-baseline-10pct,8,4.036218,4.005750,0.176471,0.210784
recovered-mel-baseline-10pct,9,3.828554,3.841654,0.214118,0.254902
recovered-mel-baseline-10pct,10,3.625120,3.689223,0.270588,0.301961
recovered-mel-baseline-10pct,11,3.407919,3.524422,0.343529,0.376471
recovered-mel-baseline-10pct,12,3.211555,3.369288,0.402353,0.369608
recovered-mel-baseline-10pct,13,3.008027,3.214745,0.425882,0.410784
recovered-mel-baseline-10pct,14,2.822811,3.094373,0.468235,0.438235
recovered-mel-baseline-10pct,15,2.648210,2.973446,0.515294,0.476471
recovered-mel-baseline-10pct,16,2.495344,2.868617,0.562353,0.476471
recovered-mel-baseline-10pct,17,2.322752,2.769979,0.574118,0.485294
recovered-mel-baseline-10pct,18,2.193033,2.684853,0.597647,0.488235
recovered-mel-baseline-10pct,19,2.060186,2.615516,0.607059,0.493137
recovered-mel-baseline-10pct,20,1.942138,2.534225,0.616471,0.494118
recovered-mel-baseline-10pct,21,1.817177,2.482794,0.632941,0.480392
recovered-mel-baseline-10pct,22,1.705305,2.448366,0.644706,0.493137
recovered-mel-baseline-10pct,23,1.607651,2.387562,0.663529,0.491176
recovered-mel-baseline-10pct,24,1.519950,2.360744,0.684706,0.487255
recovered-mel-baseline-25pct,0,6.043271,5.186452,0.027451,0.082353
recovered-mel-baseline-25pct,1,5.116690,4.807900,0.086275,0.094118
recovered-mel-baseline-25pct,2,4.748518,4.500532,0.096078,0.116667
recovered-mel-baseline-25pct,3,4.427644,4.189204,0.130392,0.168627
recovered-mel-baseline-25pct,4,4.096170,3.860937,0.168627,0.222549
recovered-mel-baseline-25pct,5,3.733997,3.523086,0.244118,0.340196
recovered-mel-baseline-25pct,6,3.366870,3.193569,0.357843,0.402941
recovered-mel-baseline-25pct,7,3.043993,2.936192,0.414706,0.461765
recovered-mel-baseline-25pct,8,2.764582,2.710222,0.491176,0.508824
recovered-mel-baseline-25pct,9,2.502877,2.502151,0.529412,0.523529
recovered-mel-baseline-25pct,10,2.292345,2.331177,0.546078,0.519608
recovered-mel-baseline-25pct,11,2.105227,2.159908,0.550000,0.512745
recovered-mel-baseline-25pct,12,1.937159,2.043150,0.559804,0.509804
recovered-mel-baseline-25pct,13,1.804387,1.935413,0.562745,0.508824
recovered-mel-baseline-25pct,14,1.689297,1.853202,0.574510,0.512745
recovered-mel-baseline-25pct,15,1.597816,1.782064,0.576471,0.518627
recovered-mel-baseline-25pct,16,1.506790,1.744053,0.592157,0.521569
recovered-mel-baseline-25pct,17,1.448395,1.716950,0.604902,0.517647
recovered-mel-baseline-25pct,18,1.390131,1.708048,0.607843,0.514706
recovered-mel-baseline-25pct,19,1.351659,1.693199,0.608824,0.521569
recovered-mel-baseline-25pct,20,1.298727,1.700268,0.619608,0.521569
recovered-mel-baseline-25pct,21,1.260026,1.724197,0.638235,0.521569
recovered-mel-baseline-25pct,22,1.215029,1.756931,0.643137,0.521569
recovered-mel-baseline-25pct,23,1.182170,1.786890,0.634314,0.518627
recovered-mel-baseline-25pct,24,1.139534,1.815715,0.653922,0.521569
recovered-mel-ssl-100pct,0,5.267678,4.498808,0.078676,0.119608
recovered-mel-ssl-100pct,1,4.100997,3.456703,0.170588,0.352941
recovered-mel-ssl-100pct,2,3.120511,2.658402,0.415686,0.504902
recovered-mel-ssl-100pct,3,2.402070,2.091024,0.525000,0.513725
recovered-mel-ssl-100pct,4,1.923049,1.751754,0.541422,0.522549
recovered-mel-ssl-100pct,5,1.646752,1.582972,0.553676,0.528431
recovered-mel-ssl-100pct,6,1.510461,1.508131,0.558333,0.517647
recovered-mel-ssl-100pct,7,1.441462,1.473550,0.562255,0.523529
recovered-mel-ssl-100pct,8,1.404488,1.473205,0.560784,0.523529
recovered-mel-ssl-100pct,9,1.375567,1.483329,0.567402,0.523529
recovered-mel-ssl-100pct,10,1.358630,1.517976,0.566176,0.519608
recovered-mel-ssl-100pct,11,1.340712,1.570437,0.567892,0.515686
recovered-mel-ssl-100pct,12,1.322377,1.611655,0.572304,0.511765
recovered-mel-ssl-100pct,13,1.309559,1.649376,0.573529,0.513725
recovered-mel-ssl-100pct,14,1.280771,1.675040,0.578676,0.518627
recovered-mel-ssl-100pct,15,1.257802,1.715112,0.584069,0.516667
recovered-mel-ssl-100pct,16,1.213512,1.707228,0.612500,0.522549
recovered-mel-ssl-10pct,0,6.341207,5.518645,0.000000,0.082353
recovered-mel-ssl-10pct,1,5.520780,5.197605,0.082353,0.082353
recovered-mel-ssl-10pct,2,5.158889,4.991429,0.082353,0.089216
recovered-mel-ssl-10pct,3,4.939674,4.817647,0.089412,0.103922
recovered-mel-ssl-10pct,4,4.738836,4.655730,0.103529,0.110784
recovered-mel-ssl-10pct,5,4.563489,4.488894,0.127059,0.122549
recovered-mel-ssl-10pct,6,4.391021,4.316519,0.124706,0.127451
recovered-mel-ssl-10pct,7,4.204470,4.140825,0.143529,0.163725
recovered-mel-ssl-10pct,8,3.989438,3.965202,0.160000,0.199020
recovered-mel-ssl-10pct,9,3.777265,3.787769,0.228235,0.272549
recovered-mel-ssl-10pct,10,3.574374,3.609109,0.298824,0.327451
recovered-mel-ssl-10pct,11,3.344636,3.435644,0.383529,0.391176
recovered-mel-ssl-10pct,12,3.139669,3.288657,0.428235,0.430392
recovered-mel-ssl-10pct,13,2.957350,3.147143,0.456471,0.461765
recovered-mel-ssl-10pct,14,2.768329,3.013794,0.508235,0.483333
recovered-mel-ssl-10pct,15,2.596651,2.927588,0.552941,0.477451
recovered-mel-ssl-10pct,16,2.445197,2.805421,0.548235,0.489216
recovered-mel-ssl-10pct,17,2.280784,2.713680,0.574118,0.502941
recovered-mel-ssl-10pct,18,2.160807,2.631911,0.597647,0.501961
recovered-mel-ssl-10pct,19,2.022716,2.539088,0.604706,0.500000
recovered-mel-ssl-10pct,20,1.902795,2.466489,0.616471,0.501961
recovered-mel-ssl-10pct,21,1.790023,2.403502,0.623529,0.501961
recovered-mel-ssl-10pct,22,1.676996,2.355589,0.644706,0.498039
recovered-mel-ssl-10pct,23,1.584508,2.305887,0.663529,0.500000
recovered-mel-ssl-10pct,24,1.493420,2.278994,0.684706,0.501961
recovered-mel-ssl-25pct,0,6.074965,5.190948,0.027451,0.082353
recovered-mel-ssl-25pct,1,5.125326,4.810992,0.085294,0.101961
recovered-mel-ssl-25pct,2,4.746346,4.486892,0.104902,0.122549
recovered-mel-ssl-25pct,3,4.407030,4.152026,0.124510,0.144118
recovered-mel-ssl-25pct,4,4.051830,3.795658,0.166667,0.262745
recovered-mel-ssl-25pct,5,3.670783,3.429694,0.289216,0.358824
recovered-mel-ssl-25pct,6,3.302001,3.142671,0.369608,0.449020
recovered-mel-ssl-25pct,7,3.003226,2.875637,0.451961,0.460784
recovered-mel-ssl-25pct,8,2.721600,2.642416,0.486275,0.498039
recovered-mel-ssl-25pct,9,2.471392,2.456710,0.532353,0.510784
recovered-mel-ssl-25pct,10,2.262070,2.261333,0.544118,0.513725
recovered-mel-ssl-25pct,11,2.068341,2.111213,0.550980,0.514706
recovered-mel-ssl-25pct,12,1.900648,1.977096,0.553922,0.510784
recovered-mel-ssl-25pct,13,1.770609,1.882613,0.564706,0.510784
recovered-mel-ssl-25pct,14,1.663173,1.806667,0.571569,0.514706
recovered-mel-ssl-25pct,15,1.575826,1.744068,0.584314,0.516667
recovered-mel-ssl-25pct,16,1.495212,1.704144,0.589216,0.522549
recovered-mel-ssl-25pct,17,1.438339,1.679644,0.611765,0.522549
recovered-mel-ssl-25pct,18,1.387375,1.660911,0.600980,0.522549
recovered-mel-ssl-25pct,19,1.344659,1.653425,0.615686,0.523529
recovered-mel-ssl-25pct,20,1.299701,1.671450,0.615686,0.522549
recovered-mel-ssl-25pct,21,1.264848,1.686105,0.618627,0.523529
recovered-mel-ssl-25pct,22,1.217763,1.702768,0.643137,0.523529
recovered-mel-ssl-25pct,23,1.190335,1.747198,0.641176,0.521569
recovered-mel-ssl-25pct,24,1.153188,1.767586,0.644118,0.519608
```

## Appendix B. Checkpoint ledger

All 15 local files matched their manifest SHA-256 values at handoff. These are file hashes, not model-quality scores. Each link opens a metric record in the repository. The corresponding binary is `checkpoints/<run ID>.pt`.

| Run ID | Bytes | SHA-256 |
|---|---:|---|
| [recovered-cqt-baseline-100pct](results/recovered-cqt-baseline-100pct/metrics.json) | 12969127 | `73240149ea0ee49f38f34ee5efac91fb1d3e618de2737a234153b96b445033c8` |
| [recovered-cqt-baseline-10pct](results/recovered-cqt-baseline-10pct/metrics.json) | 12968844 | `594de8027004cd8046ff281873207ab7162704769b97a64309db9693435c1586` |
| [recovered-cqt-baseline-25pct](results/recovered-cqt-baseline-25pct/metrics.json) | 12968844 | `57973b70cf0d6d30f94bc4f9b3c8889e8d26dbd461c806bd87dc83f55f0afa1f` |
| [recovered-cqt-ssl-100pct](results/recovered-cqt-ssl-100pct/metrics.json) | 12967520 | `ab2377b19d2bfaa12941d84b3ad61c81bc6f57948764bc27cb30edddc7106545` |
| [recovered-cqt-ssl-10pct](results/recovered-cqt-ssl-10pct/metrics.json) | 12967237 | `231bbf868291dd071f12eba585fe67af3eb2b4f90ec50b5f64092658f0c2b568` |
| [recovered-cqt-ssl-25pct](results/recovered-cqt-ssl-25pct/metrics.json) | 12967237 | `a3285a21916cadc51b8f2f59d8dd98470c0a9af2d488dbae3119557dc882b733` |
| [recovered-cqt-ssl-pretrain](results/recovered-cqt-ssl-pretrain/metrics.json) | 7789572 | `f6b3ee46be09358fc12447a2981bc0cd43246478d866f6c7191a23e13d5ce90f` |
| [recovered-mel-baseline-100pct](results/recovered-mel-baseline-100pct/metrics.json) | 12969127 | `d2c785b3aa6d1c289a17d8af0fad7305852b3defb0e2cc779aea84bfb9bac770` |
| [recovered-mel-baseline-10pct](results/recovered-mel-baseline-10pct/metrics.json) | 12968780 | `ed27733e93afbd9fda8b9b669c83b611fc16a51a664d27b0286d34cf884109ec` |
| [recovered-mel-baseline-25pct](results/recovered-mel-baseline-25pct/metrics.json) | 12968780 | `ca41a3f94371b139350a8d485c9c2e80a66d677ab62f242819516a9e70325a8f` |
| [recovered-mel-overfit-gate](results/recovered-mel-overfit-gate/metrics.json) | 12965654 | `79d000abcddc71166055f04e6009dd7dc7017a77a28d4917973a7c4b7aa543ca` |
| [recovered-mel-ssl-100pct](results/recovered-mel-ssl-100pct/metrics.json) | 12967456 | `27d1c87cc587e013afb34b25a8715eca1f11443ca0018b2a9b71d456d8c1ddbc` |
| [recovered-mel-ssl-10pct](results/recovered-mel-ssl-10pct/metrics.json) | 12967173 | `c9037e1fad6655d2cf1608f016cd701672ede65da1942326b5c7912d82203afd` |
| [recovered-mel-ssl-25pct](results/recovered-mel-ssl-25pct/metrics.json) | 12967173 | `26e9b2ee2e7a373beb4d0e193f36867537c2609a2038c532faed60f0d8369ffa` |
| [recovered-mel-ssl-pretrain](results/recovered-mel-ssl-pretrain/metrics.json) | 7789508 | `9b0c3727f0aad805c2cadeadcd6d1f499a7c23d0f81a84214bd2eee4bac6392f` |

## Appendix C. Reproduce the additional accuracy audit

Run the following Python from the repository root in the configured environment. Each result array is [total correct, pitch correct, onset correct, duration correct, velocity correct, EOS correct, mean CE]. The positional slicing assumes the current fixed 21-note synthetic clips, with no padding. It is not a general MAESTRO evaluator.

```python
import torch,json
from pathlib import Path
from amt.data import synthetic_clips,ClipDataset,collate
from amt.features import FeatureConfig,FeatureNormaliser
from amt.config import load_config
from amt.tokenisation import NoteTokeniser
from scripts.run_experiment import build_model
torch.set_num_threads(4)
out={}
tok=NoteTokeniser()
for name in ('smoke','default'):
 model=build_model(load_config('configs/'+name+'.yaml'),tok,129)
 out[name]={k:sum(p.numel() for p in v.parameters()) for k,v in model.named_children()}
 out[name]['mask_embedding']=model.mask_embedding.numel()
 out[name]['total']=sum(p.numel() for p in model.parameters())
clips=synthetic_clips()
allclips=sum(clips.values(),[])
assert len(set(c.waveform.tobytes() for c in allclips))==len(set(tuple(c.notes) for c in allclips))==72
with torch.inference_mode():
 for path in Path('checkpoints').glob('recovered-*pct.pt'):
  state=torch.load(path,map_location='cpu',weights_only=True)
  cfg=state['config']
  model=build_model(cfg,tok,129)
  model.load_state_dict(state['model_state_dict'])
  model.eval()
  ds=ClipDataset(clips['test'],FeatureConfig(**cfg['features']),tok,FeatureNormaliser.from_state_dict(state['extra']['normaliser']))
  b=collate([ds[i] for i in range(len(ds))])
  y=b['tokens']
  z=model(b['features'],y[:,:-1],b['feature_mask'])
  ok=z.argmax(-1)==y[:,1:]
  out[path.stem]=[int(ok.sum()),*[int(ok[:,i:-1:4].sum()) for i in range(4)],int(ok[:,-1].sum()),float(torch.nn.functional.cross_entropy(z.flatten(0,1),y[:,1:].flatten()))]
print(json.dumps(out))
```

## Appendix D. Software verification inventory

The last full local run passed 36 tests. This inventory describes software behaviours checked, not 36 separate model evaluations.


**test_data.py**

- clip boundary rule
- synthetic splits are performance disjoint
- synthetic is deterministic
- maestro metadata preserves official split
- midi round trip
- dataset and collate shapes
- label fraction subset is deterministic and performance level

**test_features.py**

- shape and frame rate
- finite for silence and tone
- repeatable
- envelope tracks amplitude
- normaliser uses fitted stats only
- cqt frequency and envelope

**test_model.py**

- forward shapes and finite logits
- causal mask blocks future
- padding mask ignored
- greedy decode terminates
- encoder transfer round trip
- default architecture parameter count

**test_pipeline.py**

- local maestro splits
- transcription timing

**test_ssl_eval.py**

- span mask coverage and contiguity
- ssl loss finite and encoder transfer
- metrics perfect and empty
- metrics onset tolerance boundary
- frame f1 hand computed
- checkpoint round trip and manifest
- write midi

**test_tokenisation.py**

- vocab layout non overlapping
- round trip within quantisation
- quantisation error below eval tolerance
- deterministic sort and specials
- out of range pitch dropped
- decode resyncs after malformed group
- decode stops at eos and skips pad
- truncation keeps whole notes

## Appendix E. Literature and attribution

These 15 entries summarise the [repository bibliography](references.bib). They explain the project's intellectual context, not a numerical comparison. For slide citations, use the author and year beside the relevant diagram or claim. The repository bibliography is a starting point, not an independently verified publication index.

1. Benetos et al. (2013). *Automatic Music Transcription: Challenges and Future Directions* — AMT problem framing and open challenges.
2. Sigtia et al. (2016). *An End-to-End Neural Network for Polyphonic Piano Transcription* — early neural piano transcription.
3. Vaswani et al. (2017). *Attention Is All You Need* — attention and encoder–decoder design.
4. Hawthorne et al. (2018). *Onsets and Frames: Dual-Objective Piano Transcription* — onset and frame prediction as an alternative to event generation.
5. Hawthorne et al. (2019). *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset* — paired piano dataset and modelling.
6. Huang et al. (2019). *Music Transformer* — long-range symbolic sequence modelling.
7. Thickstun et al. (2018). *Learning Features of Music from Scratch* — learning acoustic representations.
8. Baevski et al. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations* — self-supervision in speech; different objective.
9. Raffel et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* — sequence-to-sequence transfer analogy.
10. Kong et al. (2020). *GiantMIDI-Piano: A Large-Scale MIDI Dataset for Piano Transcription* — large symbolic piano resources.
11. Kong et al. (2021). *High-Resolution Piano Transcription With Pedals by Regressing Onset and Offset Times* — continuous onset, offset and pedal modelling.
12. Hsu et al. (2021). *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units* — masked prediction of discrete speech units.
13. Gardner et al. (2022). *MT3: Multi-Task Multitrack Music Transcription* — multi-task event-based transcription; conceptual comparison only.
14. Bittner et al. (2023). *A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation* — lightweight polyphonic transcription alternative.
15. Li et al. (2024). *MERT: Acoustic Music Understanding Model with Large-Scale Self-Supervised Training* — music-specific representation learning.

Primary links for the slides: [Transformer architecture](https://arxiv.org/abs/1706.03762), [Onsets and Frames](https://arxiv.org/abs/1710.11153), [MAESTRO dataset and official statistics](https://magenta.tensorflow.org/datasets/maestro), [MT3](https://arxiv.org/abs/2111.03017), [mir_eval transcription protocol](https://mir-eval.readthedocs.io/latest/api/transcription.html).

**Final editorial check:** keep “synthetic” next to performance figures. Label F1, token accuracy and reconstruction loss separately. Do not relabel the larger configuration as trained, the test fixtures as MAESTRO, historical results as current, or proposed experiments as completed.
