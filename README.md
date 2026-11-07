# sensor-token-codec

**Turn 22 kHz machining audio and 10 kHz vibration into a few hundred discrete tokens per second, so a digital twin can stay in sync over a thin network link, and read the machine's condition straight from those tokens.**

PyTorch re-implementation of the FC-VQ-VAE (fully convolutional vector-quantized VAE) codec from:

> A. M. Varghese, B. Starly, A. Iquebal. *Vector quantization of complex sensor data in limited network bandwidth and edge hardware constrained digital twins.* Manufacturing Letters 49 (2026) 1550–1561. [doi:10.1016/j.mfglet.2026.08.060](https://doi.org/10.1016/j.mfglet.2026.08.060)

![Spectrogram, reconstruction from tokens, and the token grid for each machining condition](figures/audio_reconstruction.png)

## Why

A CNC digital twin wants the machine's acoustic and vibration signature, not just its G-code position. Those signals are big: one 22.05 kHz, 16-bit microphone is 353 kbit/s, and an edge box next to the machine often has a shared shop-floor link and a small CPU. Streaming raw PCM doesn't scale past a few machines, and general-purpose audio codecs throw away exactly the high-frequency content (tooth-passing harmonics, chatter tones, structural resonances) that tells you what the cut is doing.

The codec learns a small vocabulary (a codebook of 512 vectors) of spectrogram patches for machining signals. The edge device sends only the index of each patch: 9 bits per token. The twin rebuilds the spectrogram from the indices, and a classifier reads machining condition straight from the token grid, without reconstructing anything.

## How it works

```
 edge device                                         |  link  |   digital twin
                                                     |        |
 waveform ──STFT──► log|X|  ──Encoder──► z ──VQ──►  token ids  ──lookup──► z_q ──Decoder──► log|X̂|
 (B, N)            (B,1,F,T)  conv ×2    (B,D,F/4,T/4)  (B,F/4,T/4)               (B,1,F,T)
                                 stride 2     nearest of K=512        │
                                              codebook vectors        └──► TokenClassifier ──► condition
                                                                         (embed ids → CNN → pool)
```

| Stage | What it does | Code |
|---|---|---|
| STFT front end | Hann STFT, drop the Nyquist bin so F is a power of two, log magnitude, fixed standardisation, pad T to a multiple of 4 | [`stft.py`](src/sensor_token_codec/stft.py) |
| Encoder | 3×3 conv → two stride-2 4×4 convs (4× down in frequency and time) → 2 residual blocks → 1×1 to the 32-d code space | [`model.py`](src/sensor_token_codec/model.py) |
| Vector quantizer | Nearest-neighbour lookup in a K=512 codebook; EMA codebook updates, straight-through gradients, data-seeded init and dead-code restarts | [`model.py`](src/sensor_token_codec/model.py) |
| Decoder | Mirror of the encoder with transposed convs | [`model.py`](src/sensor_token_codec/model.py) |
| Token classifier | Embeds each token id with its frozen codebook vector, 2-layer CNN over the token grid, global pool, linear head | [`classifier.py`](src/sensor_token_codec/classifier.py) |
| Byte accounting | Raw PCM bits vs `n_tokens × ceil(log2 K)` bits, plus the entropy-coding bound | [`metrics.py`](src/sensor_token_codec/metrics.py) |

Because every layer is convolutional, the same trained model codes windows of any length; the token grid just gets longer.

**Design note: the classifier reuses the codebook.** The twin already stores the codebook, so the classifier embeds token *i* with codebook vector *i* (frozen) instead of learning 512 embeddings from scratch. Tokens for similar spectral patches then start out close together. On the accelerometer run, with the same trained codec and tokens, this raised held-out accuracy from 81.0% (learned embeddings, 100% train accuracy, i.e. overfitting) to 99.5%.

### Compression accounting

For one second of audio (22 050 Hz, 16-bit PCM):

| | Size |
|---|---|
| Raw PCM | 22 050 samples × 16 bit = **44 100 B** (352.8 kbit/s) |
| Spectrogram | 256 freq bins × 88 frames (n_fft 512, hop 256) |
| Token grid | 64 × 22 = 1 408 tokens |
| Tokens on the wire | 1 408 × ⌈log2 512⌉ = 1 408 × 9 bit = **1 584 B** (12.7 kbit/s) |
| Ratio | 44 100 / 1 584 = **27.8×** |

The accelerometer stream (10 kHz, n_fft 256, hop 128) gives a 32 × 20 grid and the same 27.8×. These ratios are fixed-length codes with no entropy coding; the unit tests in [`tests/test_codec.py`](tests/test_codec.py) check this arithmetic. `metrics.json` also reports the entropy-coding bound. In the demo the trained codebook is used almost uniformly (8.94 of 9 bits per token), so entropy coding would add only about 1% (27.8× → 28.0×). Well-spread codebook use is good for fidelity, but it means the ratio is set by K and the downsampling factor. To trade fidelity for bandwidth, change `--codebook-size` and `--n-down`.

## Results (public demo, synthetic data)

| Sensor | Rate | Raw kbit/s | Token kbit/s | Ratio (fixed-length) | Ratio bound (entropy-coded) | Spectral SNR (dB) | LSD (dB) | Codebook perplexity | Token-classifier acc |
|---|---|---|---|---|---|---|---|---|---|
| audio | 22.05 kHz | 353 | 12.7 | **27.8x** | 28.0x | 12.8 | 4.43 | 492 | 0.995 |
| accel | 10 kHz | 160 | 5.8 | **27.8x** | 28.1x | 12.7 | 4.30 | 478 | 0.995 |

*Spectral SNR and log-spectral distance (LSD) are measured on the linear and dB magnitude spectrogram of held-out windows. Accuracy is the 4-class token classifier on held-out windows. Reproduce with `python scripts/run_demo.py`.*

These numbers come from the synthetic generator below, **not** from the paper's CNC recordings, which are not in this repo. They show that the pipeline works and how the accounting is done. The four synthetic conditions are built to be separable, so the 99.5% accuracy shows the classifier can read condition from tokens. It is not a claim about how hard real tool-wear detection is. For the published results on real machining data, see the paper.

| | | |
|---|---|---|
| ![codebook usage](figures/audio_codebook_usage.png) | ![confusion matrix](figures/audio_confusion.png) | ![accel reconstruction](figures/accel_reconstruction.png) |

### The synthetic machining data

[`data.py`](src/sensor_token_codec/data.py) generates milling-like signals so the repo runs with no download: spindle speed 6 000–12 000 rpm, 2–4 teeth, tooth-passing harmonics, a structural mode rung by every tooth impact, broadband cutting noise and a 120 Hz motor tone. Four conditions change these ingredients the way they change on a real mill:

| Condition | Signature |
|---|---|
| `normal` | Harmonics fall off quickly, low noise floor |
| `tool_wear` | Richer high harmonics, 3× broadband noise, random micro-impacts |
| `chatter` | Strong, growing tone between harmonics (600–2 500 Hz), modulated at spindle frequency |
| `imbalance` | Dominant 1× spindle component plus tooth-pass sidebands |

## Run it

Python 3.10+.

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
```

```bash
.venv/Scripts/python -m pip install -r requirements.txt
```

(On macOS/Linux use `.venv/bin/python`.)

```bash
.venv/Scripts/python -m pytest
```

```bash
.venv/Scripts/python scripts/run_demo.py --quick
```

`--quick` is a 1-minute smoke run (numbers meaningless). Drop it for the full demo: both sensors, 30 codec epochs each, about 45 minutes on a laptop CPU (no GPU needed). It writes `runs/<sensor>/{codec.pt,classifier.pt,metrics.json}`, `figures/*.png` and `results/results_table.md`.

One sensor at a time, with your own settings:

```bash
.venv/Scripts/python scripts/train.py --sensor audio --epochs 30 --codebook-size 1024
```

```bash
.venv/Scripts/python scripts/make_figures.py --run runs/audio
```

### Your own recordings

Put WAV files in one folder per condition and pass the root as `--source`:

```
my_data/
  normal/     run01.wav  run02.wav ...
  tool_wear/  ...
  chatter/    ...
```

```bash
.venv/Scripts/python scripts/train.py --sensor audio --source my_data --out runs/my_audio
```

Files are resampled to the sensor rate (22 050 Hz for `audio`, 10 000 Hz for `accel`), cut into 1 s windows and split 80/20 at random. For real experiments, split by file or by cutting run instead, so windows from one cut never land on both sides. The same loader reads public machine-sound sets laid out this way, such as MIMII.

## Repository layout

```
src/sensor_token_codec/
  config.py       sensor rates, STFT and codec hyper-parameters
  stft.py         STFT front end (+ Griffin-Lim for listening)
  model.py        FC-VQ-VAE: encoder, EMA vector quantizer, decoder
  classifier.py   token-grid condition classifier
  metrics.py      byte accounting, entropy/perplexity, spectral metrics
  data.py         synthetic milling generator, WAV-folder loader
  pipeline.py     train / tokenize / evaluate / save / load
scripts/
  train.py        train codec + classifier for one sensor and evaluate
  make_figures.py reconstruction, codebook usage, confusion matrix
  run_demo.py     both sensors end to end + results table
tests/test_codec.py  shapes, compression math, entropy, data determinism
```

## Citation

```bibtex
@article{varghese2026vector,
  title   = {Vector quantization of complex sensor data in limited network bandwidth and edge hardware constrained digital twins},
  author  = {Varghese, Allen Moncey and Starly, Binil and Iquebal, Ashif},
  journal = {Manufacturing Letters},
  volume  = {49},
  pages   = {1550--1561},
  year    = {2026},
  doi     = {10.1016/j.mfglet.2026.08.060}
}
```

## License

MIT. See [LICENSE](LICENSE).
