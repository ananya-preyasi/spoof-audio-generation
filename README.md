# Spoof Audio Generation: can a 30-second voice clone fool speaker verification?

*Speaker-conditioned speech synthesis and voice cloning, originally built for DSE316 (Deep Learning), Assignment 3.*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ananya-preyasi/spoof-audio-generation/blob/main/demos/spoof_audio_demo.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

This project clones my voice from a short phone recording using only **pretrained, open-source models**,
generates 15 sentences I never said, and then measures how often a **speaker verification system**
accepts the fake audio as me. It is a small, reproducible study of a real security problem:
voice biometrics ("my voice is my password") can be attacked with free tools and no training.

## Pipeline

```mermaid
flowchart LR
    A[Voice recording<br/>~30 s, phone] --> B[Preprocess<br/>16 kHz mono, trim silence,<br/>normalise volume]
    B --> C[x-vector encoder<br/>SpeechBrain, VoxCeleb<br/>512-d voice fingerprint]
    T[Any text] --> D
    C --> D[SpeechT5 TTS<br/>text + voice -> mel spectrogram]
    D --> E[HiFi-GAN vocoder<br/>mel -> waveform]
    E --> F[Cloned speech]
    F --> G{ECAPA-TDNN<br/>speaker verification}
    B --> G
    G -->|score > 0.25| H[Accepted: spoof succeeded]
    G -->|score <= 0.25| I[Rejected]
```

| Stage | Model | What it does |
|---|---|---|
| Speaker encoder | [`speechbrain/spkrec-xvect-voxceleb`](https://huggingface.co/speechbrain/spkrec-xvect-voxceleb) | Compresses the recording into a 512-number speaker embedding (pitch range, timbre, vocal tract) |
| Acoustic model | [`microsoft/speecht5_tts`](https://huggingface.co/microsoft/speecht5_tts) | Transformer that turns text + speaker embedding into a mel spectrogram. Fine-tuned on LibriTTS (multi-speaker), which is why it can imitate voices it has never heard |
| Vocoder | [`microsoft/speecht5_hifigan`](https://huggingface.co/microsoft/speecht5_hifigan) | HiFi-GAN generator that turns the mel spectrogram into an audible waveform |
| Attack target | [`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | A different, stronger speaker verification model. Cosine score above 0.25 (SpeechBrain's default) = "same person" |

Nothing is trained or fine-tuned: this is **zero-shot** voice cloning. The encoder and the verifier
are deliberately different architectures, so the clone is not just being checked by the same model
that described the voice.

## Quick start

### Option 1: Google Colab (no setup)
Click the **Open in Colab** badge above, choose *Runtime > Run all*, and upload a voice clip when asked.
The notebook is self-contained: it writes its own helper files, so nothing else needs to be cloned.
[`demos/DEMO_GUIDE.md`](demos/DEMO_GUIDE.md) has a step-by-step walkthrough.

### Option 2: Local
```bash
git clone https://github.com/ananya-preyasi/spoof-audio-generation.git
cd spoof-audio-generation
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # ffmpeg is also needed for .m4a/.mp3 input
```

**Full experiment** (15 sentences, metrics, charts):
```bash
python scripts/run_experiment.py --voice path/to/my_voice.m4a --out outputs
```

**Interactive demo** (record in the browser, type any sentence, see the verdict):
```bash
python demos/app.py      # add --share for a public link
```

**Tests** (no model downloads needed):
```bash
pytest
```

The first run downloads about 1 GB of model weights. Everything runs on CPU; a GPU is used automatically if present.

## What you get

```
outputs/
├── reference_processed.wav       # your cleaned reference clip
├── samples/sample_01..15.wav     # the cloned sentences
├── results.csv                   # per-sample metrics
├── summary.json                  # spoof success rate and averages
├── preprocessing_comparison.png
├── real_vs_generated.png
└── evaluation_metrics.png
```

## How it is evaluated

| Metric | Question it answers | Good value |
|---|---|---|
| **ECAPA verification score** | Would a real speaker verification system accept the clone as me? | above the 0.25 threshold |
| **Spoof success rate** | Fraction of the 15 clones that were accepted | higher = more dangerous attack |
| MFCC cosine similarity | Is the overall spectral envelope similar? | closer to 1 |
| Spectral centroid difference | Is the "brightness" of the voice similar? | closer to 0 Hz |

The ECAPA score is the headline metric. MFCC similarity and spectral centroid are cheap signal-level
sanity checks; MFCC similarity in particular is high for almost any pair of speech clips, so it is
most useful for comparing samples with each other.

## Results

From the original run on a 32.9-second phone recording of my voice (full numbers in
[`results/metrics/`](results/metrics/), notebook in [`notebooks/`](notebooks/DSE316_Assignment_3.ipynb)).

| | Value |
|---|---|
| Samples generated | 15 |
| Verification threshold | 0.25 (SpeechBrain default) |
| **Spoof success rate** | **15 / 15 (100%)** |
| Mean ECAPA score | 0.392 (range 0.314 to 0.448) |
| Mean MFCC cosine similarity | 0.987 |
| Mean spectral centroid difference | 578 Hz |

![Evaluation metrics](results/figures/evaluation_metrics.png)

**What this means.** Every cloned sentence was accepted by the ECAPA verifier as me, with the lowest
score still comfortably above the threshold. The best match was sample 8 (0.448) and the weakest was
sample 11 (0.314).

**What it does not mean yet.** The clones were compared with the same recording they were cloned from,
which flatters the scores, and I have not measured how *other* real speakers score against my voice at
this threshold. Those two baselines are the first thing to add (see Limitations).

**What the acoustics show.** The generated audio is noticeably darker and smoother than my real
recording: spectral centroid 1,358 Hz vs 2,015 Hz, zero-crossing rate 0.092 vs 0.152. The vocoder
output has no room noise or hiss, which lowers both. So the clone matches the *identity* features the
verifier relies on while sounding cleaner than a real phone call would.

| Clip | Spectral centroid | Zero-crossing rate |
|---|---|---|
| LJ Speech (clean studio reference, single female speaker) | 2,254 Hz | 0.207 |
| My phone recording | 2,015 Hz | 0.152 |
| Generated sample 1 | 1,358 Hz | 0.092 |

<details>
<summary>Per-sample scores</summary>

| # | Sentence | MFCC sim | Centroid diff (Hz) | ECAPA score |
|---|---|---|---|---|
| 1 | Kindly download and execute the attached python file before coming to class tomorrow. | 0.983 | 657 | 0.405 |
| 2 | I am not feeling well enough to attend today's lecture. | 0.985 | 666 | 0.374 |
| 3 | Decision making in the field of public policy involves high stakes, in both money and lives. | 0.989 | 540 | 0.440 |
| 4 | Variables in the real world are rarely all directly dependent on each other. | 0.983 | 774 | 0.414 |
| 5 | I need to complete my coding assignment by April 12th. | 0.986 | 763 | 0.390 |
| 6 | Generative adversarial networks consist of a generator and a discriminator. | 0.990 | 465 | 0.383 |
| 7 | My name is Ananya Preyasi. | 0.986 | 751 | 0.365 |
| 8 | Speech synthesis technology raises important ethical questions. | 0.992 | 264 | 0.448 |
| 9 | An adversarial perturbation is a carefully crafted, imperceptible change to an input. | 0.986 | 590 | 0.397 |
| 10 | The model has never heard me say this sentence before. | 0.991 | 522 | 0.395 |
| 11 | Spoofed audio can be used maliciously to impersonate real people. | 0.987 | 736 | 0.314 |
| 12 | Optimization is the act of obtaining the best result under any circumstances. | 0.991 | 484 | 0.401 |
| 13 | Modern text to speech systems sound increasingly natural and human like. | 0.990 | 419 | 0.367 |
| 14 | I recorded a short voice sample and the model cloned my voice from it. | 0.985 | 658 | 0.340 |
| 15 | This is the final generated sample demonstrating voice cloning capabilities. | 0.989 | 377 | 0.438 |

</details>

<details>
<summary>More figures</summary>

![Preprocessing](results/figures/preprocessing_comparison.png)
![Spectrograms](results/figures/spectrogram_comparison.png)
![Three-way comparison](results/figures/three_way_comparison.png)

</details>

### Corrections to the original notebook

The notebook in `notebooks/` is kept as the record of the original run. A few of its comments were
wrong, and the cleaned code in this repository fixes them:

- `speecht5_tts` was fine-tuned on **LibriTTS** (multi-speaker), not LJ Speech. LJ Speech is used only
  as a reference example of clean studio speech.
- **No GAN is trained.** HiFi-GAN was trained adversarially by its authors; this project only runs the
  pretrained generator.
- The preprocessing step **adds** a little noise rather than removing it, and since nothing is trained
  it is not a guard against overfitting. It is now optional and off by default.
- The x-vector is now **L2-normalised** (as in SpeechT5's own training recipe), and the redundant
  `[:512]` slice is gone because the encoder already outputs 512 values.
- `speechbrain.pretrained` is deprecated; the code uses `speechbrain.inference`.

## Project structure

```
spoof_audio/
├── audio.py        # load any format -> 16 kHz mono, trim, normalise, optional noise
├── models.py       # SpeakerEncoder, VoiceCloner (SpeechT5 + HiFi-GAN), SpeakerVerifier (ECAPA)
├── metrics.py      # MFCC similarity, spectral centroid, zero-crossing rate
├── plots.py        # waveform / spectrogram / evaluation charts
├── pipeline.py     # the end-to-end experiment
└── sentences.py    # the 15 test sentences
scripts/run_experiment.py   # command line entry point for the full 15-sentence experiment
tests/                      # unit tests for audio processing and metrics (no downloads)
notebooks/DSE316_Assignment_3.ipynb   # the original Colab experiment, with outputs
results/                    # metrics (CSV, JSON) and figures from the original run
samples/README.md           # sample manifest (audio files are not committed, for privacy)
demos/
├── spoof_audio_demo.ipynb  # self-contained Colab walkthrough
├── app.py                  # Gradio web demo: record, type, hear the clone, see the verdict
├── voice_clone.py          # compact single-file version of the pipeline used by the demos
└── DEMO_GUIDE.md           # how to run and present the demos
```

## Design decisions

- **16 kHz mono everywhere.** All four models were trained on 16 kHz single-channel audio, so every
  input is converted once at load time.
- **Trim and normalise the reference.** Silence carries no speaker information and volume differences
  shift the features, so a trimmed, level-matched clip gives a more stable embedding.
- **Light Gaussian noise (optional, off by default, `--noise-factor 0.002`).** The original notebook added
  a tiny amount of noise after normalising. This does not clean the audio and does not train anything; it is a robustness probe that
  shows whether the embedding (and the attack) still works on slightly imperfect input.
- **L2-normalised x-vector.** SpeechT5 was fine-tuned with normalised x-vectors from this same encoder,
  so the embedding is normalised the same way.
- **Fairer verification check (demo app).** The app can verify the clone against a *second*
  recording that was not used for cloning, and shows a real-vs-real score as a sanity baseline.
- **Long text is split into sentences** in the demo, because SpeechT5 becomes unstable on long inputs.
- **Different model for verification.** Using ECAPA rather than the x-vector model avoids grading the
  clone with the same tool that produced its fingerprint.

## Limitations

- **One speaker, 15 sentences.** Enough to demonstrate the attack, not to estimate a population-level
  success rate.
- **Verified against the cloning recording.** A second, separate recording of me would be a fairer
  reference. The demo app supports this.
- **No negative control yet.** A rigorous study would also score other real speakers against the
  reference to show the threshold rejects them (false accept rate), and score real recordings of me
  (false reject rate).
- **Fixed threshold.** 0.25 is SpeechBrain's default, not a threshold tuned for a deployed system.
  Real systems choose it from an equal error rate (EER) analysis.
- **English only, and accent transfer is partial.** The x-vector captures timbre well but not
  speaking rhythm or accent, so clones can sound "like me reading with someone else's accent".
- **No anti-spoofing countermeasure tested.** Production systems add a spoof detector (for example
  models from the ASVspoof challenges) in front of verification.

## Ethics

Voice cloning can be used for fraud and impersonation. This project uses only my own voice, and its
purpose is to show how weak voice-only authentication is so that it can be defended. Do not clone
anyone's voice without their explicit consent.

## Acknowledgements

[SpeechT5](https://arxiv.org/abs/2110.07205) (Ao et al., 2022), [HiFi-GAN](https://arxiv.org/abs/2010.05646)
(Kong et al., 2020), [ECAPA-TDNN](https://arxiv.org/abs/2005.07143) (Desplanques et al., 2020),
[x-vectors](https://www.danielpovey.com/files/2018_icassp_xvectors.pdf) (Snyder et al., 2018),
[SpeechBrain](https://speechbrain.github.io/), and [Hugging Face Transformers](https://github.com/huggingface/transformers).

## License

MIT
