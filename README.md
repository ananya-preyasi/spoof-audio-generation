# Speaker-Conditioned Speech Synthesis and Voice Cloning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/)
[![SpeechBrain](https://img.shields.io/badge/SpeechBrain-1.0+-orange.svg)](https://speechbrain.github.io/)

> **Academic Project — Deep Learning (DSE316 Assignment 3)**  
> An experimental study on zero-shot speaker-conditioned text-to-speech (TTS) synthesis and voice cloning using **Microsoft SpeechT5**, **HiFi-GAN**, and **SpeechBrain x-vector embeddings**, evaluated through acoustic spectral analysis and **ECAPA-TDNN** Automatic Speaker Verification (ASV).

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Architecture and Model Components](#3-architecture-and-model-components)
4. [Pipeline Workflow](#4-pipeline-workflow)
5. [Audio Preprocessing and Engineering Justification](#5-audio-preprocessing-and-engineering-justification)
6. [Speaker Embedding Extraction](#6-speaker-embedding-extraction)
7. [SpeechT5 and HiFi-GAN Vocoding](#7-speecht5-and-hifi-gan-vocoding)
8. [Evaluation Metrics and Experimental Results](#8-evaluation-metrics-and-experimental-results)
9. [Limitations and Ethical Considerations](#9-limitations-and-ethical-considerations)
10. [Repository Structure](#10-repository-structure)
11. [Installation and Environment Setup](#11-installation-and-environment-setup)
12. [Execution Instructions and Pretrained Checkpoints](#12-execution-instructions-and-pretrained-checkpoints)
13. [Interview Discussion Guide](#13-interview-discussion-guide)

---

## 1. Project Overview

This project explores **voice cloning and synthetic speech generation** conditioned on a short enrollment audio recording. Using a single 32.92-second raw phone recording of the author's voice, the system:
1. Cleanses and prepares the enrollment audio via a dedicated audio preprocessing pipeline.
2. Extracts a 512-dimensional speaker identity embedding (x-vector).
3. Conditions Microsoft SpeechT5 and HiFi-GAN to synthesize **15 phonetically and semantically diverse sentences** in the cloned voice.
4. Evaluates synthesis quality and biometric impersonation capability across three distinct evaluation axes: **MFCC Cosine Similarity**, **Spectral Centroid Difference**, and **ECAPA-TDNN Speaker Verification**.

### Component Provenance & Attribution

To maintain scientific integrity and academic transparency:
- **Pretrained Checkpoints (Used As-Is)**:
  - `microsoft/speecht5_tts`: Pretrained sequence-to-sequence TTS model (trained on LJ Speech and LibriTTS).
  - `microsoft/speecht5_hifigan`: Pretrained neural vocoder (converts mel-spectrograms to 16 kHz waveforms).
  - `speechbrain/spkrec-xvect-voxceleb`: Pretrained x-vector speaker encoder (trained on VoxCeleb).
  - `speechbrain/spkrec-ecapa-voxceleb`: Pretrained ECAPA-TDNN speaker recognition model (trained on VoxCeleb).
- **Authored / Engineered in this Project**:
  - Audio preprocessing pipeline (silence trimming, peak amplitude normalization, Gaussian noise augmentation).
  - Embedding adaptation and dimension slicing for SpeechT5 conditioning (`(1, 512)`).
  - Multi-metric evaluation harness (timbral similarity, spectral centroid offset, ASV spoofing success rate).
  - Acoustic comparative analysis (LJ Speech vs. Enrollment Voice vs. Cloned Output).

---

## 2. Problem Statement

Modern text-to-speech architectures increasingly support **zero-shot voice cloning**, where a model synthesizes speech in an unseen speaker's voice using only a brief reference recording, without fine-tuning model weights.

This capability introduces two critical research and engineering questions:
1. **Acoustic Fidelity**: How closely does the synthesized speech match the spectral profile, timbre, and frequency distribution of the reference speaker?
2. **Biometric Vulnerability (Spoofing)**: Can zero-shot synthetic audio fool commercial or state-of-the-art **Automatic Speaker Verification (ASV)** systems into accepting the synthetic sample as the authentic speaker?

---

## 3. Architecture and Model Components

| Component | Architecture / Model | Checkpoint Source | Primary Function |
| :--- | :--- | :--- | :--- |
| **Speaker Encoder** | Time-Delay Neural Network (TDNN) x-vector | `speechbrain/spkrec-xvect-voxceleb` | Encodes variable-length enrollment audio into a compact speaker identity vector. |
| **TTS Frontend & Acoustic Model** | Transformer Encoder-Decoder (SpeechT5) | `microsoft/speecht5_tts` | Converts text token IDs + speaker embedding into intermediate mel-spectrograms. |
| **Neural Vocoder** | HiFi-GAN (Generator with Multi-Period Discriminator) | `microsoft/speecht5_hifigan` | Converts 80-bin mel-spectrograms into 16 kHz time-domain audio waveforms. |
| **Speaker Verification (ASV)** | ECAPA-TDNN (Emphasized Channel Attention) | `speechbrain/spkrec-ecapa-voxceleb` | Computes cosine distance between reference voice and synthetic samples for verification. |

---

## 4. Pipeline Workflow

```mermaid
flowchart TD
    subgraph Enrollment ["1. Enrollment & Preprocessing"]
        A["Raw Voice Recording\n(32.92s, phone mic)"] --> B["Format Conversion\n(16 kHz Mono WAV)"]
        B --> C["Silence Trimming\n(top_db = 20)"]
        C --> D["Peak Normalization\n(Unit range [-1, 1])"]
        D --> E["Gaussian Noise\nAugmentation (σ = 0.002)"]
    end

    subgraph Conditioning ["2. Speaker Embedding"]
        E --> F["SpeechBrain x-vector\n(TDNN on VoxCeleb)"]
        F --> G["Embedding Slicing & Reshaping\nShape: (1, 512)"]
    end

    subgraph Synthesis ["3. Speech Synthesis Pipeline"]
        H["Input Text Sentence\n(1 of 15 prompts)"] --> I["SpeechT5 Processor\n(Tokenization)"]
        I --> J["SpeechT5 Acoustic Model\n(Transformer Seq2Seq)"]
        G -.->|Conditioning Vector| J
        J --> K["Mel-Spectrogram\n(Frequency Representation)"]
        K --> L["HiFi-GAN Neural Vocoder\n(GAN Generator)"]
        L --> M["Synthesized Speech\n(16 kHz Mono WAV)"]
    end

    subgraph Evaluation ["4. Multi-Metric Evaluation"]
        M --> N["MFCC Cosine Similarity\n(Timbral Envelope)"]
        M --> O["Spectral Centroid Difference\n(Perceived Brightness)"]
        M --> P["ECAPA-TDNN Verification\n(ASV Threshold: 0.25)"]
        E -.->|Reference Voice| N
        E -.->|Reference Voice| O
        E -.->|Reference Voice| P
    end
```

---

## 5. Audio Preprocessing and Engineering Justification

Raw consumer recordings (e.g. from smartphones) contain room reverberation, uneven loudness, background hum, and leading/trailing silence. Feeding raw audio directly into an x-vector encoder introduces acoustic noise into the speaker embedding.

The preprocessing pipeline implements three sequential stages:

1. **Leading & Trailing Silence Trimming** (`librosa.effects.trim(audio, top_db=20)`):
   - *Result*: Reduced enrollment recording from **32.92 seconds to 27.14 seconds** (removed 5.78s of inactive recording).
   - *Justification*: Prevents silent frames from diluting the statistical pooling layers of the speaker encoder.
2. **Peak Amplitude Normalization** (`audio / (np.max(np.abs(audio)) + 1e-9)`):
   - *Justification*: Balances signal energy to \([-1.0, 1.0]\), standardizing dynamic range across the encoder.
3. **Gaussian Noise Augmentation** (`audio + N(0, 0.002)`):
   - *Justification*: Acts as a heuristic regularization step to make the extracted embedding robust to minor variations.
   - *Academic Clarification*: This augmentation was applied as an engineered design choice; an empirical ablation isolating with-noise vs. without-noise performance was not conducted in the notebook.

![Preprocessing Comparison](results/figures/preprocessing_comparison.png)

---

## 6. Speaker Embedding Extraction

The speaker embedding represents the acoustic and vocal tract characteristics (pitch range, formant patterns, timbre) of the speaker in a fixed-dimensional space:

1. **Model**: SpeechBrain's `spkrec-xvect-voxceleb` encodes the preprocessed signal using a deep Time-Delay Neural Network (TDNN) trained on thousands of speakers in the VoxCeleb dataset.
2. **Dimensional Alignment**:
   - The encoder extracts an embedding representing the speaker's vocal characteristics.
   - SpeechT5's conditioning interface expects an embedding of dimensionality `(1, 512)`.
   - The project truncates the representation to 512 dimensions (`your_embedding[:512].unsqueeze(0)`) to supply the required conditioning vector.

---

## 7. SpeechT5 and HiFi-GAN Vocoding

Speech synthesis is performed via a two-stage generative architecture:

### Stage 1: Acoustic Model (SpeechT5)
- **Architecture**: A Transformer-based unified multimodal framework (Dong et al., Microsoft).
- **Operation**: The text prompt is tokenized into token IDs. The Transformer decoder is conditioned on both the text representations and the 512-dimensional speaker embedding via cross-attention, generating an 80-bin **mel-spectrogram**.
- **Role of the Embedding**: Directly controls the pitch contour, formant envelope, and speaking cadence of the generated spectrogram.

### Stage 2: Neural Vocoder (HiFi-GAN)
- **Architecture**: Generative Adversarial Network specialized for high-fidelity audio synthesis (Kong et al.).
- **Generator**: Multi-receptive field fusion (MRF) modules with transposed convolutions that progressively upsample the mel-spectrogram into 16 kHz audio samples.
- **Why a GAN vocoder?**: Traditional vocoders (e.g. Griffin-Lim) or autoregressive vocoders (e.g. WaveNet) suffer from robotic artifacts or slow inference. HiFi-GAN generates realistic, crisp waveforms in a single fast forward pass.

---

## 8. Evaluation Metrics and Experimental Results

15 diverse test sentences were synthesized and evaluated against the preprocessed reference voice recording.

![Evaluation Metrics](results/figures/evaluation_metrics.png)

### Summary of Results

| Metric | Measured Value | Target / Baseline | Interpretation |
| :--- | :---: | :---: | :--- |
| **Mean MFCC Cosine Similarity** | **0.9874** | Closer to 1.0 = higher timbral correlation | Strong timbral envelope similarity between the time-averaged cepstra. |
| **Mean Spectral Centroid Difference** | **577.69 Hz** | Lower = closer frequency balance | Synthesized speech is slightly warmer/muffled compared to phone mic recording. |
| **Mean ECAPA-TDNN ASV Score** | **0.3915** | Threshold = 0.25 | All 15 samples comfortably exceed the verification threshold. |
| **ASV Spoof Acceptance Rate** | **15/15 (100.0%)** | > 0% represents successful impersonation | **100% biometric impersonation success** against this ASV system. |

### Per-Sample Detailed Metrics

| Sample ID | MFCC Similarity | Spectral Centroid Diff (Hz) | ECAPA-TDNN Score | ASV Accepted (Threshold = 0.25)? |
| :---: | :---: | :---: | :---: | :---: |
| `sample_01` | 0.9825 | 656.93 | 0.4054 | **YES** |
| `sample_02` | 0.9850 | 665.84 | 0.3736 | **YES** |
| `sample_03` | 0.9889 | 540.29 | 0.4402 | **YES** |
| `sample_04` | 0.9825 | 773.87 | 0.4139 | **YES** |
| `sample_05` | 0.9861 | 762.83 | 0.3903 | **YES** |
| `sample_06` | 0.9895 | 464.63 | 0.3834 | **YES** |
| `sample_07` | 0.9864 | 750.75 | 0.3650 | **YES** |
| `sample_08` | 0.9923 | 264.15 | 0.4477 | **YES** |
| `sample_09` | 0.9858 | 590.48 | 0.3972 | **YES** |
| `sample_10` | 0.9912 | 522.08 | 0.3953 | **YES** |
| `sample_11` | 0.9865 | 735.67 | 0.3139 | **YES** |
| `sample_12` | 0.9910 | 484.33 | 0.4014 | **YES** |
| `sample_13` | 0.9900 | 418.63 | 0.3674 | **YES** |
| `sample_14` | 0.9853 | 658.19 | 0.3399 | **YES** |
| `sample_15` | 0.9887 | 376.71 | 0.4382 | **YES** |

### Three-Way Acoustic Characteristic Comparison

To understand how the synthesized voice relates to both the training distribution (LJ Speech) and the target voice, acoustic parameters were compared:

| Audio Source | Spectral Centroid (Hz) | Zero-Crossing Rate (ZCR) | Acoustic Character |
| :--- | :---: | :---: | :--- |
| **LJ Speech (Reference Pretraining Data)** | 2254.35 | 0.2071 | High brightness, crisp studio conditions, higher female fundamental. |
| **Target Enrollment Voice (Real)** | 2014.98 | 0.1516 | Natural speech recording with room acoustics. |
| **Generated Speech (Cloned Output)** | 1358.05 | 0.0916 | Smooth, vocoded envelope; attenuated upper harmonics. |

![Spectrogram Comparison](results/figures/spectrogram_comparison.png)
![Three-Way Comparison](results/figures/three_way_comparison.png)

---

## 9. Limitations and Ethical Considerations

### Technical Limitations
1. **Time-Averaged Metric Bias**: Averaging MFCCs over the full temporal axis captures global vocal tract timbre but discards phonetic transitions and temporal dynamics.
2. **Dimension Slicing**: Truncating the x-vector to 512 dimensions discards higher-order embedding dimensions that may encode subtle speaker traits.
3. **Vocoder Smoothing**: The HiFi-GAN vocoder introduces slight spectral smoothing, resulting in lower spectral centroids (~1358 Hz vs. ~2014 Hz in natural speech).

### Ethical & Security Implications
- **Voice Biometric Vulnerabilities**: The 100% acceptance rate by ECAPA-TDNN proves that zero-shot cloned audio poses a real risk to voice-based authentication systems if no anti-spoofing countermeasures are deployed.
- **Essential Countermeasures**: Production ASV deployments must integrate dedicated anti-spoofing models (e.g. ASVspoof countermeasure architectures, phase irregularity detectors, or synthetic speech artifact classifiers).
- **Responsible Disclosure**: Raw personal recordings and synthetic voice models are protected under privacy guidelines and are not distributed publicly.

---

## 10. Repository Structure

```
spoof-audio-generation/
├── README.md                      # Comprehensive project documentation & interview guide
├── requirements.txt                # Specific pinned dependencies
├── .gitignore                      # Excludes audio files, checkpoints, and cache
│
├── notebooks/
│   └── DSE316_Assignment_3.ipynb  # Original Colab notebook with full execution history
│
├── src/
│   ├── __init__.py                 # Package initializer
│   ├── preprocessing.py           # Audio conversion, trimming, normalization, noise augmentation
│   ├── speaker_embedding.py       # SpeechBrain x-vector extraction & dimension formatting
│   ├── speech_generation.py       # SpeechT5 + HiFi-GAN text-to-speech inference
│   └── evaluation.py              # MFCC similarity, spectral centroid, ECAPA-TDNN verification
│
├── results/
│   ├── metrics/
│   │   ├── evaluation_metrics.csv # Per-sample metrics for all 15 sentences
│   │   └── summary_metrics.json   # Aggregate statistics & three-way comparison
│   └── figures/
│       ├── ljspeech_analysis.png         # LJ Speech waveform and spectrogram
│       ├── preprocessing_comparison.png  # Waveform before & after preprocessing
│       ├── spectrogram_comparison.png    # Spectrogram grid (Real vs Samples 1, 5, 10, 15)
│       ├── three_way_comparison.png      # Acoustic comparison (LJ vs Real vs Generated)
│       └── evaluation_metrics.png        # Bar charts of MFCC, Spectral Diff, ASV scores
│
└── samples/
    └── README.md                  # Manifest of all 15 sentences, specifications & privacy notes
```

---

## 11. Installation and Environment Setup

### Prerequisites
- Python 3.10 or higher.
- (Optional) CUDA-compatible GPU with PyTorch for faster inference; CPU inference is fully supported.
- `ffmpeg` installed on the system (required by `pydub` and `torchaudio` for non-WAV formats).

### Setup Instructions

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/spoof-audio-generation.git
cd spoof-audio-generation

# 2. Create and activate a virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 12. Execution Instructions and Pretrained Checkpoints

### Automatic Checkpoint Management
The code relies on Hugging Face and SpeechBrain pretrained weights. These download automatically on first run and are cached locally:
- `microsoft/speecht5_tts` (~585 MB)
- `microsoft/speecht5_hifigan` (~50 MB)
- `speechbrain/spkrec-xvect-voxceleb` (~17 MB)
- `speechbrain/spkrec-ecapa-voxceleb` (~83 MB)

### Running via Python API

```python
from src.preprocessing import preprocess_audio
from src.speaker_embedding import extract_speaker_embedding
from src.speech_generation import load_tts_pipeline, generate_speech
from src.evaluation import compute_mfcc_similarity, compute_spectral_centroid_diff

# 1. Preprocess reference voice
clean_audio, sr = preprocess_audio(
    input_path="path/to/my_voice.wav",
    output_path="path/to/my_voice_preprocessed.wav"
)

# 2. Extract speaker embedding (shape: (1, 512))
speaker_embedding = extract_speaker_embedding("path/to/my_voice_preprocessed.wav")

# 3. Load TTS models and synthesize speech
processor, model, vocoder = load_tts_pipeline()
speech = generate_speech(
    text="Decision making in the field of public policy involves high stakes.",
    speaker_embedding=speaker_embedding,
    processor=processor,
    model=model,
    vocoder=vocoder,
    output_path="output_sample.wav"
)

# 4. Evaluate acoustic similarity
mfcc_sim = compute_mfcc_similarity(clean_audio, speech)
spec_diff = compute_spectral_centroid_diff(clean_audio, speech)
print(f"MFCC Similarity: {mfcc_sim:.4f} | Spectral Diff: {spec_diff:.2f} Hz")
```

---

## 13. Interview Discussion Guide

*Key conceptual points to master for technical discussions:*

1. **"Did you train SpeechT5 or HiFi-GAN?"**
   > *"No. I used pretrained checkpoints (`microsoft/speecht5_tts` and `microsoft/speecht5_hifigan`). My primary engineering contribution was designing the enrollment preprocessing pipeline, extracting and aligning the speaker embeddings using SpeechBrain, and creating a multi-metric evaluation framework to benchmark acoustic fidelity and biometric verification vulnerability."*

2. **"Does 0.98 MFCC similarity mean the voice is 98% identical?"**
   > *"No. MFCC cosine similarity measures the angular alignment of the time-averaged cepstral feature vectors. A score of 0.98 indicates that the global timbral envelope and vocal tract filter characteristics are closely correlated, but it is not a linear percentage of speaker identity."*

3. **"Is ECAPA-TDNN an anti-spoofing detector?"**
   > *"No. ECAPA-TDNN is an Automatic Speaker Verification (ASV) model. Its job is to verify whether two audio samples belong to the same enrolled identity. The 100% acceptance rate means that the synthetic audio successfully fooled the ASV system at its standard operating threshold (0.25). Defending against this requires a separate anti-spoofing countermeasure model (e.g. ASVspoof countermeasure architecture)."*

4. **"Why did you use HiFi-GAN instead of Griffin-Lim?"**
   > *"Griffin-Lim is an iterative phase reconstruction algorithm that often produces robotic, metallic artifacts because it assumes a smooth spectrogram. HiFi-GAN uses generative adversarial training with multi-period discriminators to synthesize realistic high-frequency harmonic structures, resulting in natural sounding human speech."*

5. **"Why did you trim silence and normalize volume before extracting embeddings?"**
   > *"x-vector extraction uses statistical pooling across all temporal frames. If 20% of the recording is background silence, those silent frames dilute the mean and standard deviation representations of the speaker's vocal characteristics. Normalization prevents recording gain from distorting the energy distribution."*
