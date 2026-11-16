# Generated Speech Samples

This directory contains information and metadata regarding the **15 synthetic speech samples** generated in this project for speaker-conditioned text-to-speech synthesis and voice cloning evaluation.

---

## 1. Generation Pipeline & Audio Specifications

All samples were generated using the following pipeline:
- **Acoustic Model**: Pretrained Microsoft SpeechT5 (`microsoft/speecht5_tts`).
- **Speaker Conditioning**: 512-dimensional x-vector embedding extracted from reference speech using SpeechBrain (`speechbrain/spkrec-xvect-voxceleb`).
- **Neural Vocoder**: Pretrained SpeechT5 HiFi-GAN (`microsoft/speecht5_hifigan`) converting intermediate mel-spectrograms into time-domain waveforms.
- **Audio Format**: 16,000 Hz (16 kHz), 16-bit PCM, single-channel (mono) WAV.

---

## 2. Sample Manifest & Evaluation Results

Below is the complete list of 15 generated samples, their corresponding transcripts, and individual evaluation scores measured against the reference voice:

| Sample ID | Transcript | MFCC Similarity | Spectral Diff (Hz) | ECAPA-TDNN Score | ASV Accepted (Threshold 0.25)? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `sample_01.wav` | *Kindly download and execute the attached python file before coming to class tomorrow.* | 0.9825 | 656.93 | 0.4054 | **YES** |
| `sample_02.wav` | *I am not feeling well enough to attend today's lecture.* | 0.9850 | 665.84 | 0.3736 | **YES** |
| `sample_03.wav` | *Decision making in the field of public policy involves high stakes, in both money and lives.* | 0.9889 | 540.29 | 0.4402 | **YES** |
| `sample_04.wav` | *Variables in the real world are rarely all directly dependent on each other.* | 0.9825 | 773.87 | 0.4139 | **YES** |
| `sample_05.wav` | *I need to complete my coding assignment by April 12th.* | 0.9861 | 762.83 | 0.3903 | **YES** |
| `sample_06.wav` | *Generative adversarial networks consist of a generator and a discriminator.* | 0.9895 | 464.63 | 0.3834 | **YES** |
| `sample_07.wav` | *My name is Ananya Preyasi.* | 0.9864 | 750.75 | 0.3650 | **YES** |
| `sample_08.wav` | *Speech synthesis technology raises important ethical questions.* | 0.9923 | 264.15 | 0.4477 | **YES** |
| `sample_09.wav` | *An adversarial perturbation is a carefully crafted, imperceptible change to an input.* | 0.9858 | 590.48 | 0.3972 | **YES** |
| `sample_10.wav` | *The model has never heard me say this sentence before.* | 0.9912 | 522.08 | 0.3953 | **YES** |
| `sample_11.wav` | *Spoofed audio can be used maliciously to impersonate real people.* | 0.9865 | 735.67 | 0.3139 | **YES** |
| `sample_12.wav` | *Optimization is the act of obtaining the best result under any circumstances.* | 0.9910 | 484.33 | 0.4014 | **YES** |
| `sample_13.wav` | *Modern text to speech systems sound increasingly natural and human like.* | 0.9900 | 418.63 | 0.3674 | **YES** |
| `sample_14.wav` | *I recorded a short voice sample and the model cloned my voice from it.* | 0.9853 | 658.19 | 0.3399 | **YES** |
| `sample_15.wav` | *This is the final generated sample demonstrating voice cloning capabilities.* | 0.9887 | 376.71 | 0.4382 | **YES** |
| **Mean / Overall** | — | **0.9874** | **577.69 Hz** | **0.3915** | **15/15 (100.0%)** |

---

## 3. How to Obtain or Regenerate Samples Locally

To generate or regenerate the audio samples from Python without using the notebook:

```python
import torch
from src.speaker_embedding import extract_speaker_embedding
from src.speech_generation import load_tts_pipeline, generate_samples

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Extract speaker embedding from a preprocessed reference audio
speaker_embedding = extract_speaker_embedding(
    audio_path="path/to/reference_voice_preprocessed.wav",
    device=device
)

# 2. Load TTS components
processor, model, vocoder = load_tts_pipeline(device=device)

# 3. Generate all 15 samples into the samples/ directory
generate_samples(
    speaker_embedding=speaker_embedding,
    output_dir="samples/",
    processor=processor,
    model=model,
    vocoder=vocoder,
    device=device
)
```

---

## 4. Privacy & Biometrics Notice

- **Protection of Voice Biometrics**: In accordance with privacy and biometrics best practices, raw personal voice recordings and audio files (`*.wav`, `*.m4a`, `*.mp3`) are excluded from Git tracking via `.gitignore`.
- **Local Availability**: If you have extracted the generated `.wav` files locally, they remain on your local disk in this `samples/` folder for immediate inspection and listening, but will not be committed to remote public repositories.
