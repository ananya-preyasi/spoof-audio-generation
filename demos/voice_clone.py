"""
voice_clone.py - the core of the Spoof Audio Generation project.

Pipeline (zero-shot voice cloning, nothing is trained):

    your recording
      -> preprocess (16 kHz mono, trim silence, peak-normalise, optional tiny noise)
      -> speaker embedding (SpeechBrain x-vector, 512 numbers = "voice fingerprint")
      -> SpeechT5 text-to-speech (text + fingerprint -> mel spectrogram)
      -> HiFi-GAN vocoder (mel spectrogram -> audio waveform)
      -> evaluation (ECAPA speaker verification score, MFCC similarity, spectral centroid)

All models are pretrained and downloaded from the Hugging Face Hub on first use:
  * microsoft/speecht5_tts           - text-to-speech model (fine-tuned on LibriTTS)
  * microsoft/speecht5_hifigan       - pretrained HiFi-GAN vocoder (no GAN training here)
  * speechbrain/spkrec-xvect-voxceleb - x-vector speaker encoder (makes the 512-d embedding)
  * speechbrain/spkrec-ecapa-voxceleb - ECAPA-TDNN speaker verification ("the system we try to fool")

Only clone voices of people who have given consent (e.g. your own).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import librosa
import numpy as np
import torch

SAMPLE_RATE = 16_000          # SpeechT5 and both SpeechBrain models all work at 16 kHz
SPOOF_THRESHOLD = 0.25        # default decision threshold of the SpeechBrain ECAPA verifier


# --------------------------------------------------------------------------------------
# 1. Audio preprocessing
# --------------------------------------------------------------------------------------
def load_audio(path: str) -> np.ndarray:
    """Load any audio file (wav, m4a, mp3, ...) as 16 kHz mono float32 in [-1, 1]."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def preprocess(audio: np.ndarray, top_db: int = 20, noise_factor: float = 0.0,
               seed: int | None = 0) -> np.ndarray:
    """Clean up a voice recording before extracting the speaker embedding.

    1. Trim leading/trailing silence (silence carries no information about the voice).
    2. Peak-normalise so the loudest point is 1.0 (removes volume differences between phones).
    3. Optionally add a tiny amount of Gaussian noise (noise_factor, e.g. 0.002).
       This is a robustness experiment, not noise removal, and nothing is trained,
       so it is not about overfitting. It just checks the embedding is stable.
    """
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    if trimmed.size == 0:
        raise ValueError("The recording is silent after trimming. Please record again.")
    out = trimmed / (np.max(np.abs(trimmed)) + 1e-9)
    if noise_factor > 0:
        rng = np.random.default_rng(seed)
        out = np.clip(out + rng.normal(0, noise_factor, out.shape), -1.0, 1.0)
    return out.astype(np.float32)


def split_sentences(text: str, max_chars: int = 250) -> list[str]:
    """SpeechT5 gets unstable on long inputs, so speak long text one sentence at a time."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    chunks: list[str] = []
    for p in parts:
        while len(p) > max_chars:                     # very long sentence: cut at a space
            cut = p.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            chunks.append(p)
    return chunks


# --------------------------------------------------------------------------------------
# 2. Evaluation metrics (simple acoustic ones, computed with librosa)
# --------------------------------------------------------------------------------------
def mfcc_cosine_similarity(a: np.ndarray, b: np.ndarray, n_mfcc: int = 13) -> float:
    """Average MFCC vector of each clip, then cosine similarity (1 = identical timbre)."""
    ma = librosa.feature.mfcc(y=a, sr=SAMPLE_RATE, n_mfcc=n_mfcc).mean(axis=1)
    mb = librosa.feature.mfcc(y=b, sr=SAMPLE_RATE, n_mfcc=n_mfcc).mean(axis=1)
    return float(np.dot(ma, mb) / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-9))


def spectral_centroid_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Difference in average 'brightness' (centre of mass of the spectrum), in Hz."""
    ca = librosa.feature.spectral_centroid(y=a, sr=SAMPLE_RATE).mean()
    cb = librosa.feature.spectral_centroid(y=b, sr=SAMPLE_RATE).mean()
    return float(abs(ca - cb))


# --------------------------------------------------------------------------------------
# 3. The models
# --------------------------------------------------------------------------------------
@dataclass
class Verification:
    score: float          # cosine similarity of ECAPA embeddings, roughly -1..1
    spoofed: bool         # score > threshold, i.e. the verifier says "same speaker"
    threshold: float


class VoiceCloner:
    """Loads the four pretrained models once and exposes clone / verify helpers."""

    def __init__(self, device: str | None = None, cache_dir: str = "pretrained_models"):
        # Your original notebook forced CPU so it always runs on free Colab.
        # Here we use a GPU if one is available, and fall back to CPU otherwise.
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor
        # speechbrain.pretrained is deprecated; speechbrain.inference is the current module.
        from speechbrain.inference.speaker import EncoderClassifier, SpeakerRecognition

        print(f"Loading models on {self.device} (first run downloads ~1 GB)...")
        self.processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
        self.tts = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(self.device).eval()
        self.vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(self.device).eval()
        self.xvector = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-xvect-voxceleb",
            savedir=f"{cache_dir}/spkrec-xvect-voxceleb",
            run_opts={"device": self.device},
        )
        self.verifier = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=f"{cache_dir}/spkrec-ecapa-voxceleb",
            run_opts={"device": self.device},
        )
        print("All models loaded.")

    # -- speaker embedding ---------------------------------------------------------
    @torch.no_grad()
    def speaker_embedding(self, audio: np.ndarray) -> torch.Tensor:
        """512-d x-vector, L2-normalised, shape (1, 512): exactly what SpeechT5 expects.

        This is the same recipe Hugging Face used to build SpeechT5's speaker embeddings
        (CMU ARCTIC x-vectors), so the model sees embeddings like the ones it was trained on.
        """
        wav = torch.from_numpy(audio).unsqueeze(0).to(self.device)        # (1, samples)
        emb = self.xvector.encode_batch(wav)                               # (1, 1, 512)
        emb = torch.nn.functional.normalize(emb, dim=2)
        return emb.squeeze(1)                                              # (1, 512)

    # -- text to speech ---------------------------------------------------------------
    @torch.no_grad()
    def synthesize(self, text: str, embedding: torch.Tensor, pause_s: float = 0.25) -> np.ndarray:
        """Speak `text` in the voice described by `embedding`. Returns 16 kHz float32 audio."""
        pieces = []
        silence = np.zeros(int(pause_s * SAMPLE_RATE), dtype=np.float32)
        for sentence in split_sentences(text):
            inputs = self.processor(text=sentence, return_tensors="pt")
            speech = self.tts.generate_speech(
                inputs["input_ids"].to(self.device),
                embedding.to(self.device),
                vocoder=self.vocoder,            # mel spectrogram -> waveform
            )
            pieces += [speech.cpu().numpy().astype(np.float32), silence]
        if not pieces:
            raise ValueError("Please type some text to speak.")
        return np.concatenate(pieces[:-1])

    # -- verification (the "attack" success test) ---------------------------------
    @torch.no_grad()
    def verify(self, reference: np.ndarray, test: np.ndarray,
               threshold: float = SPOOF_THRESHOLD) -> Verification:
        """Ask the ECAPA speaker-verification model: are these two clips the same person?"""
        a = torch.from_numpy(reference).unsqueeze(0).to(self.device)
        b = torch.from_numpy(test).unsqueeze(0).to(self.device)
        score, _ = self.verifier.verify_batch(a, b, threshold=threshold)
        s = float(score.squeeze().item())
        return Verification(score=s, spoofed=s > threshold, threshold=threshold)

    # -- everything in one call ---------------------------------------------------------
    def clone(self, voice_path: str, text: str, noise_factor: float = 0.0,
              check_path: str | None = None) -> dict:
        """Full pipeline used by the app and the notebook.

        voice_path : the recording we clone from.
        check_path : optional second, different recording of the same person. Verifying
                     against a clip the model never saw is a fairer test than reusing
                     the cloning clip.
        """
        raw = load_audio(voice_path)
        reference = preprocess(raw, noise_factor=noise_factor)
        emb = self.speaker_embedding(reference)
        generated = self.synthesize(text, emb)

        check = preprocess(load_audio(check_path)) if check_path else reference
        result = {
            "generated": generated,
            "reference": reference,
            "embedding": emb,
            "verification": self.verify(check, generated),
            "verified_against": "separate recording" if check_path else "cloning recording",
            "mfcc_similarity": mfcc_cosine_similarity(reference, generated),
            "centroid_diff_hz": spectral_centroid_diff(reference, generated),
            # Sanity check: the real voice compared with itself should score high.
            "real_vs_real": self.verify(check, reference).score if check_path else None,
        }
        return result
