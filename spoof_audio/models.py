"""The three pretrained models: speaker encoder, SpeechT5 + HiFi-GAN, ECAPA verifier.

Nothing here is trained or fine-tuned. All weights are downloaded from the
Hugging Face Hub on first use and cached locally.

* ``SpeakerEncoder``  - SpeechBrain x-vector model trained on VoxCeleb. Turns a
  voice recording into a 512-number "voice fingerprint" (speaker embedding).
* ``VoiceCloner``     - Microsoft SpeechT5 text-to-speech, fine-tuned on
  LibriTTS, plus the SpeechT5 HiFi-GAN vocoder. Turns text + embedding into
  speech in that voice.
* ``SpeakerVerifier`` - SpeechBrain ECAPA-TDNN trained on VoxCeleb. Scores
  whether two clips come from the same speaker; used as the "victim" system the
  cloned audio tries to fool.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE

TTS_CHECKPOINT = "microsoft/speecht5_tts"
VOCODER_CHECKPOINT = "microsoft/speecht5_hifigan"
XVECTOR_CHECKPOINT = "speechbrain/spkrec-xvect-voxceleb"
ECAPA_CHECKPOINT = "speechbrain/spkrec-ecapa-voxceleb"

# SpeechBrain's own default decision threshold for this ECAPA model.
DEFAULT_THRESHOLD = 0.25


def pick_device(prefer_gpu: bool = True) -> str:
    """Use the GPU when one is available, otherwise the CPU.

    The original notebook forced CPU so it would always run on free Colab. Every
    model here is small enough for CPU, a GPU just makes generation faster.
    """
    import torch

    return "cuda" if prefer_gpu and torch.cuda.is_available() else "cpu"


def _speechbrain_classes():
    # ``speechbrain.pretrained`` (used in the original notebook) is deprecated
    # since SpeechBrain 1.0; ``speechbrain.inference`` is the current location.
    try:
        from speechbrain.inference.speaker import EncoderClassifier, SpeakerRecognition
    except ImportError:  # SpeechBrain < 1.0
        from speechbrain.pretrained import EncoderClassifier, SpeakerRecognition
    return EncoderClassifier, SpeakerRecognition


def _to_batch(audio: np.ndarray):
    import torch

    return torch.as_tensor(np.asarray(audio, dtype=np.float32)).unsqueeze(0)


class SpeakerEncoder:
    """Turn a voice recording into a 512-dimensional x-vector."""

    def __init__(self, device: str = "cpu", savedir: str = "pretrained_models/spkrec-xvect"):
        EncoderClassifier, _ = _speechbrain_classes()
        self.device = device
        self.model = EncoderClassifier.from_hparams(
            source=XVECTOR_CHECKPOINT, savedir=savedir, run_opts={"device": device}
        )

    def embed(self, audio: np.ndarray):
        """Return a (1, 512) L2-normalised speaker embedding tensor.

        SpeechT5 was fine-tuned with x-vectors from this exact model, L2
        normalised, so we do the same here. The x-vector is already 512 numbers
        long, so (unlike the original notebook) no slicing is needed.
        """
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            emb = self.model.encode_batch(_to_batch(audio).to(self.device))  # (1, 1, 512)
            emb = F.normalize(emb, dim=-1)
        return emb.reshape(1, -1).cpu()


class VoiceCloner:
    """SpeechT5 acoustic model + HiFi-GAN vocoder."""

    def __init__(self, device: str = "cpu"):
        from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

        self.device = device
        # processor: text -> token ids (the "text reader")
        self.processor = SpeechT5Processor.from_pretrained(TTS_CHECKPOINT)
        # model: token ids + speaker embedding -> mel spectrogram (the "brain")
        self.model = SpeechT5ForTextToSpeech.from_pretrained(TTS_CHECKPOINT).to(device).eval()
        # vocoder: mel spectrogram -> audible waveform (the "voice box")
        self.vocoder = SpeechT5HifiGan.from_pretrained(VOCODER_CHECKPOINT).to(device).eval()

    def synthesize(self, text: str, speaker_embedding) -> np.ndarray:
        """Speak ``text`` in the voice described by ``speaker_embedding``.

        Returns a 16 kHz float32 waveform.
        """
        import torch

        inputs = self.processor(text=text, return_tensors="pt")
        with torch.no_grad():
            speech = self.model.generate_speech(
                inputs["input_ids"].to(self.device),
                speaker_embedding.to(self.device),
                vocoder=self.vocoder,
            )
        return speech.cpu().numpy().astype(np.float32)


@dataclass
class VerificationResult:
    score: float
    threshold: float

    @property
    def accepted(self) -> bool:
        """True if the verifier believes both clips are the same speaker."""
        return self.score > self.threshold


class SpeakerVerifier:
    """ECAPA-TDNN speaker verification (the system we try to spoof)."""

    def __init__(
        self,
        device: str = "cpu",
        threshold: float = DEFAULT_THRESHOLD,
        savedir: str = "pretrained_models/spkrec-ecapa",
    ):
        _, SpeakerRecognition = _speechbrain_classes()
        self.device = device
        self.threshold = threshold
        self.model = SpeakerRecognition.from_hparams(
            source=ECAPA_CHECKPOINT, savedir=savedir, run_opts={"device": device}
        )

    def verify(self, enrolment: np.ndarray, test: np.ndarray) -> VerificationResult:
        """Cosine similarity between ECAPA embeddings of two 16 kHz waveforms.

        We pass waveforms rather than file paths so the result does not depend on
        torchaudio's file loading backend.
        """
        import torch

        with torch.no_grad():
            score, _ = self.model.verify_batch(
                _to_batch(enrolment).to(self.device),
                _to_batch(test).to(self.device),
                threshold=self.threshold,
            )
        return VerificationResult(score=float(score.item()), threshold=self.threshold)


__all__ = [
    "SAMPLE_RATE",
    "DEFAULT_THRESHOLD",
    "pick_device",
    "SpeakerEncoder",
    "VoiceCloner",
    "SpeakerVerifier",
    "VerificationResult",
]
