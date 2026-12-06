"""Zero-shot voice cloning with SpeechT5 and a speaker-verification spoofing test.

Pipeline:
    reference recording -> preprocess -> x-vector speaker embedding
    -> SpeechT5 (text -> mel spectrogram) -> HiFi-GAN vocoder (mel -> waveform)
    -> evaluation (MFCC similarity, spectral centroid, ECAPA speaker verification)

Heavy dependencies (torch, transformers, speechbrain) are imported lazily inside
the functions that need them, so the audio utilities and metrics can be used
and tested without downloading any models.
"""

from .audio import SAMPLE_RATE, load_audio, preprocess_audio, save_audio
from .sentences import DEFAULT_SENTENCES

__all__ = [
    "SAMPLE_RATE",
    "load_audio",
    "preprocess_audio",
    "save_audio",
    "DEFAULT_SENTENCES",
]

__version__ = "1.0.0"
