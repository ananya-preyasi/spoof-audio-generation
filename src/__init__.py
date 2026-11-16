"""
Speaker-Conditioned Speech Synthesis and Voice Cloning
Pipeline modules for audio preprocessing, speaker embedding extraction,
SpeechT5 text-to-speech generation with HiFi-GAN vocoding, and multi-metric evaluation.
"""

from .preprocessing import preprocess_audio, convert_to_wav
from .speaker_embedding import load_speaker_encoder, extract_speaker_embedding
from .speech_generation import load_tts_pipeline, generate_speech, DEFAULT_SENTENCES
from .evaluation import (
    compute_mfcc_similarity,
    compute_spectral_centroid_diff,
    compute_zero_crossing_rate,
    load_verification_model,
    verify_speaker,
    evaluate_samples
)

__all__ = [
    "preprocess_audio",
    "convert_to_wav",
    "load_speaker_encoder",
    "extract_speaker_embedding",
    "load_tts_pipeline",
    "generate_speech",
    "DEFAULT_SENTENCES",
    "compute_mfcc_similarity",
    "compute_spectral_centroid_diff",
    "compute_zero_crossing_rate",
    "load_verification_model",
    "verify_speaker",
    "evaluate_samples",
]
