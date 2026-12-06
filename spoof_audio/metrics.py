"""Signal-level metrics that compare a generated clip with the real voice.

These are cheap, model-free sanity checks. The ECAPA verification score in
``models.SpeakerVerifier`` is the metric that actually answers "would this fool
a speaker verification system?".
"""

from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE


def mean_mfcc(audio: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = 13) -> np.ndarray:
    """Average the 13 MFCCs over time to get one fixed-length vector per clip.

    MFCCs summarise the shape of the spectrum on the mel (human hearing) scale,
    which mostly reflects the vocal tract, not the words.
    """
    import librosa

    return np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc), axis=1)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1 = same direction, 0 = unrelated, -1 = opposite."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def mfcc_similarity(reference: np.ndarray, generated: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Cosine similarity of time-averaged MFCC vectors.

    Caveat: the first coefficient (overall energy) is large and dominates the
    vector, so almost any two speech clips score high. Treat it as a coarse
    check, and compare scores between samples rather than reading the absolute
    value.
    """
    return cosine_similarity(mean_mfcc(reference, sr), mean_mfcc(generated, sr))


def spectral_centroid(audio: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Average "centre of mass" of the spectrum in Hz (higher = brighter)."""
    import librosa

    return float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr)))


def zero_crossing_rate(audio: np.ndarray) -> float:
    """Fraction of samples where the waveform changes sign (higher = noisier)."""
    import librosa

    return float(np.mean(librosa.feature.zero_crossing_rate(y=audio)))


def compare(reference: np.ndarray, generated: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """All signal-level metrics for one generated clip."""
    return {
        "mfcc_similarity": round(mfcc_similarity(reference, generated, sr), 4),
        "centroid_diff_hz": round(abs(spectral_centroid(reference, sr) - spectral_centroid(generated, sr)), 2),
        "duration_s": round(len(generated) / sr, 2),
    }
