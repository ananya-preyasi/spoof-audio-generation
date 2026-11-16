"""
Evaluation Module
Computes acoustic and biometric similarity metrics between real and synthetic speech:
1. MFCC Cosine Similarity (timbral envelope correlation)
2. Spectral Centroid Difference (frequency distribution / brightness offset)
3. Zero-Crossing Rate (signal noisiness / sharpness)
4. ECAPA-TDNN Automatic Speaker Verification (biometric verification acceptance)
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import librosa
import soundfile as sf


def compute_mfcc_similarity(
    audio_ref: np.ndarray,
    audio_deg: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 13
) -> float:
    """
    Computes cosine similarity between time-averaged Mel-Frequency Cepstral Coefficients (MFCCs).
    
    Important Interpretation Note:
    MFCC cosine similarity measures the correlation between acoustic spectral envelopes (timbre).
    A score of 0.98 indicates close timbral match of the time-averaged cepstral distribution;
    it should NOT be interpreted as a percentage of voice identity or biometric authenticity.
    
    Args:
        audio_ref: Reference audio signal.
        audio_deg: Synthetic / comparison audio signal.
        sr: Audio sampling rate (default: 16000).
        n_mfcc: Number of cepstral coefficients to extract (default: 13).
        
    Returns:
        Cosine similarity value in [-1.0, 1.0].
    """
    mfcc_ref = np.mean(librosa.feature.mfcc(y=audio_ref, sr=sr, n_mfcc=n_mfcc), axis=1)
    mfcc_deg = np.mean(librosa.feature.mfcc(y=audio_deg, sr=sr, n_mfcc=n_mfcc), axis=1)

    norm_ref = np.linalg.norm(mfcc_ref)
    norm_deg = np.linalg.norm(mfcc_deg)

    if norm_ref == 0 or norm_deg == 0:
        return 0.0

    cosine_sim = float(np.dot(mfcc_ref, mfcc_deg) / (norm_ref * norm_deg))
    return round(cosine_sim, 4)


def compute_spectral_centroid_diff(
    audio_ref: np.ndarray,
    audio_deg: np.ndarray,
    sr: int = 16000
) -> float:
    """
    Computes the absolute difference in mean spectral centroid (in Hz) between reference and synthetic audio.
    Spectral centroid measures the 'center of mass' of the frequency spectrum (perceived brightness/sharpness).
    
    Args:
        audio_ref: Reference audio signal.
        audio_deg: Synthetic / comparison audio signal.
        sr: Audio sampling rate (default: 16000).
        
    Returns:
        Absolute difference in Hertz (Hz).
    """
    centroid_ref = float(np.mean(librosa.feature.spectral_centroid(y=audio_ref, sr=sr)))
    centroid_deg = float(np.mean(librosa.feature.spectral_centroid(y=audio_deg, sr=sr)))
    return round(abs(centroid_ref - centroid_deg), 2)


def compute_zero_crossing_rate(
    audio: np.ndarray
) -> float:
    """
    Computes the mean zero-crossing rate of an audio signal.
    Measures how often the signal changes algebraic sign; higher values indicate
    higher frequency oscillations or unvoiced / noisy components.
    """
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=audio)))
    return round(zcr, 4)


def load_verification_model(
    source: str = "speechbrain/spkrec-ecapa-voxceleb",
    savedir: str = "models/spkrec-ecapa",
    device: str = "cpu"
):
    """
    Loads SpeechBrain's pretrained ECAPA-TDNN speaker verification model.
    
    Important Note:
    ECAPA-TDNN is an Automatic Speaker Verification (ASV) model, NOT an anti-spoofing detector.
    It computes biometric embedding similarity to determine whether two recordings belong
    to the same speaker identity.
    
    Args:
        source: Pretrained checkpoint identifier.
        savedir: Directory to cache model weights.
        device: Device to place the model on ("cpu" or "cuda").
        
    Returns:
        Loaded SpeakerRecognition instance.
    """
    try:
        from speechbrain.inference.speaker import SpeakerRecognition
    except ImportError:
        from speechbrain.pretrained import SpeakerRecognition

    os.makedirs(savedir, exist_ok=True)
    model = SpeakerRecognition.from_hparams(
        source=source,
        savedir=savedir,
        run_opts={"device": device}
    )
    return model


def verify_speaker(
    ref_audio_path: str,
    comparison_audio_path: str,
    verification_model=None,
    threshold: float = 0.25,
    device: str = "cpu"
) -> Tuple[float, bool]:
    """
    Runs speaker verification between enrollment reference audio and comparison audio.
    
    Args:
        ref_audio_path: Path to reference enrollment WAV file.
        comparison_audio_path: Path to comparison/synthetic WAV file.
        verification_model: Preloaded SpeakerRecognition instance (or None to load default).
        threshold: Decision threshold for speaker verification acceptance (default: 0.25).
        device: Device to run inference on.
        
    Returns:
        Tuple of (similarity_score, accepted_as_same_speaker_flag).
    """
    if verification_model is None:
        verification_model = load_verification_model(device=device)

    score, _ = verification_model.verify_files(ref_audio_path, comparison_audio_path)
    score_val = round(float(score.item()), 4)
    accepted = score_val > threshold
    return score_val, accepted


def evaluate_samples(
    ref_audio_path: str,
    generated_audio_paths: List[str],
    verification_model=None,
    asv_threshold: float = 0.25,
    sr: int = 16000
) -> pd.DataFrame:
    """
    Evaluates a collection of generated speech samples against the reference audio
    across MFCC cosine similarity, spectral centroid difference, and ASV verification score.
    
    Args:
        ref_audio_path: Path to reference voice WAV file.
        generated_audio_paths: List of paths to synthetic WAV files.
        verification_model: Optional preloaded SpeakerRecognition model.
        asv_threshold: Decision threshold for ECAPA-TDNN verification (default: 0.25).
        sr: Audio sampling rate (default: 16000).
        
    Returns:
        DataFrame containing per-sample metrics and overall averages.
    """
    ref_audio, _ = librosa.load(ref_audio_path, sr=sr, mono=True)
    rows = []

    for i, path in enumerate(generated_audio_paths):
        gen_audio, _ = librosa.load(path, sr=sr, mono=True)
        mfcc_sim = compute_mfcc_similarity(ref_audio, gen_audio, sr=sr)
        spec_diff = compute_spectral_centroid_diff(ref_audio, gen_audio, sr=sr)

        asv_score = None
        asv_accepted = None
        if verification_model is not None:
            asv_score, asv_accepted = verify_speaker(
                ref_audio_path, path, verification_model, threshold=asv_threshold
            )

        rows.append({
            "sample_index": i + 1,
            "filename": os.path.basename(path),
            "mfcc_similarity": mfcc_sim,
            "spectral_diff_hz": spec_diff,
            "asv_score": asv_score,
            "asv_accepted": asv_accepted
        })

    return pd.DataFrame(rows)


def plot_evaluation_metrics(
    metrics_df: pd.DataFrame,
    asv_threshold: float = 0.25,
    save_path: Optional[str] = None
) -> None:
    """
    Generates a 3-panel bar chart visualizing MFCC Similarity, Spectral Difference,
    and ASV Verification Scores across all samples (reproducing Cell 49).
    """
    import matplotlib.pyplot as plt

    samples = [f"S{r['sample_index']}" for _, r in metrics_df.iterrows()]
    similarities = metrics_df["mfcc_similarity"].tolist()
    diffs = metrics_df["spectral_diff_hz"].tolist()
    has_asv = "asv_score" in metrics_df.columns and metrics_df["asv_score"].notnull().all()

    avg_sim = np.mean(similarities)
    avg_diff = np.mean(diffs)

    ncols = 3 if has_asv else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5))

    # Panel 1: MFCC Cosine Similarity
    axes[0].bar(samples, similarities, color="steelblue")
    axes[0].axhline(y=avg_sim, color="red", linestyle="--", label=f"Avg: {avg_sim:.4f}")
    axes[0].set_title("MFCC Cosine Similarity\n(Higher = Closer Timbral Match)")
    axes[0].set_ylabel("Cosine Similarity")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=90)

    # Panel 2: Spectral Centroid Difference
    axes[1].bar(samples, diffs, color="coral")
    axes[1].axhline(y=avg_diff, color="blue", linestyle="--", label=f"Avg: {avg_diff:.2f}")
    axes[1].set_title("Spectral Centroid Difference\n(Frequency Difference in Hz)")
    axes[1].set_ylabel("Difference (Hz)")
    axes[1].legend()
    axes[1].tick_params(axis="x", rotation=90)

    # Panel 3: ASV Verification Score (if available)
    if has_asv:
        asv_scores = metrics_df["asv_score"].tolist()
        axes[2].bar(samples, asv_scores, color="green")
        axes[2].axhline(y=asv_threshold, color="red", linestyle="--", label=f"Threshold: {asv_threshold}")
        axes[2].set_title("ECAPA-TDNN Verification Score\n(Above Threshold = ASV Accepts Match)")
        axes[2].set_ylabel("Verification Score")
        axes[2].legend()
        axes[2].tick_params(axis="x", rotation=90)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()
