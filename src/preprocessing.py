"""
Audio Preprocessing Module
Handles audio conversion, silence trimming, peak normalization,
and Gaussian noise augmentation for conditioning speech synthesis.
"""

import os
from typing import Optional, Tuple
import numpy as np
import librosa
import soundfile as sf


def convert_to_wav(
    input_path: str,
    output_path: str,
    target_sr: int = 16000
) -> str:
    """
    Converts arbitrary input audio (m4a, mp3, flac, wav) to a 16kHz mono WAV file.
    Uses pydub if available; falls back to librosa + soundfile.
    
    Args:
        input_path: Path to the input audio file.
        output_path: Destination path for the converted WAV file.
        target_sr: Target sampling rate in Hz (default: 16000).
        
    Returns:
        Path to the converted WAV file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_frame_rate(target_sr).set_channels(1)
        audio.export(output_path, format="wav")
    except Exception:
        # Fallback for environments without ffmpeg/pydub configured
        y, sr = librosa.load(input_path, sr=target_sr, mono=True)
        sf.write(output_path, y, target_sr)
        
    return output_path


def preprocess_audio(
    input_path: str,
    output_path: Optional[str] = None,
    noise_factor: float = 0.002,
    target_sr: int = 16000,
    top_db: int = 20
) -> Tuple[np.ndarray, int]:
    """
    Executes the 3-step audio preprocessing pipeline used in the notebook:
    1. Trim leading and trailing silence (top_db=20).
    2. Normalize peak amplitude to prevent clipping and ensure volume consistency.
    3. Apply slight Gaussian noise augmentation to regularize the embedding signal.
    
    Args:
        input_path: Path to the source audio file.
        output_path: Optional destination path to save the preprocessed WAV file.
        noise_factor: Standard deviation of Gaussian noise for augmentation (default: 0.002).
        target_sr: Target sampling rate (SpeechT5 requires 16000 Hz).
        top_db: Silence threshold in decibels below peak (default: 20 dB).
        
    Returns:
        Tuple of (preprocessed_audio_array, sampling_rate).
    """
    # Load audio forced to 16 kHz mono
    audio, sr = librosa.load(input_path, sr=target_sr, mono=True)
    orig_duration = len(audio) / sr

    # Step 1: Trim leading and trailing silence
    audio_trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    trimmed_duration = len(audio_trimmed) / sr

    # Step 2: Peak amplitude normalization
    audio_normalized = audio_trimmed / (np.max(np.abs(audio_trimmed)) + 1e-9)

    # Step 3: Gaussian noise augmentation (heuristic regularization)
    if noise_factor > 0:
        noise = np.random.normal(0, noise_factor, audio_normalized.shape)
        audio_augmented = np.clip(audio_normalized + noise, -1.0, 1.0)
    else:
        audio_augmented = audio_normalized

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sf.write(output_path, audio_augmented, sr)

    return audio_augmented, sr


def plot_preprocessing_comparison(
    original_audio_path: str,
    processed_audio_path: str,
    save_path: Optional[str] = None
) -> None:
    """
    Plots the waveform comparison between the raw original recording and the preprocessed audio.
    """
    import matplotlib.pyplot as plt
    import librosa.display

    orig, sr_orig = librosa.load(original_audio_path, sr=16000)
    proc, sr_proc = librosa.load(processed_audio_path, sr=16000)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6))

    axes[0].set_title(f"Original Voice Recording ({len(orig)/sr_orig:.2f}s)")
    librosa.display.waveshow(orig, sr=sr_orig, ax=axes[0])
    axes[0].set_ylabel("Amplitude")

    axes[1].set_title(f"Preprocessed Voice: Trimmed, Normalized & Augmented ({len(proc)/sr_proc:.2f}s)")
    librosa.display.waveshow(proc, sr=sr_proc, ax=axes[1])
    axes[1].set_ylabel("Amplitude")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()
