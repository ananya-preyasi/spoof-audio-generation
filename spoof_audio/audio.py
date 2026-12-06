"""Loading, converting and preprocessing the reference voice recording."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Every model in this project (SpeechT5, its HiFi-GAN vocoder and both
# SpeechBrain speaker models) works on 16 kHz mono audio.
SAMPLE_RATE = 16_000


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load any audio file as a mono float32 waveform at ``sr`` Hz.

    Phone recordings are often .m4a/.aac, which soundfile cannot read. In that
    case we fall back to pydub, which decodes through ffmpeg.
    """
    import librosa

    path = str(path)
    try:
        audio, _ = librosa.load(path, sr=sr, mono=True)
        return audio.astype(np.float32)
    except Exception:
        from pydub import AudioSegment  # needs ffmpeg on the system

        seg = AudioSegment.from_file(path).set_frame_rate(sr).set_channels(1)
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
        return samples / float(1 << (8 * seg.sample_width - 1))


def save_audio(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    """Write a waveform to a 16-bit WAV file, creating folders as needed."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sr, subtype="PCM_16")
    return path


def trim_silence(audio: np.ndarray, top_db: float = 20) -> np.ndarray:
    """Remove leading and trailing silence (anything 20 dB below the peak)."""
    import librosa

    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed


def peak_normalize(audio: np.ndarray, peak: float = 1.0) -> np.ndarray:
    """Scale the waveform so its loudest sample has absolute value ``peak``."""
    return audio / (np.max(np.abs(audio)) + 1e-9) * peak


def add_gaussian_noise(
    audio: np.ndarray, noise_factor: float = 0.0, seed: int | None = 0
) -> np.ndarray:
    """Add a very small amount of white noise (dither).

    This ADDS noise, it does not remove it. Nothing in this project is trained,
    so it is not a regulariser against overfitting either. Its only effect is to
    slightly perturb the recording before the speaker embedding is computed, which
    lets you test how sensitive the embedding is to small changes. Set
    ``noise_factor=0`` to switch it off.
    """
    if noise_factor <= 0:
        return audio
    rng = np.random.default_rng(seed)
    noisy = audio + rng.normal(0.0, noise_factor, audio.shape)
    return np.clip(noisy, -1.0, 1.0).astype(np.float32)


def preprocess_audio(
    audio: np.ndarray,
    top_db: float = 20,
    noise_factor: float = 0.0,
    seed: int | None = 0,
    verbose: bool = True,
) -> np.ndarray:
    """Trim silence, peak-normalise, then optionally add a little noise.

    Silence carries no information about the speaker, and very quiet or very
    loud recordings shift the features the speaker encoder sees, so a trimmed,
    level-matched clip gives a more consistent embedding.
    """
    trimmed = trim_silence(audio, top_db=top_db)
    normalized = peak_normalize(trimmed)
    processed = add_gaussian_noise(normalized, noise_factor=noise_factor, seed=seed)
    if verbose:
        print(
            f"Trimmed silence: {len(audio) / SAMPLE_RATE:.2f}s -> "
            f"{len(trimmed) / SAMPLE_RATE:.2f}s | peak-normalised | "
            f"noise factor {noise_factor}"
        )
    return processed.astype(np.float32)
