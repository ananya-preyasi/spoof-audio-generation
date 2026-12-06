"""Figures used in the README and the notebook."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _spectrogram_db(audio: np.ndarray) -> np.ndarray:
    """Short-time Fourier transform -> magnitude -> decibels."""
    import librosa

    return librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)


def _finish(fig, out: str | Path | None):
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        _plt().close(fig)  # saved to disk; don't also pop up in notebooks
    return fig


def waveform_and_spectrogram(clips: list[tuple[str, np.ndarray]], out=None, sr: int = SAMPLE_RATE):
    """One row per clip: waveform on the left, spectrogram on the right."""
    import librosa.display

    plt = _plt()
    fig, axes = plt.subplots(len(clips), 2, figsize=(14, 3.2 * len(clips)), squeeze=False)
    for row, (label, audio) in enumerate(clips):
        librosa.display.waveshow(audio, sr=sr, ax=axes[row, 0])
        axes[row, 0].set_title(f"{label}: waveform")
        axes[row, 0].set_ylabel("Amplitude")
        librosa.display.specshow(_spectrogram_db(audio), sr=sr, x_axis="time", y_axis="hz", ax=axes[row, 1])
        axes[row, 1].set_title(f"{label}: spectrogram")
    fig.tight_layout()
    return _finish(fig, out)


def preprocessing_comparison(original: np.ndarray, processed: np.ndarray, out=None, sr: int = SAMPLE_RATE):
    """Waveform before and after trimming / normalising."""
    import librosa.display

    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    librosa.display.waveshow(original, sr=sr, ax=axes[0])
    axes[0].set_title("Original recording")
    librosa.display.waveshow(processed, sr=sr, ax=axes[1])
    axes[1].set_title("Preprocessed (silence trimmed, peak-normalised)")
    fig.tight_layout()
    return _finish(fig, out)


def evaluation_charts(results: list[dict], threshold: float, out=None):
    """Bar charts of MFCC similarity, centroid difference and ECAPA score per sample."""
    plt = _plt()
    labels = [f"S{r['sample']}" for r in results]
    sims = [r["mfcc_similarity"] for r in results]
    diffs = [r["centroid_diff_hz"] for r in results]
    scores = [r["ecapa_score"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].bar(labels, sims, color="steelblue")
    axes[0].axhline(np.mean(sims), color="red", ls="--", label=f"Avg {np.mean(sims):.3f}")
    axes[0].set(title="MFCC cosine similarity\n(higher = more similar)", ylim=(0, 1))

    axes[1].bar(labels, diffs, color="coral")
    axes[1].axhline(np.mean(diffs), color="blue", ls="--", label=f"Avg {np.mean(diffs):.0f} Hz")
    axes[1].set(title="Spectral centroid difference\n(lower = closer timbre)", ylabel="Hz")

    colors = ["seagreen" if s > threshold else "grey" for s in scores]
    axes[2].bar(labels, scores, color=colors)
    axes[2].axhline(threshold, color="red", ls="--", label=f"Threshold {threshold}")
    axes[2].set(title="ECAPA verification score\n(above threshold = accepted as you)")

    for ax in axes:
        ax.legend()
        ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    return _finish(fig, out)
