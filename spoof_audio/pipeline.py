"""End-to-end experiment: clone a voice, then try to fool speaker verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import metrics, plots
from .audio import SAMPLE_RATE, load_audio, preprocess_audio, save_audio
from .models import DEFAULT_THRESHOLD, SpeakerEncoder, SpeakerVerifier, VoiceCloner, pick_device
from .sentences import DEFAULT_SENTENCES


def run(
    voice_path: str,
    sentences: list[str] | None = None,
    out_dir: str = "outputs",
    threshold: float = DEFAULT_THRESHOLD,
    noise_factor: float = 0.0,
    device: str | None = None,
    make_plots: bool = True,
) -> dict:
    """Run the whole experiment and write audio, CSV, JSON and charts to ``out_dir``."""
    sentences = sentences or DEFAULT_SENTENCES
    out = Path(out_dir)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    device = device or pick_device()
    print(f"Device: {device}")

    # 1. Reference voice -> 16 kHz mono -> trimmed, normalised
    original = load_audio(voice_path)
    reference = preprocess_audio(original, noise_factor=noise_factor)
    save_audio(out / "reference_processed.wav", reference)

    # 2. Voice fingerprint (x-vector)
    print("Loading speaker encoder (x-vector)...")
    embedding = SpeakerEncoder(device).embed(reference)
    print(f"Speaker embedding shape: {tuple(embedding.shape)}")

    # 3. Text -> speech in that voice
    print("Loading SpeechT5 + HiFi-GAN...")
    cloner = VoiceCloner(device)
    generated = []
    for i, text in enumerate(sentences, start=1):
        print(f"Generating {i}/{len(sentences)}: {text[:60]}")
        wav = cloner.synthesize(text, embedding)
        save_audio(out / "samples" / f"sample_{i:02d}.wav", wav)
        generated.append(wav)

    # 4. Evaluation: signal metrics + the spoofing test
    print("Loading ECAPA speaker verifier...")
    verifier = SpeakerVerifier(device, threshold=threshold)
    results = []
    for i, (text, wav) in enumerate(zip(sentences, generated), start=1):
        v = verifier.verify(reference, wav)
        row = {"sample": i, "text": text, **metrics.compare(reference, wav),
               "ecapa_score": round(v.score, 4), "accepted": v.accepted}
        results.append(row)
        print(f"S{i:02d} | MFCC {row['mfcc_similarity']:.3f} | "
              f"centroid diff {row['centroid_diff_hz']:7.1f} Hz | "
              f"ECAPA {v.score:.3f} | {'ACCEPTED' if v.accepted else 'rejected'}")

    accepted = sum(r["accepted"] for r in results)
    summary = {
        "voice_file": Path(voice_path).name,
        "num_samples": len(results),
        "threshold": threshold,
        "spoof_success_rate": round(accepted / len(results), 4),
        "accepted": accepted,
        "mean_ecapa_score": round(float(np.mean([r["ecapa_score"] for r in results])), 4),
        "mean_mfcc_similarity": round(float(np.mean([r["mfcc_similarity"] for r in results])), 4),
        "mean_centroid_diff_hz": round(float(np.mean([r["centroid_diff_hz"] for r in results])), 2),
        "reference_centroid_hz": round(metrics.spectral_centroid(reference), 2),
        "reference_zcr": round(metrics.zero_crossing_rate(reference), 4),
    }
    print(f"\nSpoof success rate: {accepted}/{len(results)} "
          f"({summary['spoof_success_rate']:.0%}) at threshold {threshold}")

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if make_plots:
        plots.preprocessing_comparison(original, reference, out / "preprocessing_comparison.png")
        plots.waveform_and_spectrogram(
            [("Real voice", reference), ("Generated sample 1", generated[0])],
            out / "real_vs_generated.png",
        )
        plots.evaluation_charts(results, threshold, out / "evaluation_metrics.png")

    return {"summary": summary, "results": results, "generated": generated, "reference": reference}


__all__ = ["run", "SAMPLE_RATE"]
