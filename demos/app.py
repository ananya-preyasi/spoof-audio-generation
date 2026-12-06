"""
app.py - interactive demo for the Spoof Audio Generation project.

Run locally:   python app.py            (opens http://127.0.0.1:7860)
Run in Colab:  python app.py --share    (prints a public gradio.live link)

1. Upload or record a voice clip (10-30 s of clear speech works best).
2. Type what the clone should say.
3. Listen to the clone and see whether a speaker-verification model is fooled.
"""

import argparse

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from voice_clone import SAMPLE_RATE, SPOOF_THRESHOLD, VoiceCloner

_cloner = None


def get_cloner() -> VoiceCloner:
    """Load the models once, on the first click (keeps app start-up fast)."""
    global _cloner
    if _cloner is None:
        _cloner = VoiceCloner()
    return _cloner


def spectrogram_figure(reference: np.ndarray, generated: np.ndarray):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=False)
    for ax, audio, title in [(axes[0], reference, "Your real voice"),
                             (axes[1], generated, "Generated clone")]:
        db = librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)
        librosa.display.specshow(db, sr=SAMPLE_RATE, x_axis="time", y_axis="hz", ax=ax)
        ax.set_title(title)
        ax.set_ylim(0, 8000)
    fig.tight_layout()
    return fig


def run(voice_path, text, check_path, add_noise, threshold):
    if not voice_path:
        raise gr.Error("Please upload or record a voice clip first.")
    if not text or not text.strip():
        raise gr.Error("Please type something for the clone to say.")

    cloner = get_cloner()
    r = cloner.clone(voice_path, text, noise_factor=0.002 if add_noise else 0.0,
                     check_path=check_path or None)

    # Re-apply the user's threshold (the score itself does not change).
    score = r["verification"].score
    fooled = score > threshold
    verdict = "FOOLED: the verifier accepts the clone as you" if fooled \
        else "NOT FOOLED: the verifier rejects the clone"

    lines = [
        f"### {verdict}",
        f"**Verification score:** {score:.3f}  (threshold {threshold:.2f}, "
        f"compared against your {r['verified_against']})",
    ]
    if r["real_vs_real"] is not None:
        lines.append(f"**Real vs real (sanity check):** {r['real_vs_real']:.3f}")
    lines += [
        f"**MFCC similarity:** {r['mfcc_similarity']:.3f}  (1.0 = identical timbre)",
        f"**Spectral centroid difference:** {r['centroid_diff_hz']:.0f} Hz  (lower = similar brightness)",
    ]
    return ((SAMPLE_RATE, r["generated"]), round(score, 4), "\n\n".join(lines),
            spectrogram_figure(r["reference"], r["generated"]))


EXAMPLE_TEXT = "Hi, this is not really me speaking. A computer generated this from a short recording of my voice."

with gr.Blocks(title="Spoof Audio Generation") as demo:
    gr.Markdown(
        "# Spoof Audio Generation\n"
        "Clone a voice from a short clip with **SpeechT5 + HiFi-GAN**, then test whether an "
        "**ECAPA speaker-verification** model can be fooled. Nothing is trained: the voice is "
        "captured as a 512-number speaker embedding.\n\n"
        "_Only use your own voice, or a voice you have permission to use._"
    )
    with gr.Row():
        with gr.Column():
            voice = gr.Audio(sources=["upload", "microphone"], type="filepath",
                             label="1. Voice to clone (10 to 30 s of clear speech)")
            text = gr.Textbox(label="2. What should the clone say?", value=EXAMPLE_TEXT, lines=3)
            with gr.Accordion("Options", open=False):
                check = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                 label="Separate recording for a fairer verification test (optional)")
                add_noise = gr.Checkbox(label="Add tiny Gaussian noise during preprocessing (original notebook setting)",
                                        value=False)
                threshold = gr.Slider(0.0, 1.0, value=SPOOF_THRESHOLD, step=0.01,
                                      label="Verification threshold (higher = stricter system)")
            go = gr.Button("3. Clone and verify", variant="primary")
        with gr.Column():
            out_audio = gr.Audio(label="Cloned voice", type="numpy")
            out_score = gr.Number(label="Verification score")
            out_report = gr.Markdown()
            out_plot = gr.Plot(label="Spectrograms")

    go.click(run, [voice, text, check, add_noise, threshold],
             [out_audio, out_score, out_report, out_plot])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public link (needed in Colab)")
    ap.add_argument("--preload", action="store_true", help="load the models before starting")
    args = ap.parse_args()
    if args.preload:
        get_cloner()
    demo.queue().launch(share=args.share)
