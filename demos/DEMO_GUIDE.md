# Demo guide: Spoof Audio Generation

Two demos that share one code file (`voice_clone.py`):

| File | What it is | Use it to |
|---|---|---|
| `spoof_audio_demo.ipynb` | Colab notebook, runs top to bottom | Walk through the pipeline step by step, with plots and scores |
| `app.py` | Gradio web app | Live "wow" moment: record a voice, type a sentence, hear the clone, see if the verifier is fooled |

## Tonight (before the interview)

1. Open https://colab.research.google.com, then `File > Upload notebook` and pick `spoof_audio_demo.ipynb`.
2. `Runtime > Change runtime type > T4 GPU` (optional, faster). CPU also works.
3. `Runtime > Run all`. When the upload button appears, upload your voice clip (10 to 30 s, clear speech, quiet room).
4. Listen to the samples and note your numbers (spoof success rate, average score). These are the numbers you quote.
5. Leave the last cell running and try the app link once.
6. `File > Save a copy in Drive`, so the outputs (audio, plots, table) stay in the notebook even if the Wi-Fi fails tomorrow.
7. Backup: screen-record one run of the app (30 seconds is enough).

## In the interview (about 3 minutes)

1. **The question (20 s).** "Can a 20-second clip of my voice be turned into speech that fools a speaker-verification system? This matters for voice banking and phone authentication."
2. **The pipeline (40 s).** Scroll the notebook headings: preprocess, 512-number voice fingerprint, SpeechT5 makes a spectrogram, HiFi-GAN makes audio, ECAPA verifier judges it.
3. **Listen (30 s).** Play my real voice, then a clone of a sentence I never said.
4. **The result (30 s).** Show the score chart: bars above the red line fooled the verifier. Quote your spoof success rate.
5. **Live (60 s).** Open the app, type a sentence the interviewer suggests, play it, show the score.
6. **Honest limits (20 s).** Compared against the same clip used for cloning (flatters results; the app can test against a second recording). Zero-shot cloning captures timbre better than accent or rhythm. Nothing was trained.

## Running the app outside Colab

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
python app.py --share    # also prints a public link
```

## What changed from the original notebook (and why)

- `speechbrain.pretrained` is deprecated, so the code uses `speechbrain.inference`.
- The speaker embedding is now L2-normalised. That is how SpeechT5's own training embeddings were made, so the clone should sound closer.
- Audio is loaded with librosa, not `torchaudio.load`, which newer torchaudio versions no longer support without extra packages.
- The 2.6 GB LJ Speech download is gone. SpeechT5 TTS was fine-tuned on LibriTTS, not LJ Speech, so that comparison was not showing what it claimed.
- The tiny Gaussian noise step is now optional (off by default). It adds noise rather than removing it, and since nothing is trained it is not about overfitting.
- Uses the GPU if there is one, CPU otherwise.
- Long text is spoken one sentence at a time, because SpeechT5 gets unstable on long inputs.
