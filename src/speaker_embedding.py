"""
Speaker Embedding Extraction Module
Extracts speaker identity embeddings using SpeechBrain's pretrained x-vector model
(trained on VoxCeleb) and formats them for conditioning SpeechT5.
"""

import os
from typing import Optional
import torch
import torchaudio


def load_speaker_encoder(
    source: str = "speechbrain/spkrec-xvect-voxceleb",
    savedir: str = "models/spkrec-xvect",
    device: str = "cpu"
):
    """
    Loads the pretrained SpeechBrain x-vector speaker encoder.
    Handles compatibility across SpeechBrain versions (inference vs pretrained module).
    
    Args:
        source: Hugging Face repository ID for the speaker encoder.
        savedir: Local directory to cache the checkpoint files.
        device: Device to place the model on ("cpu" or "cuda").
        
    Returns:
        Loaded EncoderClassifier instance.
    """
    try:
        from speechbrain.inference.classifiers import EncoderClassifier
    except ImportError:
        # Backward compatibility for SpeechBrain < 1.0
        from speechbrain.pretrained import EncoderClassifier

    os.makedirs(savedir, exist_ok=True)
    encoder = EncoderClassifier.from_hparams(
        source=source,
        savedir=savedir,
        run_opts={"device": device}
    )
    return encoder


def extract_speaker_embedding(
    audio_path: str,
    encoder=None,
    device: str = "cpu",
    target_dim: int = 512
) -> torch.Tensor:
    """
    Extracts a speaker embedding from an audio file and slices it to match
    SpeechT5's expected input dimension (1, target_dim).
    
    Args:
        audio_path: Path to the preprocessed 16kHz mono WAV file.
        encoder: Preloaded EncoderClassifier (or None to load default).
        device: Device to run inference on ("cpu" or "cuda").
        target_dim: Expected embedding dimension for SpeechT5 (default: 512).
        
    Returns:
        torch.Tensor of shape (1, target_dim) containing the speaker embedding.
    """
    if encoder is None:
        encoder = load_speaker_encoder(device=device)

    # Load audio signal (ensures 16kHz)
    signal, fs = torchaudio.load(audio_path)
    
    # Resample if sample rate does not match 16kHz
    if fs != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
        signal = resampler(signal)
        fs = 16000

    # Ensure mono channel
    if signal.shape[0] > 1:
        signal = torch.mean(signal, dim=0, keepdim=True)

    with torch.no_grad():
        embedding = encoder.encode_batch(signal.to(device))
        embedding = embedding.squeeze()

    # Slice to 512 dimensions and add batch dimension (1, 512) for SpeechT5
    speaker_embedding = embedding[:target_dim].unsqueeze(0)
    return speaker_embedding
