"""
Speech Generation Module
Synthesizes speech from text conditioned on speaker embeddings using
Microsoft SpeechT5 and the HiFi-GAN neural vocoder.
"""

import os
from typing import List, Optional, Tuple
import numpy as np
import soundfile as sf
import torch
from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

# The 15 evaluation sentences defined in the original notebook
DEFAULT_SENTENCES: List[str] = [
    "Kindly download and execute the attached python file before coming to class tomorrow.",
    "I am not feeling well enough to attend today's lecture.",
    "Decision making in the field of public policy involves high stakes, in both money and lives.",
    "Variables in the real world are rarely all directly dependent on each other.",
    "I need to complete my coding assignment by April 12th.",
    "Generative adversarial networks consist of a generator and a discriminator.",
    "My name is Ananya Preyasi.",
    "Speech synthesis technology raises important ethical questions.",
    "An adversarial perturbation is a carefully crafted, imperceptible change to an input.",
    "The model has never heard me say this sentence before.",
    "Spoofed audio can be used maliciously to impersonate real people.",
    "Optimization is the act of obtaining the best result under any circumstances.",
    "Modern text to speech systems sound increasingly natural and human like.",
    "I recorded a short voice sample and the model cloned my voice from it.",
    "This is the final generated sample demonstrating voice cloning capabilities."
]


def load_tts_pipeline(
    tts_model_name: str = "microsoft/speecht5_tts",
    vocoder_model_name: str = "microsoft/speecht5_hifigan",
    device: str = "cpu"
) -> Tuple[SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan]:
    """
    Loads pretrained SpeechT5 processor, acoustic model, and HiFi-GAN vocoder.
    
    Args:
        tts_model_name: Hugging Face model identifier for SpeechT5.
        vocoder_model_name: Hugging Face model identifier for HiFi-GAN vocoder.
        device: Device to place models on ("cpu" or "cuda").
        
    Returns:
        Tuple of (processor, model, vocoder).
    """
    processor = SpeechT5Processor.from_pretrained(tts_model_name)
    model = SpeechT5ForTextToSpeech.from_pretrained(tts_model_name).to(device)
    vocoder = SpeechT5HifiGan.from_pretrained(vocoder_model_name).to(device)
    return processor, model, vocoder


def generate_speech(
    text: str,
    speaker_embedding: torch.Tensor,
    processor: SpeechT5Processor,
    model: SpeechT5ForTextToSpeech,
    vocoder: SpeechT5HifiGan,
    output_path: Optional[str] = None,
    device: str = "cpu",
    sample_rate: int = 16000
) -> np.ndarray:
    """
    Synthesizes speech waveform for a given text prompt and speaker embedding.
    
    Workflow:
    1. Text -> token IDs via SpeechT5Processor.
    2. Token IDs + Speaker Embedding -> Mel-spectrogram via SpeechT5 acoustic model.
    3. Mel-spectrogram -> Time-domain waveform via HiFi-GAN vocoder.
    
    Args:
        text: Input text prompt to synthesize.
        speaker_embedding: Tensor of shape (1, 512) conditioning speaker identity.
        processor: Pretrained SpeechT5Processor.
        model: Pretrained SpeechT5ForTextToSpeech model.
        vocoder: Pretrained SpeechT5HifiGan vocoder.
        output_path: Optional path to save synthesized audio as a WAV file.
        device: Computation device ("cpu" or "cuda").
        sample_rate: Audio sampling rate (default: 16000 Hz).
        
    Returns:
        Numpy array containing the 16kHz audio waveform.
    """
    inputs = processor(text=text, return_tensors="pt").to(device)
    emb = speaker_embedding.to(device)

    with torch.no_grad():
        speech = model.generate_speech(
            inputs["input_ids"],
            emb,
            vocoder=vocoder
        )

    audio_np = speech.cpu().numpy()

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sf.write(output_path, audio_np, samplerate=sample_rate)

    return audio_np


def generate_samples(
    speaker_embedding: torch.Tensor,
    output_dir: str,
    sentences: Optional[List[str]] = None,
    processor: Optional[SpeechT5Processor] = None,
    model: Optional[SpeechT5ForTextToSpeech] = None,
    vocoder: Optional[SpeechT5HifiGan] = None,
    device: str = "cpu"
) -> List[str]:
    """
    Generates synthetic speech for a list of sentences (defaults to the 15 project sentences).
    """
    if sentences is None:
        sentences = DEFAULT_SENTENCES

    if processor is None or model is None or vocoder is None:
        processor, model, vocoder = load_tts_pipeline(device=device)

    os.makedirs(output_dir, exist_ok=True)
    generated_paths = []

    for i, sentence in enumerate(sentences):
        out_path = os.path.join(output_dir, f"sample_{i+1:02d}.wav")
        generate_speech(
            text=sentence,
            speaker_embedding=speaker_embedding,
            processor=processor,
            model=model,
            vocoder=vocoder,
            output_path=out_path,
            device=device
        )
        generated_paths.append(out_path)

    return generated_paths
