"""Fast tests for the parts that need no model downloads."""

import numpy as np
import pytest

from spoof_audio.audio import SAMPLE_RATE, add_gaussian_noise, load_audio, peak_normalize, preprocess_audio, save_audio
from spoof_audio.metrics import compare, cosine_similarity, spectral_centroid, zero_crossing_rate
from spoof_audio.sentences import DEFAULT_SENTENCES, load_sentences


def tone(freq, seconds=1.0, amp=0.5):
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_peak_normalize_sets_peak_to_one():
    assert np.max(np.abs(peak_normalize(tone(220, amp=0.1)))) == pytest.approx(1.0, abs=1e-6)


def test_noise_factor_zero_is_identity_and_noise_is_small():
    x = tone(220)
    assert np.array_equal(add_gaussian_noise(x, 0), x)
    assert np.std(add_gaussian_noise(x, 0.002) - x) == pytest.approx(0.002, rel=0.1)


def test_preprocess_trims_silence():
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    clip = np.concatenate([silence, tone(220), silence])
    out = preprocess_audio(clip, noise_factor=0, verbose=False)
    assert len(out) < 1.3 * SAMPLE_RATE
    assert np.max(np.abs(out)) == pytest.approx(1.0, abs=1e-6)


def test_save_and_load_roundtrip(tmp_path):
    path = save_audio(tmp_path / "a" / "tone.wav", tone(440))
    loaded = load_audio(path)
    assert len(loaded) == SAMPLE_RATE
    assert np.allclose(loaded, tone(440), atol=1e-3)


def test_load_resamples_to_16k(tmp_path):
    import soundfile as sf

    t = np.arange(44_100) / 44_100
    sf.write(tmp_path / "cd.wav", 0.5 * np.sin(2 * np.pi * 300 * t), 44_100)
    assert len(load_audio(tmp_path / "cd.wav")) == SAMPLE_RATE


def test_cosine_similarity_bounds():
    v = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(v, v) == pytest.approx(1.0)
    assert cosine_similarity(v, -v) == pytest.approx(-1.0)


def test_brighter_sound_has_higher_centroid_and_zcr():
    low, high = tone(200), tone(3000)
    assert spectral_centroid(high) > spectral_centroid(low)
    assert zero_crossing_rate(high) > zero_crossing_rate(low)


def test_compare_identical_clip():
    x = tone(300) + 0.01 * np.random.default_rng(0).normal(size=SAMPLE_RATE).astype(np.float32)
    m = compare(x, x)
    assert m["mfcc_similarity"] == pytest.approx(1.0)
    assert m["centroid_diff_hz"] == 0


def test_sentences(tmp_path):
    assert len(DEFAULT_SENTENCES) == 15
    f = tmp_path / "s.txt"
    f.write_text("Hello there.\n\nSecond line.\n")
    assert load_sentences(str(f)) == ["Hello there.", "Second line."]
