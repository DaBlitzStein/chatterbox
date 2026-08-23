"""Tests for the audio quality-assurance helpers."""

import numpy as np
import pytest

from chatterbox.qa import (
    generate_with_retry,
    rms_db,
    silence_ratio,
    wer,
)

SR = 24000


def tone(seconds: float = 2.0, freq: float = 440.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (np.sin(2 * np.pi * freq * t) * amp).astype(np.float32)


def silence(seconds: float = 2.0) -> np.ndarray:
    return np.zeros(int(SR * seconds), dtype=np.float32)


def test_rms_db_separates_silence_from_speech():
    assert rms_db(silence()) < -90
    assert rms_db(tone()) > -20


def test_silence_ratio_extremes():
    assert silence_ratio(silence(), SR) == 1.0
    assert silence_ratio(tone(), SR) == 0.0


def test_silence_ratio_half_silent():
    half = np.concatenate([tone(1.0), silence(1.0)])
    assert 0.45 <= silence_ratio(half, SR) <= 0.55


def test_silence_ratio_handles_stereo_and_short_input():
    stereo = np.stack([tone(1.0), tone(1.0)], axis=1)
    assert silence_ratio(stereo, SR) == 0.0
    # Shorter than one frame: falls back to whole-signal RMS.
    assert silence_ratio(np.zeros(10, dtype=np.float32), SR) == 1.0


@pytest.mark.parametrize(
    "ref,hyp,expected",
    [
        ("hola mundo", "hola mundo", 0.0),
        ("Hola, mundo!", "hola mundo", 0.0),  # punctuation and case normalized
        ("hola qué tal", "hola que tal", 0.0),  # accents stripped
        ("hola mundo", "adiós", 1.0),
        ("", "", 0.0),
        ("", "algo", 1.0),
    ],
)
def test_wer(ref, hyp, expected):
    assert wer(ref, hyp) == pytest.approx(expected)


def test_wer_counts_single_substitution():
    assert wer("uno dos tres cuatro", "uno dos tres cinco") == pytest.approx(0.25)


def test_generate_with_retry_stops_on_first_good_output():
    calls = []

    def gen():
        calls.append(1)
        return tone()

    wav, attempts = generate_with_retry(gen, SR, max_attempts=3)
    assert attempts == 1 and len(calls) == 1
    assert silence_ratio(wav, SR) == 0.0


def test_generate_with_retry_retries_silent_output():
    """Reproduces upstream #531: a silent generation is regenerated."""
    calls = []

    def gen():
        calls.append(1)
        return silence() if len(calls) < 3 else tone()

    wav, attempts = generate_with_retry(gen, SR, max_attempts=3)
    assert attempts == 3 and len(calls) == 3
    assert silence_ratio(wav, SR) == 0.0


def test_generate_with_retry_gives_up_and_returns_last():
    wav, attempts = generate_with_retry(silence, SR, max_attempts=2)
    assert attempts == 2
    assert silence_ratio(wav, SR) == 1.0  # caller inspects attempts to decide


def test_transcribe_requires_optional_dependency(monkeypatch):
    import builtins

    import chatterbox.qa as qa

    monkeypatch.setattr(qa, "_ASR_MODEL", None)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "faster_whisper":
            raise ImportError("no module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="faster-whisper"):
        qa.get_asr()
