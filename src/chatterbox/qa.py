"""Quality-assurance helpers for generated audio.

Chatterbox generation can silently fail and produce long stretches of
silence (upstream issue #531, ~5% of generations hitting 1000/1000
tokens). These helpers detect such outputs and retry, and optionally
check the transcription against the requested text.

``faster-whisper`` is an optional dependency: :func:`transcribe` raises
``ImportError`` with install instructions when it is missing.
"""

from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

DEFAULT_SILENCE_THRESHOLD_DB = -40.0
DEFAULT_SILENCE_RATIO = 0.5
DEFAULT_MAX_ATTEMPTS = 3

_ASR_MODEL = None


def rms_db(wav: np.ndarray, eps: float = 1e-10) -> float:
    """RMS level of the whole signal in dB."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return float(20.0 * math.log10(math.sqrt(np.mean(np.square(wav))) + eps))


def silence_ratio(
    wav: np.ndarray,
    sr: int,
    threshold_db: float = DEFAULT_SILENCE_THRESHOLD_DB,
    frame_ms: int = 50,
) -> float:
    """Fraction of ``frame_ms``-long frames quieter than ``threshold_db``.

    Values above ~0.5 usually indicate a failed generation (#531).
    """
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    frame = max(1, int(sr * frame_ms / 1000))
    n = len(wav) // frame
    if n == 0:
        return 1.0 if rms_db(wav) < threshold_db else 0.0
    frames = wav[: n * frame].reshape(n, frame)
    rms = 20.0 * np.log10(np.sqrt(np.mean(np.square(frames), axis=1)) + 1e-10)
    return float(np.mean(rms < threshold_db))


def generate_with_retry(
    generate_fn,
    sr: int,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    silence_frac: float = DEFAULT_SILENCE_RATIO,
    threshold_db: float = DEFAULT_SILENCE_THRESHOLD_DB,
):
    """Call ``generate_fn() -> np.ndarray`` until output is not mostly silent.

    Returns ``(wav, attempts)``. Gives up after ``max_attempts`` and
    returns the last audio either way, so callers can inspect ``attempts``
    to decide what to do (raise, warn, discard).
    """
    wav = None
    attempts = 0
    for attempts in range(1, max_attempts + 1):
        wav = generate_fn()
        if silence_ratio(wav, sr, threshold_db=threshold_db) <= silence_frac:
            return wav, attempts
    return wav, attempts


def _normalize_words(text: str) -> list[str]:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return text.split()


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate (0.0 = perfect match) after light normalization."""
    ref = _normalize_words(reference)
    hyp = _normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    # Levenshtein distance over words.
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, start=1):
        curr = [i]
        for j, hw in enumerate(hyp, start=1):
            curr.append(min(
                curr[-1] + 1,        # insertion
                prev[j] + 1,         # deletion
                prev[j - 1] + (rw != hw),  # substitution
            ))
        prev = curr
    return prev[-1] / len(ref)


def get_asr():
    """Cached faster-whisper model. Raises ImportError if not installed."""
    global _ASR_MODEL
    if _ASR_MODEL is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise ImportError(
                "Audio transcription requires faster-whisper. "
                "Install it with: pip install faster-whisper"
            ) from e
        _ASR_MODEL = WhisperModel("small", device="auto", compute_type="int8")
    return _ASR_MODEL


def transcribe(wav: np.ndarray, sr: int) -> str:
    """Transcribe audio with faster-whisper (small)."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    segments, _info = get_asr().transcribe(wav, beam_size=1)
    return " ".join(seg.text.strip() for seg in segments)


def transcribe_check(reference_text: str, wav: np.ndarray, sr: int) -> tuple[float, str]:
    """Return ``(word_error_rate, transcription)`` for ``wav`` vs ``reference_text``."""
    hyp = transcribe(wav, sr)
    return wer(reference_text, hyp), hyp
