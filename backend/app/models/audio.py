"""Reads speech audio and finds where someone speaks."""

import wave
from pathlib import Path

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

RATE = 16000
# Speech models work on at most about 30 seconds at a time.
LONGEST_PART_S = 28.0
# Speech with a shorter silence than this in between stays together.
JOIN_SILENCE_S = 1.5
# Short enough that most pieces are in one language only.
LONGEST_PIECE_S = 8.0

Span = tuple[float, float]


def read_wav(path: Path) -> np.ndarray:
    """Reads the 16 kHz mono file made by media.extract_audio()."""
    with wave.open(str(path)) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Speech audio must be 16 kHz, mono, 16 bit")
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / 32768


def _spoken(samples: np.ndarray, silence_ms: int, longest_s: float) -> list[Span]:
    """Where someone speaks, as (start, end) in seconds. Uses the small Silero model."""
    options = VadOptions(
        threshold=0.35,
        min_silence_duration_ms=silence_ms,
        speech_pad_ms=300,
        max_speech_duration_s=longest_s,
    )
    return [(p["start"] / RATE, p["end"] / RATE) for p in get_speech_timestamps(samples, options)]


def join_parts(parts: list[Span]) -> list[Span]:
    """Joins neighbouring parts, because models hear better with more context."""
    joined: list[Span] = []
    for start, end in parts:
        if (
            joined
            and start - joined[-1][1] < JOIN_SILENCE_S
            and end - joined[-1][0] <= LONGEST_PART_S
        ):
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


def speech_parts(samples: np.ndarray) -> list[Span]:
    """Stretches of speech that are as long as a speech model can take."""
    return join_parts(_spoken(samples, silence_ms=500, longest_s=LONGEST_PART_S))


def speech_pieces(part: np.ndarray) -> list[Span]:
    """Cuts one part at its short pauses, to look at the language of each piece."""
    return _spoken(part, silence_ms=300, longest_s=LONGEST_PIECE_S)
