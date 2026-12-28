"""Tells English from Hindi by listening, with a small Whisper model on this computer."""

from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim

from .onnx import CPU_THREADS, fetch

# Whisper normally works on 30 seconds. A window of 10 seconds, counted in steps of 10 ms, is
# 4 times faster and just as good for short pieces. The rest of a longer piece is ignored.
WINDOW = 1000


class WhisperLanguageDetector:
    def __init__(self, repo: str):
        files = [
            fetch(repo, f) for f in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
        ]
        self._model = WhisperModel(
            str(Path(files[0]).parent),
            device="cpu",
            compute_type="int8",
            cpu_threads=CPU_THREADS,
        )

    def english(self, pieces: list[np.ndarray]) -> list[float]:
        features = [
            pad_or_trim(self._model.feature_extractor(p)[:, :WINDOW], WINDOW) for p in pieces
        ]
        sound = self._model.encode(np.stack(features))
        # Gives a list like [("<|en|>", 0.93), ...] for every piece.
        return [_english(dict(found)) for found in self._model.model.detect_language(sound)]


def _english(chance: dict[str, float]) -> float:
    """Only English against Hindi counts. Hindi is often taken for Urdu or Punjabi, and with noise
    Whisper guesses any language."""
    hindi = chance["<|hi|>"] + chance["<|ur|>"] + chance["<|pa|>"]
    return chance["<|en|>"] / (chance["<|en|>"] + hindi)
