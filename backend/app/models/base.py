"""The interfaces every AI model must follow. The rest of the app only knows these."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image


@dataclass
class SpeechSegment:
    start: float
    end: float
    text: str
    sure: float
    """How sure the model is of these words, from 0 to 1."""


class Transcriber(Protocol):
    """Speech to text. Gets one stretch of speech at a time: 16 kHz, 30 seconds at most.
    Times count from the start of that stretch. `sure` must mean about the same in every speech
    model, because the Hindi and the English one are compared by it."""

    def hear(self, speech: np.ndarray) -> Iterable[SpeechSegment]: ...


class LanguageDetector(Protocol):
    """How likely it is that each short piece of speech is English, from 0 to 1."""

    def english(self, pieces: list[np.ndarray]) -> list[float]: ...


class TextEmbedder(Protocol):
    """Used for what is said."""

    name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class MatchChecker(Protocol):
    """Reads the search and the words of a shot together. Slower than comparing vectors, but much
    better at telling a real match from a lookalike, so it only gets the best shots."""

    def check(self, query: str, texts: list[str]) -> list[float]:
        """Higher is better. Any scale: `said_match` in config.yaml turns it into a percentage."""
        ...


class ImageEmbedder(Protocol):
    """Used for what is shown. Pictures and words land in the same number space."""

    name: str

    def embed_images(self, images: list[Image.Image]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...
