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


@dataclass
class Reading:
    """What a search asks for, split into parts. A part that is not asked for is empty."""

    who: str
    """The people who talk or are seen, as typed: "max amini"."""
    said: list[str]
    """What they talk about: first in the words of the user, then in English and in Hindi."""
    shown: str
    """What can be seen, in English."""


class SearchReader(Protocol):
    """Understands whole sentences in any mix of English, Hindi and Urdu, with any spelling."""

    def read(self, said: str, shown: str) -> Reading | None:
        """Gets what was typed in the two boxes. None when it cannot tell right now: then the
        rules in query.py read the search."""
        ...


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


@dataclass
class Face:
    box: tuple[float, float, float, float]
    """Left, top, width and height in pixels."""
    points: np.ndarray
    """Where the eyes, the nose and the corners of the mouth are: 5 pairs of pixels."""
    sure: float


def overlap(a: tuple, b: tuple) -> float:
    """0 when two boxes do not touch, 1 when they are the same."""
    wide = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    high = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    shared = max(0.0, wide) * max(0.0, high)
    return shared / (a[2] * a[3] + b[2] * b[3] - shared)


class FaceFinder(Protocol):
    def find(self, image: Image.Image) -> list[Face]: ...


class FaceRecognizer(Protocol):
    """Pictures of the same person get similar vectors."""

    def embed_faces(self, faces: list[Image.Image]) -> np.ndarray:
        """Gets faces of 112 x 112 pixels, turned so that the eyes are always in the same place."""
        ...


class ImageEmbedder(Protocol):
    """Used for what is shown. Pictures and words land in the same number space."""

    name: str

    def embed_images(self, images: list[Image.Image]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...
