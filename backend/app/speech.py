"""Speech to text for videos that mix Hindi and English.

Every stretch of speech is cut into short pieces and each piece gets a language. The stretch
then goes to the speech model for that language. It is split only where the language changes,
because models hear better with more context.

A piece counts as English only when that is clear. Everything else goes to the Hindi model,
also sentences that mix both: it writes their English words too, by sound. In a video that is
nearly all English it is the other way round: a piece counts as Hindi only when the Hindi model is
surer of its words.
"""

import math
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .models import registry
from .models.audio import RATE, Span, read_wav, speech_parts, speech_pieces
from .models.base import SpeechSegment, Transcriber
from .roman import romanize

# Raise this when a change in this file or in the cutting of the sound gives other text. Videos are
# then listened to again at the next "Check for new videos".
VERSION = 2

# Shorter pieces ("yeah") say too little to tell the language.
SHORTEST_PIECE_S = 0.8
# From here on the language detector calls a piece English.
ENGLISH_FROM = 0.5


class Clear(NamedTuple):
    """What it takes for a piece to be clearly English."""

    chance: float  # from the language detector
    sure: float  # how sure the English model is of its words
    surer: float  # how many times surer than the Hindi model
    letters: float  # how much it writes, compared to the Hindi model


# The detector is often wrong about Hindi, and the English model then writes fluent nonsense. But
# it is not sure of its words. So both models listen, and English must pass one of these. In a
# test film and a mixed podcast nearly everything that passed was really English.
CLEARLY_ENGLISH = (
    Clear(chance=ENGLISH_FROM, sure=0.86, surer=1.1, letters=0.8),
    Clear(chance=0.2, sure=0.82, surer=1.4, letters=1.0),
)
# When nearly all samples taken from a video sound English, the whole video counts as English. Two
# English videos had 100%, a mixed podcast 16%, a Hindi film 12%.
SAMPLES = 40
FEWEST_SAMPLES = 5
SAMPLE_S = 8.0
ENGLISH_VIDEO = 0.9
# There the English model only has to be surer than the Hindi one, and when it is this sure the
# Hindi model is not asked, which saves time.
VERY_SURE = 0.9
# If the English model is less sure than this of a whole stretch, the Hindi model listens too.
DOUBTFUL = 0.74


class Turn(NamedTuple):
    start: float
    end: float
    english: bool


def split_by_language(
    length: float, pieces: list[Span], languages: dict[Span, bool], otherwise: bool
) -> list[Turn]:
    """Splits one stretch of speech where its language changes.

    `languages` tells which pieces are English. Pieces that are not in it follow the nearest one
    that is. `otherwise` is the answer when there is none.
    """
    if not languages:
        return [Turn(0, length, otherwise)]
    turns: list[Turn] = []
    for start, end in pieces:
        distance = {known: max(known[0] - end, start - known[1], 0) for known in languages}
        nearest = min(distance.values())
        # Between Hindi and English it is Hindi.
        english = languages.get(
            (start, end), all(languages[k] for k, d in distance.items() if d == nearest)
        )
        if turns and turns[-1].english == english:
            turns[-1] = turns[-1]._replace(end=end)
        else:
            turns.append(Turn(start, end, english))
    # Nothing at the edges may get lost.
    turns[0] = turns[0]._replace(start=0)
    turns[-1] = turns[-1]._replace(end=length)
    return turns


class Heard(NamedTuple):
    lines: list[SpeechSegment]
    letters: int
    sure: float


def _hear(model: Transcriber, sound: np.ndarray) -> Heard:
    lines = list(model.hear(sound))
    sizes = [len(romanize(line.text).replace(" ", "")) for line in lines]
    letters = sum(sizes)
    sure = sum(n * line.sure for n, line in zip(sizes, lines)) / letters if letters else 0.0
    return Heard(lines, letters, sure)


def _clearly_english(sound: np.ndarray, chance: float) -> bool:
    if chance < min(rule.chance for rule in CLEARLY_ENGLISH):
        return False
    english = _hear(registry.english_speech(), sound)
    if english.sure < min(rule.sure for rule in CLEARLY_ENGLISH):
        return False
    hindi = _hear(registry.hindi_speech(), sound)
    return any(
        chance >= rule.chance
        and english.sure >= rule.sure
        and english.sure >= rule.surer * hindi.sure
        and english.letters >= rule.letters * hindi.letters
        for rule in CLEARLY_ENGLISH
    )


def _more_english_than_hindi(sound: np.ndarray, chance: float) -> bool:
    if chance < ENGLISH_FROM:
        return False
    english = _hear(registry.english_speech(), sound)
    return english.sure >= VERY_SURE or english.sure >= _hear(registry.hindi_speech(), sound).sure


def _cut(samples: np.ndarray, span: Span) -> np.ndarray:
    return samples[round(span[0] * RATE) : round(span[1] * RATE)]


def _turns(part: np.ndarray, english_video: bool) -> list[Turn]:
    pieces = speech_pieces(part)
    known = [p for p in pieces if p[1] - p[0] >= SHORTEST_PIECE_S]
    sounds = [_cut(part, p) for p in known]
    chances = registry.language_detector().english(sounds) if sounds else []
    is_english = _more_english_than_hindi if english_video else _clearly_english
    languages = {
        piece: is_english(sound, chance) for piece, sound, chance in zip(known, sounds, chances)
    }
    return split_by_language(len(part) / RATE, pieces, languages, english_video)


def _lines(sound: np.ndarray, english: bool) -> list[SpeechSegment]:
    if not english:
        return _hear(registry.hindi_speech(), sound).lines
    heard = _hear(registry.english_speech(), sound)
    if heard.sure < DOUBTFUL:
        hindi = _hear(registry.hindi_speech(), sound)
        if hindi.sure > heard.sure:
            return hindi.lines
    return heard.lines


def _english_video(samples: np.ndarray, parts: list[Span]) -> bool:
    spans = [
        (start, min(start + SAMPLE_S, part_end))
        for part_start, part_end in parts
        for start in np.arange(part_start, part_end, SAMPLE_S)
    ]
    spans = [span for span in spans if span[1] - span[0] >= SHORTEST_PIECE_S]
    if len(spans) < FEWEST_SAMPLES:
        return False
    some = spans[:: math.ceil(len(spans) / SAMPLES)]
    chances = registry.language_detector().english([_cut(samples, span) for span in some])
    return sum(chance >= ENGLISH_FROM for chance in chances) >= ENGLISH_VIDEO * len(some)


def listen(audio: Path) -> Iterator[SpeechSegment]:
    """All lines spoken in a 16 kHz mono wav file, in order."""
    samples = read_wav(audio)
    parts = speech_parts(samples)
    english_video = _english_video(samples, parts)
    for part_start, part_end in parts:
        part = _cut(samples, (part_start, part_end))
        for start, end, english in _turns(part, english_video):
            offset = part_start + start
            for line in _lines(_cut(part, (start, end)), english):
                yield SpeechSegment(offset + line.start, offset + line.end, line.text, line.sure)
