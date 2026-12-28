import math
import random
import wave
from itertools import pairwise

import numpy as np
import pytest

from app import speech
from app.models import registry
from app.models.audio import RATE, join_parts
from app.models.base import SpeechSegment
from app.models.nemo_speech import split_lines
from app.models.whisper_language import _english
from app.speech import Turn, listen, split_by_language

# `listen` is imported by name because conftest.py replaces speech.listen with a fake.


def lines(tokens, times, end=100.0):
    found = split_lines(tokens, times, [0.0] * len(tokens), end)
    return [(round(s.start, 1), round(s.end, 1), s.text) for s in found]


def test_a_pause_starts_a_new_line():
    tokens = [" kya", " hu", "a", " kuchh", " nahin"]
    assert lines(tokens, [0.0, 0.3, 0.4, 2.0, 2.3]) == [
        (0.0, 0.6, "kya hua"),
        (2.0, 2.5, "kuchh nahin"),
    ]


def test_long_speech_is_cut_between_words_only():
    # Every word is two tokens, half a second apart, for 20 seconds without a pause.
    tokens = [t for i in range(20) for t in (f" a{i}", "b")]
    result = lines(tokens, [i * 0.5 for i in range(40)])
    assert len(result) == 3
    assert all(end - start < 9 for start, end, _ in result)
    assert " ".join(text for *_, text in result) == " ".join(f"a{i}b" for i in range(20))


def test_silence_gives_no_lines():
    assert lines([], []) == []
    assert lines([" "], [1.0]) == []


def test_unknown_letters_become_a_star():
    assert lines([" f", "<unk>", "ing", " cold"], [0.0, 0.1, 0.2, 0.3]) == [
        (0.0, 0.5, "f*ing cold")
    ]


def test_a_line_knows_how_sure_the_model_was():
    found = list(split_lines([" a", " b", " c"], [0.0, 0.2, 3.0], [0.0, math.log(0.25), 0.0], 5.0))
    assert [round(s.sure, 2) for s in found] == [0.5, 1.0]


def test_speech_in_one_language_is_never_split():
    # The part is heard as a whole, so silence at the edges and between pieces stays in.
    pieces = [(0.2, 5), (5.5, 10), (10, 14.5)]
    for english in (True, False):
        known = dict.fromkeys(pieces, english)
        assert split_by_language(15, pieces, known, not english) == [Turn(0, 15, english)]


def test_a_part_is_split_where_the_language_changes():
    known = {(0, 5): False, (5, 10): True, (10, 15): False}
    assert split_by_language(15, list(known), known, False) == [
        Turn(0, 5, False),
        Turn(5, 10, True),
        Turn(10, 15, False),
    ]


def test_very_short_pieces_follow_the_nearest_one_and_hindi_when_in_between():
    known = {(0, 5): True, (8, 12): False}
    assert split_by_language(12, [(0, 5), (5.2, 5.8), (8, 12)], known, False) == [
        Turn(0, 5.8, True),
        Turn(8, 12, False),
    ]
    assert split_by_language(
        12, [(0, 5), (5, 5.5), (5.5, 12)], {(0, 5): True, (5.5, 12): False}, True
    ) == [
        Turn(0, 5, True),
        Turn(5, 12, False),
    ]


def test_only_very_short_pieces_follow_the_rest_of_the_video():
    for english in (True, False):
        assert split_by_language(1, [(0, 0.5)], {}, english) == [Turn(0, 1, english)]
        assert split_by_language(1, [], {}, english) == [Turn(0, 1, english)]


def test_turns_cover_all_speech_in_order():
    rng = random.Random(1)
    for _ in range(3000):
        pieces, at = [], 0.0
        for _ in range(rng.randint(1, 9)):
            start = at + rng.choice([0, 0, rng.random()])
            at = start + rng.uniform(0.3, 8)
            pieces.append((start, at))
        known = {p: rng.random() < 0.5 for p in pieces if rng.random() < 0.7}
        length = at + rng.random()
        found = split_by_language(length, pieces, known, rng.random() < 0.5)
        assert (found[0].start, found[-1].end) == (0, length)
        assert all(a.end <= b.start and a.english != b.english for a, b in pairwise(found))
        for start, end in pieces:
            turn = next(t for t in found if t.start <= start and end <= t.end)
            assert turn.english == known.get((start, end), turn.english)


class FakeDetector:
    def __init__(self, chance):
        self.chance = chance

    def english(self, pieces):
        return [self.chance] * len(pieces)


class FakeModel:
    """Writes the same text for any sound. Fails when it should not have been asked."""

    def __init__(self, text, sure=1.0):
        self.text, self.sure = text, sure

    def hear(self, part):
        assert self.text is not None, "this model should not listen here"
        yield SpeechSegment(0.0, 4.0, self.text, self.sure)


SOUND = np.zeros(5 * RATE, dtype=np.float32)
NOT_ASKED = (None,)


def use_fakes(monkeypatch, english, hindi, chance=None):
    monkeypatch.setattr(registry, "language_detector", lambda: FakeDetector(chance))
    monkeypatch.setattr(registry, "english_speech", lambda: FakeModel(*english))
    monkeypatch.setattr(registry, "hindi_speech", lambda: FakeModel(*hindi))
    monkeypatch.setattr(speech, "speech_pieces", lambda part: [(0.0, len(part) / RATE)])


@pytest.mark.parametrize(
    ("chance", "english", "hindi", "answer"),
    [
        (0.97, ("Your objection is overruled.", 0.99), ("यर ऑब्जेक्शन इज़ ओवर उल्ड", 0.7), True),
        # Real mistakes: the detector was sure, and the English model wrote fluent nonsense.
        (1.0, ("I'm not sure if I can do it.", 0.59), ("कभी कभी सोचती हूँ के", 0.79), False),
        (0.88, ("Lartara, Lartara, Rodu Bar Lartara.", 0.59), ("लड़ता रहा लड़ता रहा", 0.86), False),
        # As sure as the Hindi model is not enough.
        (0.98, ("Serf Amari family.", 0.88), ("सिर्फ़ हमारी फ़ैमिली है", 0.9), False),
        # Hindi with two English words in it.
        (0.6, ("November 18", 0.9), ("नवंबर एटीन को दफ़न किया गया था उसे", 0.75), False),
        (0.95, ("", 1.0), ("हाँ", 0.5), False),
        # The detector is unsure, so the English model must be much surer than the Hindi one.
        (0.3, ("Do you have curly hair? I'm scared.", 0.88), ("अ गू था लग बतो ल", 0.5), True),
        (0.3, ("Take a crime branch officer.", 0.89), ("एक क्राइम ब्रांच ऑफ़िसर", 0.78), False),
        (0.3, ("November 18", 0.9), ("नवंबर एटीन को दफ़न किया गया", 0.5), False),
        # The detector says Hindi, so the English model is not asked.
        (0.1, NOT_ASKED, ("नमस्ते", 0.9), False),
    ],
)
def test_english_must_be_clear(chance, english, hindi, answer, monkeypatch):
    use_fakes(monkeypatch, english, hindi, chance)
    assert speech._turns(SOUND, english_video=False) == [Turn(0, 5, answer)]


@pytest.mark.parametrize(
    ("chance", "english", "hindi", "answer"),
    [
        # Very sure, so the Hindi model is not asked.
        (0.6, ("Contradictions.", 0.95), NOT_ASKED, True),
        # Less sure than a mixed video asks for, but still surer than the Hindi model.
        (0.99, ("Behind the house.", 0.75), ("बिहाइंड द हाउस", 0.7), True),
        # Real Hindi that the detector took for English.
        (1.0, ("I'm not sure if I can do it.", 0.59), ("कभी कभी सोचती हूँ के", 0.79), False),
        (0.4, NOT_ASKED, NOT_ASKED, False),
    ],
)
def test_in_an_english_video_hindi_needs_the_surer_model(
    chance, english, hindi, answer, monkeypatch
):
    use_fakes(monkeypatch, english, hindi, chance)
    assert speech._turns(SOUND, english_video=True) == [Turn(0, 5, answer)]


def test_the_language_can_change_late_in_a_part_of_only_short_pieces(monkeypatch):
    # Fast talk for 18 seconds without one long piece.
    class ByLoudness(FakeDetector):
        def english(self, pieces):
            return [float(p.mean() > 0.3) for p in pieces]

    part = np.concatenate([np.full(12 * RATE, 0.5), np.full(6 * RATE, 0.1)]).astype(np.float32)
    use_fakes(monkeypatch, ("Hello there, how are you?", 0.95), ("हाँ", 0.5))
    monkeypatch.setattr(registry, "language_detector", lambda: ByLoudness(None))
    monkeypatch.setattr(speech, "speech_pieces", lambda _: [(s, s + 1.5) for s in range(0, 18, 2)])
    assert speech._turns(part, english_video=False) == [Turn(0, 11.5, True), Turn(12, 18, False)]


def test_parts_are_joined_only_over_short_silence_and_up_to_the_limit():
    assert join_parts([(0, 5), (6, 10), (20, 25)]) == [(0, 10), (20, 25)]
    assert join_parts([(0, 20), (20.5, 30)]) == [(0, 20), (20.5, 30)]


@pytest.mark.parametrize(
    ("english", "hindi", "winner"),
    [
        (("We should end the podcast.", 0.9), NOT_ASKED, "english"),
        (("Chinggo.", 0.5), ("चलो तुम लोग खाना लगाओ", 0.8), "hindi"),
        (("Yeah, okay.", 0.6), ("या ओके", 0.4), "english"),
        (("", 1.0), ("कभी कभी", 0.8), "hindi"),
    ],
)
def test_the_hindi_model_helps_when_the_english_one_has_doubts(english, hindi, winner, monkeypatch):
    use_fakes(monkeypatch, english, hindi)
    assert (
        speech._lines(SOUND, english=True)[0].text
        == {"english": english, "hindi": hindi}[winner][0]
    )


def test_each_turn_is_heard_by_the_model_for_its_language(tmp_path, monkeypatch):
    # The loudness of the fake audio tells the fake models which language it is.
    samples = np.concatenate([np.full(5 * RATE, 0.5), np.full(4 * RATE, 0.1)])
    audio = tmp_path / "audio.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes((samples * 32767).astype(np.int16).tobytes())

    class Detector:
        def english(self, pieces):
            return [float(p.mean() > 0.3) for p in pieces]

    class Model:
        def __init__(self, name, sure):
            self.name, self.sure = name, sure

        def hear(self, part):
            yield SpeechSegment(1.0, 2.0, f"{self.name} {len(part) / RATE:g}", self.sure)

    monkeypatch.setattr(speech, "speech_parts", lambda _: [(1.0, 9.0)])
    monkeypatch.setattr(speech, "speech_pieces", lambda _: [(0.0, 4.0), (4.0, 8.0)])
    monkeypatch.setattr(registry, "language_detector", lambda: Detector())
    monkeypatch.setattr(registry, "english_speech", lambda: Model("english", 0.95))
    monkeypatch.setattr(registry, "hindi_speech", lambda: Model("hindi", 0.6))
    assert list(listen(audio)) == [
        SpeechSegment(2.0, 3.0, "english 4", 0.95),
        SpeechSegment(6.0, 7.0, "hindi 4", 0.6),
    ]


@pytest.mark.parametrize(
    ("chances", "answer"),
    [
        ([0.9] * 60, True),
        ([0.9] * 57 + [0.1] * 3, True),
        ([0.9] * 45 + [0.1] * 15, False),
        # Too little speech to be sure about the whole video.
        ([0.9] * 4, False),
        ([], False),
    ],
)
def test_a_video_is_english_when_nearly_all_of_it_sounds_english(chances, answer, monkeypatch):
    samples = np.repeat(np.array(chances, dtype=np.float32), RATE)

    class Detector:
        def english(self, pieces):
            assert 0 < len(pieces) <= speech.SAMPLES
            return [float(p[0]) for p in pieces]

    monkeypatch.setattr(registry, "language_detector", lambda: Detector())
    parts = [(float(i), i + 1.0) for i in range(len(chances))]
    assert speech._english_video(samples, parts) is answer


def test_a_short_english_video_with_few_long_parts_counts_as_english(monkeypatch):
    monkeypatch.setattr(registry, "language_detector", lambda: FakeDetector(0.95))
    samples = np.zeros(60 * RATE, dtype=np.float32)
    assert speech._english_video(samples, [(0.0, 28.0), (28.5, 56.0)])
    assert not speech._english_video(samples, [(0.0, 28.0)])


def test_hindi_between_english_sentences_stays_in_an_english_video(tmp_path, monkeypatch):
    # The detector takes everything for English, as it did with this Hindi. The loudness of the
    # fake audio tells the fake models which language it really is.
    samples = np.full(100 * RATE, 0.5)
    samples[44 * RATE : 48 * RATE] = 0.1
    audio = tmp_path / "audio.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes((samples * 32767).astype(np.int16).tobytes())

    class Model:
        def __init__(self, name, loud, quiet):
            self.name, self.loud, self.quiet = name, loud, quiet

        def hear(self, part):
            sure = self.loud if part.mean() > 0.3 else self.quiet
            yield SpeechSegment(0.0, 1.0, self.name, sure)

    monkeypatch.setattr(
        speech, "speech_parts", lambda _: [(s, s + 20.0) for s in range(0, 100, 20)]
    )
    monkeypatch.setattr(
        speech, "speech_pieces", lambda _: [(float(s), s + 4.0) for s in range(0, 20, 4)]
    )
    monkeypatch.setattr(registry, "language_detector", lambda: FakeDetector(0.99))
    monkeypatch.setattr(registry, "english_speech", lambda: Model("english", 0.85, 0.59))
    monkeypatch.setattr(registry, "hindi_speech", lambda: Model("hindi", 0.6, 0.79))
    assert [(line.start, line.text) for line in listen(audio)] == [
        (0, "english"),
        (20, "english"),
        (40, "english"),
        (44, "hindi"),
        (48, "english"),
        (60, "english"),
        (80, "english"),
    ]


def test_urdu_and_punjabi_count_as_hindi_and_other_languages_do_not_count():
    chance = {"<|en|>": 0.2, "<|hi|>": 0.1, "<|ur|>": 0.05, "<|pa|>": 0.05, "<|ja|>": 0.6}
    assert _english(chance) == pytest.approx(0.5)


def test_audio_in_the_wrong_format_is_refused(tmp_path):
    audio = tmp_path / "audio.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((2, 2, 44100, 0, "NONE", ""))
        f.writeframes(b"\0" * 400)
    with pytest.raises(ValueError, match="16 kHz"):
        list(listen(audio))
