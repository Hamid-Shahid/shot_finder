import pytest

from app.roman import romanize, search_key


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("मुझे पैसे चाहिए।", "mujhe paise chaahie."),
        ("समझना", "samajhna"),
        ("मैं घर में नहीं हूँ", "main ghar mein nahin hoon"),
        ("Hello दोस्त", "Hello dost"),
        ("", ""),
    ],
)
def test_romanize(text, expected):
    assert romanize(text) == expected


def test_dot_letters_work_in_both_unicode_forms():
    assert romanize("\u095b") == romanize("\u091c\u093c") == "za"


def test_no_mix_of_hindi_letters_breaks_it():
    # The speech model sometimes writes odd mixes, such as a dot after a vowel.
    letters = [chr(c) for c in range(0x0900, 0x0980)]
    for a in letters:
        for b in letters:
            for word in (a + b, a + b + "\u093c", "क" + a + b):
                romanize(word)


def test_nothing_shown_to_the_user_is_in_hindi_or_urdu_script():
    for text in (
        "पुलिस ہنزہ police",
        "१२ बजे",
        "۳۴",
        "ॐ नमः",
        "दुःख, हँसी!",
        "ज्ञान क्षमा श्री",
        "کیا حال ہے؟",
    ):
        assert romanize(text).isascii(), romanize(text)


@pytest.mark.parametrize(
    ("a", "b"),
    [("Hunza", "हुंज़ा"), ("hunzaa", "Hunza"), ("paisa", "पैसा"), ("zindagi", "jindagi")],
)
def test_spellings_meet(a, b):
    assert search_key(a) == search_key(b)
