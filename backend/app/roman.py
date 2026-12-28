"""Writes Hindi and Urdu in Roman letters, the way people type them.

romanize()   -> what the user reads:   "मुझे पैसे चाहिए" -> "mujhe paise chahie"
search_key() -> what the search uses:  different spellings of a word become one,
                so "Hunza", "hunzaa" and "हुंज़ा" all match.
"""

import re
import unicodedata
from functools import lru_cache

import uroman

_CONSONANTS = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "n",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "n",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "ळ": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
}
_WITH_DOT = {
    "क": "q",
    "ख": "kh",
    "ग": "gh",
    "ज": "z",
    "झ": "zh",
    "ड": "r",
    "ढ": "rh",
    "फ": "f",
}
_VOWELS = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ee",
    "उ": "u",
    "ऊ": "oo",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
    "ऍ": "e",
    "ऎ": "e",
    "ऒ": "o",
}
_VOWEL_SIGNS = {
    "ा": "aa",
    "ि": "i",
    "ी": "ee",
    "ु": "u",
    "ू": "oo",
    "ृ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॉ": "o",
    "ॅ": "e",
    "ॆ": "e",
    "ॊ": "o",
}
# Very common words whose usual Roman spelling does not follow the letters.
_COMMON = {
    "में": "mein",
    "मैं": "main",
    "यह": "yeh",
    "वह": "woh",
    "वो": "woh",
    "नहीं": "nahin",
    "हूँ": "hoon",
    "हूं": "hoon",
    "पर": "par",
    "मगर": "magar",
    "और": "aur",
    "कि": "ke",
}
_DOT, _SILENT, _NASALS = "\u093c", "\u094d", "\u0901\u0902"
_DEVANAGARI_WORD = re.compile(r"[\u0900-\u0963\u0970-\u097f]+")
_ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
_PUNCTUATION = str.maketrans(
    {"।": ".", "॥": ".", "۔": ".", "؟": "?", "،": ","}
    | {chr(0x0966 + n): str(n) for n in range(10)}  # Hindi digits
    | {chr(0x06F0 + n): str(n) for n in range(10)}  # Urdu digits
)


def _hindi_word(match: re.Match) -> str:
    # Splits letters such as "ज़" into a base letter and a dot, so both forms are handled.
    word = unicodedata.normalize("NFD", match.group())
    if unicodedata.normalize("NFC", match.group()) in _COMMON:
        return _COMMON[unicodedata.normalize("NFC", match.group())]

    # Each part is [consonant, vowel, vowel_is_unwritten, nasal].
    parts: list[list] = []
    for ch in word:
        if ch in _CONSONANTS:
            parts.append([_CONSONANTS[ch], "a", True, ""])
            base = ch
        elif ch == _DOT and parts:
            parts[-1][0] = _WITH_DOT.get(base, parts[-1][0])
        elif ch == _SILENT and parts:
            parts[-1][1:3] = ["", False]
        elif ch in _VOWEL_SIGNS and parts:
            parts[-1][1:3] = [_VOWEL_SIGNS[ch], False]
        elif ch in _VOWELS:
            parts.append(["", _VOWELS[ch], False, ""])
            base = ch
        elif ch in _NASALS and parts:
            parts[-1][2:4] = [False, "n"]
        elif ch == "ः" and parts:
            parts[-1][3] = "h"

    # Hindi does not say every unwritten "a": it is dropped at the end of a word and
    # in the middle between two spoken syllables (समझना is "samajhna", not "samajhana").
    if len(parts) > 1 and parts[-1][2]:
        parts[-1][1] = ""
    for i in range(len(parts) - 2, 0, -1):
        if parts[i][2] and parts[i - 1][1] and parts[i + 1][1] and parts[i + 1][0]:
            parts[i][1] = ""

    if parts and parts[-1][1] in ("aa", "ee") and not parts[-1][3]:
        parts[-1][1] = parts[-1][1].replace("aa", "a").replace("ee", "i")
    out = ""
    for i, (consonant, vowel, _, nasal) in enumerate(parts):
        following = parts[i + 1][0][:1] if i + 1 < len(parts) else ""
        out += consonant + vowel + ("m" if nasal == "n" and following in ("p", "b") else nasal)
    return out


@lru_cache(maxsize=1)
def _other_scripts() -> uroman.Uroman:
    return uroman.Uroman()


def romanize(text: str) -> str:
    out = _DEVANAGARI_WORD.sub(_hindi_word, text.translate(_PUNCTUATION))
    if _ARABIC.search(out) or re.search(r"[\u0900-\u097f]", out):
        out = _other_scripts().romanize_string(out)
    return re.sub(r"\s+", " ", out).strip()


_SAME_SOUND = [
    (r"ph", "f"),
    (r"chh", "ch"),
    (r"c(?=[eiy])", "s"),
    (r"c(?!h)", "k"),
    (r"ck", "k"),
    (r"q", "k"),
    (r"w", "v"),
    (r"z", "j"),
    (r"x", "ks"),
    (r"ee|ie|ea", "i"),
    (r"oo|ou", "u"),
    (r"ai|ei|ay|ey", "e"),
    (r"au|ow", "o"),
    (r"(.)\1+", r"\1"),
]


def search_key(text: str) -> str:
    out = re.sub(r"[^a-z0-9\s]", "", romanize(text).lower())
    for pattern, replacement in _SAME_SOUND:
        out = re.sub(pattern, replacement, out)
    return re.sub(r"\s+", " ", out).strip()
