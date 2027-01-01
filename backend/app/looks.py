"""Words for what somebody looks like and does, in English and Roman Hindi/Urdu.

Clothes, glasses, hair and colours are looked for only on the person who is named in a search. The
picture model knows English best and Roman Hindi hardly at all, so common words are translated."""

import re


def _words(text: str) -> list[str]:
    return text.split()


_COLOURS = {
    **{c: c for c in _words("white black red blue green yellow pink orange purple brown grey")},
    **dict.fromkeys(_words("safed safaid sufaid sufed"), "white"),
    **dict.fromkeys(_words("kala kali kale kaala kaali kaale kalay kaalay"), "black"),
    **dict.fromkeys(_words("laal lal surkh"), "red"),
    **dict.fromkeys(_words("neela neeli neele neelay nila nili nile"), "blue"),
    **dict.fromkeys(_words("hara hari hare haray sabz"), "green"),
    **dict.fromkeys(_words("peela peeli peele peelay pila pili pile"), "yellow"),
    **dict.fromkeys(_words("bhura bhuri bhure bhuray"), "brown"),
    **dict.fromkeys(_words("gulabi ghulabi"), "pink"),
    "gray": "grey",
}
_WEARING = _words(
    "pehne pehna pehni pehen pehan pehn pehnay pahne pahna pahni pahan pahen pahn pehnke pehenke"
    " pehankar pehnkar"
)
_CLOTHES = _words("kapde kapda kapray kapra kapre kapron kapdon libas")
_GARMENTS = {
    **dict.fromkeys(_words("kurte kurta kurtay kurti"), "kurta"),
    **dict.fromkeys(_words("chashma chashme chashmay ainak aynak"), "glasses"),
    **dict.fromkeys(_words("topi topee"), "cap"),
    **dict.fromkeys(_words("joote jootay jute"), "shoes"),
    **dict.fromkeys(_words("wardi vardi"), "uniform"),
    "qameez": "kameez",
    "pagri": "turban",
    "dadhi": "beard",
    "darhi": "beard",
}
_THINGS = {
    **dict.fromkeys(_words("gaari gari gaadi gadi"), "car"),
    **dict.fromkeys(_words("kursi"), "chair"),
    **dict.fromkeys(_words("paani pani"), "water"),
    **dict.fromkeys(_words("kitaab kitab"), "book"),
    **dict.fromkeys(_words("baarish barish"), "rain"),
    **dict.fromkeys(_words("hawa"), "wind"),
}
_ENGLISH = {
    **_COLOURS,
    **_GARMENTS,
    **_THINGS,
    **dict.fromkeys(_WEARING, "wearing"),
    **dict.fromkeys(_CLOTHES, "clothes"),
}
_LOOKS = {
    *_WEARING,
    *_CLOTHES,
    *_GARMENTS,
    *_words("wear wears wearing wore worn dressed clothes shirt shirts tshirt tshirts tee jacket"),
    *_words("coat suit blazer hoodie sweater vest dress gown skirt saree sari shalwar salwar"),
    *_words("kameez sherwani dupatta hijab scarf uniform tie jeans pants trousers shorts shoes"),
    *_words("glasses sunglasses specs hat cap turban helmet"),
    *_words("beard moustache mustache hair bald"),
}
# These are also English words, so they are translated only in a Hindi sentence.
_ALSO_ENGLISH = {"kale", "hare", "pile", "nile", "pants", "jute", "pani", "gari", "gadi"}
# Only words that are not English too, such as "main", "par" and "jab".
_HINDI = re.compile(r"\b(?:mein|ke|ki|hai|hain|aur|rah[aei]|wal[aei]|jahan)\b", re.IGNORECASE)
# Words in names: "Lal Qila", "Kali puja", "Hawa Mahal", "Hari on a bike".
_ALSO_NAMES = {"lal", "laal", "kali", "kala", "hari", "nila", "neela", "neeli", "hawa"}
_AFTER_NAMES = set(_words("qila quila kila puja pooja mata krishna mahal academy"))
_WEAR = set(_words("wear wears wearing wore worn dressed")) | set(_WEARING)

# "kha raha hai", "kha rahi", "khate hue". The ending makes sure it is not an English word.
_ENDING = (
    r"(?:\s*(?:kar\s+)?\s(?:r[ae]?h(?:[aei]|ay|ey))(?:\s+(?:hai|hain|he|h|ho|tha|thi|the|thay))?"
    r"|\s*t[aeiy]+\s+hu[aeiwy]+)\b"
)
_DOING = [
    (re.compile(rf"\b(?:{hindi}){_ENDING}", re.IGNORECASE), english)
    for hindi, english in (
        (r"(?:kha+na\s+)?kha+", "eating"),
        (r"pa+ni\s+p(?:i+|ee)", "drinking water"),
        (r"cha+(?:i|y|ye|e)\s+p(?:i+|ee)", "drinking tea"),
        (r"(?:cigg?a?rett?e?s?|sigg?a?ret+e?)\s+p(?:i+|ee)", "smoking a cigarette"),
        (r"p(?:i+|ee)", "drinking"),
        (r"(?:ga+[rd]+[iy]+|car)\s+chala+", "driving a car"),
        (r"(?:bike|motorcycle)\s+chala+", "riding a motorcycle"),
        (r"ha+n?s", "laughing"),
        (r"mus[ck]u?ra+", "smiling"),
        (r"ro+", "crying"),
        (r"na+ch|dance", "dancing"),
        (r"(?:ga+na\s+)?ga+", "singing"),
        (r"bha+g|do+r|dau[rd]", "running"),
        # Only people walk.
        (
            r"(ga+[rd]+[iy]+|car|bus|train|bike|film|movie|video|ga+na|music|hawa|kaam)\s+chal",
            r"\1",
        ),
        (r"chal", "walking"),
        (r"so+", "sleeping"),
        (r"(?:kita+b\s+)?pa[rd]+h", "reading"),
        (r"likh", "writing"),
        (r"la[rd]+h?", "fighting"),
        (r"khel", "playing"),
        (r"na+ha+", "bathing"),
    )
] + [
    (
        re.compile(
            rf"\b(?:{hindi})\b(?:\s+hu[aeiy]+)?(?:\s+(?:hai|hain|he|tha|thi|the|thay)\b)?",
            re.IGNORECASE,
        ),
        english,
    )
    for hindi, english in (
        (r"b(?:ai|ei|ay|e)th(?:[aei]|ay)", "sitting"),
        (r"kha(?:r+(?:[aei]|ay)|d+(?:[ae]|ay))", "standing"),
        # "Khadi" alone is also a kind of cloth.
        (r"kha+d+i(?=\s+(?:hu|hai|hain|thi|ho|rah)|\s*$)", "standing"),
    )
]
_DOING.append(
    # "Chashma lagaye hue". The same word is used for many other things.
    (
        re.compile(
            r"\b(chash?m[ae]y?|ainak|aynak|glasses|sunglasses|topi|cap|helmet|mask)"
            r"\s+laga(?:y?[aei]|kar|\s+kar)?(?:\s+(?:hu[aeiwy]+|rakh[aei]))?\b",
            re.IGNORECASE,
        ),
        r"wearing \1",
    )
)
_DOING.append(
    (
        re.compile(
            rf"\b(?:{'|'.join(_WEARING)})(?:\s+(?:hu[aeiwy]+|kar|ke|kay))?\b", re.IGNORECASE
        ),
        "wearing",
    )
)
_ENGLISH_DOING = re.compile(r"\b(?!(?:dur|morn|even|wedd|build|someth|anyth|noth)ing\b)\w{3,}ing\b")


def about_looks(text: str) -> bool:
    return any(w in _LOOKS for w in re.findall(r"\w+", text.lower().replace("-", "")))


def about_doing(text: str) -> bool:
    """ "Drinking water", "khana kha raha hai"."""
    return _ENGLISH_DOING.search(in_english(text).lower()) is not None


def is_look(word: str) -> bool:
    return word in _LOOKS or word in _COLOURS


def only_colours(words: list[str]) -> bool:
    """For "Abdullah in white". With other words it can be anything: "in a white car"."""
    return any(w in _COLOURS for w in words) and all(
        w in _COLOURS or w in _CLOTHES or w in _WEARING or w == "wearing" for w in words
    )


def dressed_in(words: list[str]) -> str:
    """Only "wearing blue" would also find blue walls."""
    colours = dict.fromkeys(_COLOURS[w] for w in words if w in _COLOURS)
    colour = " and ".join(colours)
    # The model does not think of a saree as clothes. Measured on real shots.
    return f"a person wearing {colour} clothes, a {colour} saree"


def in_english(text: str) -> str:
    for pattern, english in _DOING:
        text = pattern.sub(english, text)
    typed = text.split()
    low = [w.lower() for w in typed]
    hindi = _HINDI.search(text) is not None or any(
        _ENGLISH.get(w, w) != w and w not in _ALSO_ENGLISH | _ALSO_NAMES for w in low
    )
    words = []
    for word, w, after in zip(typed, low, [*low[1:], ""]):
        a_name = w in _ALSO_NAMES and (
            after in _AFTER_NAMES
            or (word[0].isupper() and not hindi and (after in _WEAR or not is_look(after)))
        )
        same = a_name or (w in _ALSO_ENGLISH and not hindi)
        words.append(word if same else _ENGLISH.get(w, word))
    return " ".join(words)


def split_looks(text: str) -> tuple[str, str]:
    """("gulabi shirt pehne hue", "acting") for "gulabi shirt pehne hue acting". Both are empty when
    the clothes can be the topic itself, as in "shaadi ke kapde"."""
    words = "|".join(sorted(_LOOKS | _COLOURS.keys(), key=len, reverse=True))
    wearing = "|".join(_WEARING)
    found = re.match(
        rf"(.*\b(?:(?:{words})(?:\s+(?:mein|main|mai|me|hu[aeiwy]+|laga\w*|kar|rakh[aei]|hai|hain"
        rf"|th[aei]|thay))+"
        rf"|(?:{wearing})(?:\s+(?:ke|kay))?))(?:\s+(?:aur|or|and))?\s+(\S.*)",
        text,
        re.IGNORECASE,
    )
    return (found[1], found[2]) if found else ("", "")
