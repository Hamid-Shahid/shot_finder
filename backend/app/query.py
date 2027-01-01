"""Understands a search such as "give me shots of Max Amini where he talks about hypnosis".

The topic ("hypnosis") is looked for in the speech or the pictures. The name ("Max Amini") says
which video is meant, because people rarely say their own name in the moment you want. A video
belongs to a name when the name is in its file name, or is said in it again and again.

A name only changes how well a shot matches. It never removes a video: names are often misheard,
and two people can share one.

When the user has given a face that name, the app also knows in which shots that person is on
screen. "Abdullah wearing a white t-shirt and talking about cricket" then becomes two searches: his
shots with a white t-shirt, and speech about cricket at the same time.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache

from .looks import (
    about_doing,
    about_looks,
    dressed_in,
    in_english,
    is_look,
    only_colours,
    split_looks,
)
from .models import registry
from .models.base import Reading
from .roman import search_key

# A word heard this many times in a video is about that video, not a passing mention.
SAID_OFTEN = 3
# How alike a spoken word must be to count as the name. Names are often misspelled in speech.
# This lets "Amini" match "Aminis", but not the short "Khan" match "khana" (food).
SAME_NAME = 0.82
# For names from file names, which are surely names: "Max" is also heard as "Maximili".
SAME_KNOWN_NAME = 0.8
# The same for names the user typed for a face, compared letter by letter: "Abdulla", "Abdullah".
SAME_TYPED_NAME = 0.85
# Between two words or names.
_BETWEEN = re.compile(r"[\s,/+&\[\]]+")
_OF = {"of", "ka", "ke", "ki"}
_JOINING = _OF | {"a", "an", "and", "aur", "in", "the"}
SIMPLE_RULES = (
    "Gemini did not answer, so simple rules read this search. Trying again in a minute can give"
    " better results."
)
# A shot from a video that has nothing to do with the name keeps this much of its match.
UNRELATED = 0.5

# Words that say nothing about the topic, in English and Roman Hindi/Urdu.
FILLER = set(
    search_key("""
    a an the is are was were be been am i you he she it we they my your his her its our their
    of in on at to for from with about and or but not this that these those what where when who
    how why do does did has have had say says said talk talks talking speak speaking tell find show
    there someone somebody anyone people person him them me us something anything
    hai hain ho hoon tha the thi ka ki ke ko se mein main par pe ne ye yeh vo woh aur ya bhi hi to
    saath jahan jab
    kya kyun kaun kahan kab kaise jo so ek koi kuch nahi nahin na mat ji haan
    """).split()
)
# "A man talking about ..." does not say which man.
_ANYONE = set(
    search_key("""
    man men woman women boy boys girl girls guy guys lady kid kids child
    aadmi mard aurat larka larki ladka ladki bacha bachi banda bandi log
    """).split()
)
# Parts of file names that are never a name.
_NOT_NAMES = set(
    search_key(
        "vid img mov video videos clip clips shot shots part episode full final copy new"
        " hindi urdu english"
    ).split()
)

_ARTICLES = {"a", "an", "some", "ek", "koi"}
# "Mujhe Abdullah ke shots dikhao", "every shot of Abdullah"
_PLEASE = re.compile(
    r"\b(?:mujhe|cha+hi+ye?n?|dikha\w*|dedo|dena|wal[aei]|every|all|each|give|show|find|get|please|"
    r"sab|sa+re)\b",
    re.IGNORECASE,
)
# These sound like filler words of the other language: "hair" like "her".
_NO_FILLER = {"hair", "key", "keys", "men"}
# "Abdullah appears", "Abdullah on screen", "jahan Abdullah nazar aye"
_ON_SCREEN = re.compile(
    r"\b(?:appears?|appearing|appeared|visible|present|seen|on\s+(?:the\s+)?screen|"
    r"nazar\s+(?:aa?\s*)?\w+|dikh\w*(?:\s+(?:raha|rahi|rahe|de|deta|deti))*)\b",
    re.IGNORECASE,
)
_MEDIA = r"(?:shots?|videos?|clips?|parts?|moments?|scenes?)"
_WHERE = r"(?:where|when|in which|jahan|jahaan|jab|jisme|jis mein|jismein)"
# "give me shots of ...", "find the part where ...", "clips jahan ...", "shots of ..."
_REQUEST = re.compile(
    rf"^\W*(?:(?:please|can you|mujhe|give|show|find|get|search|i want|me|us|for|all|some|any|the|a|"
    rf"those|best)\s+)+{_MEDIA}\b(?:\s+(?:of|from|with|{_WHERE}))*\s*"
    # "wo part jahan ...", "woh clip dikhao jisme ..."
    rf"|^\W*(?:(?:the|wo|woh|vo|ye|yeh|mujhe|koi)\s+)*{_MEDIA}\s+(?:dikha\w*\s+|do\s+)*{_WHERE}\s+"
    r"|^\W*(?:shots?|videos?|clips?)\s+(?:of|from)\s+",
    re.IGNORECASE,
)
# "... is talking about ...", "... there is a talk about ...", "... mentions ..."
_TALKS_ABOUT = re.compile(
    r"\b(?:talk(?:s|ed|ing)?|speak(?:s|ing)?|spoke|chat(?:s|ted|ting)?|jok(?:es|ed|ing|e)|"
    r"tell(?:s|ing)?|told|sa(?:ys|ying|id|y)|discussion)\s+(?:\w+\s+)?(?:about|regarding)\b"
    r"|\b(?:discuss(?:es|ed|ing)?|mention(?:s|ed|ing)?)\b(?:\s+about\b)?",
    re.IGNORECASE,
)
# Where somebody talks, not what about: "stage par baat kar raha hai".
_PLACES = "".join(
    rf"(?<!\b{place})"
    for place in [
        "phone",
        "fone",
        "mobile",
        "call",
        "stage",
        "mic",
        "mike",
        "camera",
        "tv",
        "podcast",
        "radio",
        "kursi",
        "sofa",
    ]
)
# "... ke baare mein baat kar raha hai", "... ki baat kar raha hai", in all common spellings.
_KE_BAARE_MEIN = re.compile(
    r"\s+(?:ke|kay|kai|k)\s+ba+r(?:e|y|ay|ey|ai|i)\s+(?:mein|main|men|mei|mai|me|m)\b.*$"
    rf"|{_PLACES}\s+(?:ki|par|pe|per)\s+ba+t(?:ein|en|e|on|ain)?\s+k[ar]*r.*$"
    rf"|{_PLACES}\s+(?:par|pe|per)\s+(?:jokes?|maza+[qk])\s+(?:ma+r|k[ar]*r|suna|bana|[uo][rd]+a).*$",
    re.IGNORECASE,
)
_ABOUT = re.compile(rf"\b(?:about|regarding)\b|{_KE_BAARE_MEIN.pattern}", re.IGNORECASE)
_OR = {"or", "ya"}
# "Laal topi wala aadmi" is not about Sidhu Moose Wala.
_WALA = {search_key(w) for w in ("wala", "wali", "wale", "walay", "waly")}

# "... and is talking", "... talking about something". Not "talking on the phone", which can be seen.
_TALKING = re.compile(
    r"(?:\s+(?:and|while|is|are|was|he|she|they))*\s+(?:talk|speak|chat|discuss)\w*"
    r"(?:\s+(?:about|regarding)\b.*)?\W*$"
    r"|\s+(?:aur\s+)?ba+t(?:ein|en|e|ain)?\s+k[ar]*r\w*(?:\s+\w+){0,3}\W*$",
    re.IGNORECASE,
)


@dataclass
class Related:
    """How strongly one video belongs to the name in the search."""

    strength: float
    why: str

    @property
    def factor(self) -> float:
        return UNRELATED + (1 - UNRELATED) * self.strength


@dataclass
class Query:
    topic: str
    videos: dict[int, Related] = field(default_factory=dict)
    note: str | None = None
    people: list[set[int]] = field(default_factory=list)
    """Who must be on screen. Each set is one name: any person in it will do."""
    who: str = ""
    """Their names, as the user knows them."""
    also: list[str] = field(default_factory=list)
    """The topic in other words or in the other language: "marriage" for "shaadi"."""

    @property
    def about_looks(self) -> bool:
        return about_looks(self.topic)

    def factor(self, video_id: int) -> float:
        return self.videos[video_id].factor if video_id in self.videos else 1.0

    def why(self, video_id: int) -> str | None:
        return self.videos[video_id].why if video_id in self.videos else None


def topic_words(text: str) -> list[str]:
    """The words that matter, spelled the way the search compares them."""
    words = [w for w in search_key(text).split() if len(w) > 2]
    return [w for w in words if w not in FILLER] or words


def _has_topic(text: str) -> bool:
    return any(w not in FILLER for w in search_key(text).split())


def has_words(text: str) -> bool:
    """False for a search like "...?", which would match everything a little."""
    return re.search(r"[^\W_]", text) is not None


@lru_cache(maxsize=10_000)
def _key(word: str) -> str:
    """Also makes "Amini's" the same as "Amini"."""
    return search_key(re.sub(r"['’]s\W*$", "", word))


def _plain(word: str) -> str:
    """As typed, without "'s", commas and capitals."""
    return re.sub(r"['’]s\W*$", "", word).strip(".,;:!?\"'“”‘’()").casefold()


def _no_accents(word: str) -> str:
    """Makes "José" the same as "Jose"."""
    return re.sub("[\u0300-\u036f]", "", unicodedata.normalize("NFKD", word))


def _is_filler(word: str) -> bool:
    return _key(word) in FILLER and _plain(word) not in _NO_FILLER


def split(text: str, spoken: bool = True) -> tuple[str, str]:
    """("Max Amini", "hypnosis"). The first part is empty when the search does not say who.
    A search for a picture is not split: "two men discussing at a table" is all picture."""
    text = " ".join(text.split())
    asked = _REQUEST.sub("", text)
    text = asked if _has_topic(asked) else text
    talks = list(_TALKS_ABOUT.finditer(text)) if spoken else []
    if talks and _has_topic(text[talks[-1].end() :]):
        return text[: talks[0].start()].strip(), text[talks[-1].end() :].strip(" ?.!,")
    about = _KE_BAARE_MEIN.sub("", text)
    if spoken and about != text:
        # "Abdullah ne safed shirt pehni hai aur cricket ke baare mein baat kar raha hai"
        for looks, topic in (split_looks(about), _last_and(about)):
            if (about_looks(looks) or about_doing(looks)) and _has_topic(topic):
                return looks, topic
    return "", about if _has_topic(about) else text


def _last_and(text: str) -> tuple[str, str]:
    found = re.match(r"(.*)\s+(?:aur|and)\s+(.*)", text, re.IGNORECASE)
    return (found[1], found[2]) if found else ("", text)


def _trim(words: list[str]) -> str:
    """Without the "is" and "and" that are left over at both ends."""
    while words and _is_filler(words[0]):
        words = words[1:]
    while words and (_is_filler(words[-1]) or _plain(words[-1]) == "while"):
        words = words[:-1]
    only_media = all(re.fullmatch(_MEDIA, w, re.IGNORECASE) for w in words)
    return "" if only_media else " ".join(words)


@dataclass
class Cast:
    """The people with a known face that a search names."""

    people: list[set[int]] = field(default_factory=list)
    who: str = ""
    words: str = ""
    """The names as they were typed."""
    rest: str = ""
    """The search without the names."""


class Faces:
    """Everybody whose face the user has given a name."""

    def __init__(self, conn, user_id: int):
        self._conn, self._user_id = conn, user_id
        self._names: dict[int, str] = {
            p["id"]: p["name"]
            for p in conn.execute(
                "SELECT id, name FROM people WHERE user_id = %s AND name IS NOT NULL ORDER BY id",
                (user_id,),
            )
        }

    def named_in(self, text: str) -> Cast:
        typed = _BETWEEN.split(text.strip())
        cast = Cast(rest=text)
        if not self._names or not typed:
            return cast
        meant: dict[int, set[int]] = {}  # The people that each typed word stands for.
        # Whole names first, long ones before short ones: with "Imran Khan" typed, somebody called
        # only "Khan" is not meant.
        for length in range(max(len(n.split()) for n in self._names.values()), 0, -1):
            for start in range(len(typed) - length + 1):
                if start and _plain(typed[start - 1]) in _ARTICLES and typed[start].islower():
                    continue  # "a sunny beach" is not about somebody called Sunny.
                place = range(start, start + length)
                if meant.keys().isdisjoint(place) and (
                    same := self._called(typed[start : start + length], typed)
                ):
                    meant.update(dict.fromkeys(place, same))
        # Then parts of names: "Max" for Max Amini.
        for i, word in enumerate(typed):
            if i not in meant and (some := self._partly_called(word)):
                if before := meant.get(i - 1, set()) & some:
                    meant[i - 1].intersection_update(before)
                    some = meant[i - 1]
                meant[i] = some
        for i in sorted(meant):
            if meant[i] in cast.people:
                continue  # Another part of the name, or the same name again.
            if i - 2 in meant and _plain(typed[i - 1]) in _OR:
                either, other = cast.people[-1], meant[i]  # "Abdullah or Anna": one is enough.
                either |= other
                meant.update({j: either for j, same in meant.items() if same is other})
            else:
                cast.people.append(meant[i])
        if not meant:
            return cast
        cast.who = " and ".join(
            " or ".join(dict.fromkeys(self._names[p] for p in sorted(same))) for same in cast.people
        )
        cast.words = " ".join(w for i, w in enumerate(typed) if i in meant)
        cast.rest = " ".join(w for i, w in enumerate(typed) if i not in meant)
        return cast

    def _called(self, words: list[str], everything: list[str]) -> set[int]:
        """The people with exactly this name, or else with one that sounds or looks the same."""
        found: dict[int, set[int]] = {}
        for person, name in self._names.items():
            name = name.split()
            if len(name) != len(words):
                continue
            alike = min(_same_name(w, n) for w, n in zip(words, name))
            if alike and all(_is_filler(n) or is_look(_plain(n)) for n in name):
                # "May" and "White" are also ordinary words. With the same capitals it is the name.
                only_name = len(words) == len(everything)
                alike = 3 if words == name or (only_name and alike == 3) else 0
            found.setdefault(alike, set()).add(person)
        found.pop(0, None)
        return found[max(found)] if found else set()

    def _partly_called(self, word: str) -> set[int]:
        """The people with this word in their name. "White" does not mean Walter White."""
        key = _key(word)
        if len(key) < 3 or key in FILLER | _ANYONE | _WALA or is_look(_plain(word)):
            return set()
        found: dict[int, set[int]] = {}
        for person, name in self._names.items():
            if len(name.split()) > 1:
                alike = max(_same_name(word, n) for n in name.split())
                found.setdefault(alike, set()).add(person)
        found.pop(0, None)
        if not found:
            return set()
        small, big = _spelling(self._conn, self._user_id, key)
        return set() if small and small >= big else found[max(found)]


def _same_name(typed: str, name: str) -> int:
    """3 for the same letters, 2 for the same sound, 1 for nearly the same letters, 0 for others."""
    if _no_accents(_plain(typed)) == _no_accents(_plain(name)):
        return 3 if _plain(name) or typed == name else 0
    a, b = _key(typed), _key(name)
    if a and a == b:
        # Z and J sound the same to the search, but Zoe is not Joe.
        return 2 if len(a) > 4 or typed[0].casefold() == name[0].casefold() else 0
    if min(len(a), len(b)) < 6:  # "Water" is not Walter, and Salma is not Salman.
        return 0
    return int(SequenceMatcher(None, a, b).ratio() >= SAME_TYPED_NAME)


def ask_reader(said: str, shown: str) -> tuple[Reading | None, str | None]:
    """What an AI model makes of the search, and a note when it did not answer. This can take
    seconds, so ask before opening a database connection."""
    reader = registry.search_reader()
    if not reader or not has_words(f"{said} {shown}"):
        return None, None
    reading = reader.read(said.strip(), shown.strip())
    return reading, None if reading else SIMPLE_RULES


def read_search(
    conn, user_id: int, said: str, shown: str, reading: Reading | None = None
) -> tuple[Query | None, Query | None]:
    """What to look for in the speech, and what in the pictures.

    People type whole sentences in one box, so a part of it can belong to the other: the clothes
    in "a man in a white shirt talking about cricket" are looked for in the pictures."""
    faces = Faces(conn, user_id)
    by_ai = _from_reading(conn, user_id, said, shown, faces, reading) if reading else None
    return by_ai or _by_rules(conn, user_id, said, shown, faces)


def _by_rules(
    conn, user_id: int, said: str, shown: str, faces: Faces
) -> tuple[Query | None, Query | None]:
    if not has_words(shown):
        shown = ""
        who_part, _ = split(said)
        if who_part and _is_look(faces, who_part):
            shown = who_part
        elif not who_part and _asks_to_see(faces, said):
            said, shown = "", said
    elif not has_words(said):
        said = ""
        # Only with "about": "Abdullah discussing at a table" is all picture.
        if _ABOUT.search(shown):
            who_part, topic = split(shown)
            cast = faces.named_in(who_part or topic)
            # Without a topic it is only "talking about something".
            if cast.people and (who_part or topic != " ".join(shown.split())):
                said, shown = shown, who_part or cast.words

    said_query = understand(conn, user_id, said, faces=faces) if has_words(said) else None
    shown_query = understand(conn, user_id, shown, False, faces) if has_words(shown) else None
    if said_query and shown_query and not shown_query.people:
        somebody = any(_key(w) in _ANYONE for w in shown_query.topic.split())
        if about_looks(shown_query.topic) and not somebody:
            # The clothes of the person who is named in the other box.
            shown_query.people, shown_query.who = said_query.people, said_query.who
    return said_query, shown_query


def _from_reading(
    conn, user_id: int, said: str, shown: str, faces: Faces, reading: Reading
) -> tuple[Query | None, Query | None] | None:
    """Turns what an AI model made of the search into queries. None leaves it to the rules, for
    example when it left out what was typed in a box."""
    in_said, in_shown = has_words(said), has_words(shown)
    topics = [t for t in reading.said if has_words(t)]
    looks = reading.shown if has_words(reading.shown) else ""
    # A name belongs to its own box, but a search in one box can ask for both.
    said_who, said_cast, said_missed = _who(faces, reading, said if in_said else shown, True)
    shown_who, shown_cast, shown_missed = _who(
        faces, reading, shown if in_shown else said, not in_said or not in_shown
    )
    somebody = any(_key(w) in _ANYONE for w in looks.split())
    if in_shown and not shown_who and about_looks(looks) and not somebody:
        shown_cast = said_cast  # The clothes of the person who is named in the other box.

    left_out = ""
    if not in_shown and not shown_cast.people and not about_looks(looks):
        looks, left_out = "", looks
    if in_said and not topics and (in_shown or not (looks and shown_cast.people)):
        return None
    if in_shown and not looks and not shown_cast.people and (in_said or not topics):
        return None

    said_query = shown_query = None
    if topics:
        box = said if in_said else shown
        said_query = _about(conn, user_id, box, said_who, topics, said_cast)
        said_query.people, said_query.who = said_cast.people, said_cast.who
        if left_out:
            _add_note(said_query, f"“{left_out}” was left out. To see it, type it under Shown.")
        elif not in_said and not looks and not shown_cast.people:
            _add_note(said_query, f"This looks for where “{topics[0]}” is said.")
    if looks and not shown_cast.people:
        shown_query = _by_video(conn, user_id, shown_who or looks, shown_who, looks, shown_cast)
    elif looks:
        rest = " ".join(w for w in looks.split() if not _is_typed(w, shown_cast.words))
        shown_query = Query(rest or looks)
    elif in_shown and shown_cast.people:
        shown_query = Query("")  # Typed under Shown, so they must be on screen.
    if shown_query:
        shown_query.people, shown_query.who = shown_cast.people, shown_cast.who

    for query, who, cast, missed in (
        (said_query, said_who, said_cast, said_missed),
        (shown_query, shown_who, shown_cast, shown_missed),
    ):
        no_face = " ".join(
            w
            for w in who.split()
            if not _is_typed(w, cast.words) and _plain(w) not in _JOINING | _OR
        )
        if query and cast.people and no_face and not query.videos:
            _add_note(query, f"No face is named “{no_face}”, so this only looked for {cast.who}.")
        if query and missed:
            note = f"“{missed}” was read as an ordinary word. Write a name with a capital letter."
            _add_note(query, note)
    return said_query, shown_query


def _about(conn, user_id: int, box: str, who: str, topics: list[str], cast: Cast) -> Query:
    """The query for speech about the first topic. The others say the same in other words."""
    query = _by_video(conn, user_id, who or topics[0], who, topics[0], cast)
    query.also = [t for t in topics if t != query.topic]
    if not who or cast.people or any(v.strength > 0.95 for v in query.videos.values()):
        return query  # A face or a file has this name, so it is who talks.

    # Is it maybe not who talks, but who they talk about?
    about_them = [f"{who} {t}" for t in topics[:2]]
    words = [w for w in box.split() if has_words(w)]
    names = {_key(w) for w in who.split()}
    used = names | {_key(w) for w in topics[0].split()}
    if all(_key(w) in used or _plain(w) in _JOINING for w in words):
        # There is nothing like "talking about". In "Salman cricket" the name can still be who
        # talks, but not in "Jack Ruby shot Oswald", "ask ChatGPT" and "the skeleton of Sameer".
        is_name = [_key(w) in names for w in words if _plain(w) not in _JOINING]
        if is_name != sorted(is_name, reverse=True) or any(_plain(w) in _OF for w in words):
            return Query(" ".join(words), also=about_them[1:])
    if not query.videos:
        query.also += about_them
        query.note = f"“{who}” fits no name in your videos, so this looked in all of them."
    return query


def _who(faces: Faces, reading: Reading, box: str, has_topic: bool) -> tuple[str, Cast, str]:
    """Who is named in this box, with their faces, and words that could be a name but were not read
    as one. The model does not know whose faces are saved, so "Papa" with a capital letter and "papa
    talking about" count too. But "sunny beach" and "red rose" are not about Sunny and Rose."""
    talks, _ = split(box)
    subject = {_key(w) for t in reading.said[:1] for w in t.split()} if has_topic else set()
    typed = [w for w in _BETWEEN.split(box) if has_words(w)]
    # A model can make things up, but a name must really be in the search.
    who = " ".join(w for w in reading.who.split() if has_words(w) and _is_typed(w, box))

    def can_be_name(word: str) -> bool:
        named = _is_typed(word, who) or any(_is_typed(w, word) for w in who.split())
        looks_like_one = word[:1].isupper() or _is_typed(word, talks)
        return named or (looks_like_one and _key(word) not in subject)

    # The dots keep words apart that do not belong together.
    cast = faces.named_in(" ".join(w if can_be_name(w) or _plain(w) in _OR else "…" for w in typed))
    missed = ""
    if not who and not cast.people:
        missed = faces.named_in(" ".join(w for w in typed if _key(w) not in subject)).words
    return who or cast.words, cast, missed


def _is_typed(name: str, text: str) -> bool:
    """Also when the model spells it a little differently: "Rogan" for "Rogans"."""
    key = _key(name)
    return any(
        _same_name(word, name) or (len(key) > 3 and _key(word).startswith(key))
        for word in _BETWEEN.split(text)
        if has_words(word)
    )


def _add_note(query: Query, note: str) -> None:
    query.note = f"{query.note} {note}" if query.note else note


def _is_look(faces: Faces, text: str) -> bool:
    """Clothes, or next to a name also only a colour or an action: "Abdullah in white"."""
    if about_looks(text):
        return True
    cast = faces.named_in(text)
    return bool(cast.people) and (only_colours(_content(cast.rest)) or about_doing(cast.rest))


def _asks_to_see(faces: Faces, text: str) -> bool:
    """For "give me shots of Abdullah" and "Abdullah wearing a hat". Not for only "Abdullah" or
    "Abdullah cricket", which can be said."""
    text = " ".join(text.split())
    asked = _REQUEST.sub("", text)
    cast = faces.named_in(asked)
    if not cast.people or _KE_BAARE_MEIN.search(asked):
        return False
    seen = _what_is_seen(asked, faces)
    shots = asked != text or re.search(rf"\b{_MEDIA}\b", text, re.IGNORECASE)
    return about_looks(seen) or (not seen and bool(shots or _ON_SCREEN.search(asked)))


def _what_is_seen(asked: str, faces: Faces) -> str:
    """What is left for the picture without the names, "appears" and "is talking about"."""
    rest = faces.named_in(_ON_SCREEN.sub(" ", _TALKING.sub("", asked))).rest
    rest = _PLEASE.sub(" ", rest)
    words = [w for w in rest.split() if not re.fullmatch(_MEDIA, w, re.IGNORECASE)]
    if only_colours(_content(" ".join(words))):
        return dressed_in(_content(" ".join(words)))
    return _trim(in_english(" ".join(words) if about_looks(rest) else rest).split())


def _content(text: str) -> list[str]:
    return [_plain(w) for w in text.split() if not _is_filler(w)]


def understand(
    conn, user_id: int, text: str, spoken: bool = True, faces: Faces | None = None
) -> Query:
    faces = faces or Faces(conn, user_id)
    if not spoken:
        asked = _REQUEST.sub("", " ".join(text.split()))
        cast = faces.named_in(asked)
        if cast.people:
            return Query(_what_is_seen(asked, faces), people=cast.people, who=cast.who)
    who_part, topic = split(text, spoken)
    cast = faces.named_in(who_part or topic) if spoken else Cast()
    if cast.people and not who_part:
        topic = _trim(cast.rest.split())
        if not topic:
            note = f"This looks for where “{cast.who}” is said. To see them, type it under Shown."
            return Query(cast.words, note=note)
    query = _by_video(conn, user_id, text, who_part, topic, cast)
    if not spoken:
        query.topic = in_english(query.topic)
    query.people, query.who = cast.people, cast.who
    return query


def _by_video(conn, user_id: int, text: str, who_part: str, topic: str, cast: Cast) -> Query:
    """Which videos belong to a name, by their file names and by what is said in them."""
    videos = conn.execute(
        "SELECT id, filename, source_key, duration_s FROM videos WHERE user_id = %s", (user_id,)
    ).fetchall()
    in_name = {v["id"]: _name_words(f"{v['source_key']} {v['filename']}") for v in videos}
    in_any_name = set().union(*in_name.values())

    # Without "talks about" the name can be anywhere, so only names from file names are noticed.
    typed = {search_key(w): w for w in re.findall(r"\w+", who_part or text)}
    typed = {k: w for k, w in typed.items() if len(k) > 2 and k not in FILLER | _ANYONE}
    alike = {k: SAME_KNOWN_NAME if k in in_any_name else SAME_NAME for k in typed}
    said = _times_said(conn, user_id, alike)
    names = set(search_key(cast.words).split())  # They have a face, so they are not unknown.
    who, unknown = {}, []
    for key, word in typed.items():
        small, big = _spelling(conn, user_id, key)
        if small and small >= big:
            continue  # An ordinary word, such as "police", or "stories" from "Best stories.mp4".
        in_both = any(key in in_name[v] for v in said[key])
        if who_part:
            if key in in_any_name or max(said[key].values(), default=0) >= SAID_OFTEN:
                who[key] = word
            elif key not in names:
                unknown.append(word)
        elif key in in_any_name and (big or in_both):
            who[key] = word
    seen = about_looks(who_part) or about_doing(who_part)
    if seen:
        unknown = []  # "White shirt" is no name. It is looked for in the pictures.

    if who_part:
        if not typed or (not who and (cast.people or seen)):
            return Query(topic)  # Only "I", "he", "a man", or somebody known by their face.
        if not who:
            note = f"“{who_part}” fits no name in your videos, so this only looked for “{topic}”."
            return Query(topic, note=note)
    elif not who:
        return Query(topic)
    else:
        topic = _trim([w for w in topic.split() if _key(w) not in who])
        if not topic:  # Nothing but a name, which is then the topic.
            return Query(" ".join(who.values()))

    names = " ".join(who.values())
    note = None
    if unknown:
        note = f"“{' '.join(unknown)}” fits no name in your videos, only “{names}” does."
    minutes = {v["id"]: max(1.0, (v["duration_s"] or 0) / 60) for v in videos}
    related = {}
    for v, length in minutes.items():
        strength = 0.0
        for key in who:
            # Said a lot here, and not just as much in other videos.
            most = max((n / minutes[i] for i, n in said[key].items()), default=1)
            times = said[key].get(v, 0)
            heard = min(1.0, times / SAID_OFTEN) * times / length / most
            strength += (1.0 if key in in_name[v] else 0.9 * heard) / len(who)
        times = max(said[key].get(v, 0) for key in who)
        proof = ["in the file name"] if any(key in in_name[v] for key in who) else []
        proof += [f"said {times} time{'s' if times > 1 else ''}"] if times else []
        related[v] = Related(strength, f"{names}: {', '.join(proof) or 'not in this video'}")
    return Query(topic, related, note)


def _name_words(name: str) -> set[str]:
    """The words of a file name: "Max-Amini_720p.mp4" and "MaxAmini.mp4" both have "max"."""
    name = re.sub(r"\.\w{2,4}(?=\s|$)", " ", name)
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    words = {search_key(w) for w in re.split(r"[\W_]+", name) if not re.search(r"\d", w)}
    return {w for w in words if len(w) > 2} - FILLER - _NOT_NAMES


def _spelling(conn, user_id: int, key: str) -> tuple[int, int]:
    """How often English speech has this word with a small and with a big first letter.
    Names are written big, ordinary words small. Hindi has no such letters: (0, 0)."""
    rows = conn.execute(
        "SELECT s.text FROM speech_segments s JOIN videos v ON v.id = s.video_id"
        " WHERE v.user_id = %s AND s.text ~ '[A-Za-z]' AND word_similarity(%s, s.search_key) >= %s"
        " LIMIT 50",
        (user_id, key, SAME_NAME),
    ).fetchall()
    small = big = 0
    for row in rows:
        # The first word of a sentence is always written big, so it proves nothing.
        for word in re.findall(r"(?<=[^.?!\s]\s)[A-Za-z]+", row["text"]):
            other = search_key(word)
            if other == key or (len(key) > 4 and other.startswith(key)):  # Also "doctors".
                small += word[0].islower()
                big += word[0].isupper()
    return small, big


def _times_said(conn, user_id: int, alike: dict[str, float]) -> dict[str, dict[int, int]]:
    """In how many lines of each video each word is said, and how alike it must be to count."""
    said: dict[str, dict[int, int]] = {k: {} for k in alike}
    for row in conn.execute(
        "SELECT w AS word, s.video_id, count(*) AS times"
        "  FROM unnest(%s::text[], %s::float8[]) AS t (w, alike),"
        "       speech_segments s JOIN videos v ON v.id = s.video_id"
        " WHERE v.user_id = %s AND word_similarity(w, s.search_key) >= alike GROUP BY 1, 2",
        (list(alike), list(alike.values()), user_id),
    ):
        said[row["word"]][row["video_id"]] = row["times"]
    return said
