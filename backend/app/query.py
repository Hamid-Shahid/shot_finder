"""Understands a search such as "give me shots of Max Amini where he talks about hypnosis".

The topic ("hypnosis") is looked for in the speech or the pictures. The name ("Max Amini") says
which video is meant, because people rarely say their own name in the moment you want. A video
belongs to a name when the name is in its file name, or is said in it again and again.

A name only changes how well a shot matches. It never removes a video: names are often misheard,
and two people can share one.
"""

import re
from dataclasses import dataclass, field

from .roman import search_key

# A word heard this many times in a video is about that video, not a passing mention.
SAID_OFTEN = 3
# How alike a spoken word must be to count as the name. Names are often misspelled in speech.
# This lets "Amini" match "Aminis", but not the short "Khan" match "khana" (food).
SAME_NAME = 0.82
# For names from file names, which are surely names: "Max" is also heard as "Maximili".
SAME_KNOWN_NAME = 0.8
# A shot from a video that has nothing to do with the name keeps this much of its match.
UNRELATED = 0.5

# Words that say nothing about the topic, in English and Roman Hindi/Urdu.
FILLER = set(
    search_key("""
    a an the is are was were be been am i you he she it we they my your his her its our their
    of in on at to for from with about and or but not this that these those what where when who
    how why do does did has have had say says said talk talks talking speak speaking tell find show
    there someone somebody anyone people person him them me us
    hai hain ho hoon tha the thi ka ki ke ko se mein main par pe ne ye yeh vo woh aur ya bhi hi to
    saath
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

_MEDIA = r"(?:shots?|videos?|clips?|parts?|moments?|scenes?)"
_WHERE = r"(?:where|when|in which|jahan|jahaan|jab|jisme|jis mein|jismein)"
# "give me shots of ...", "find the part where ...", "clips jahan ...", "shots of ..."
_REQUEST = re.compile(
    rf"^\W*(?:(?:please|can you|mujhe|give|show|find|get|search|i want|me|us|for|all|some|any|the|a|"
    rf"those|best)\s+)+{_MEDIA}\b(?:\s+(?:of|from|with|{_WHERE}))*\s*"
    rf"|^\W*(?:the\s+)?{_MEDIA}\s+{_WHERE}\s+"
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
# "... ke baare mein baat kar raha hai"
_KE_BAARE_MEIN = re.compile(r"\s+ke\s+baa?re\s+(?:mein|main|me|mai)\b.*$", re.IGNORECASE)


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


def _key(word: str) -> str:
    """Also makes "Amini's" the same as "Amini"."""
    return search_key(re.sub(r"['’]s\W*$", "", word))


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
    return "", about if _has_topic(about) else text


def understand(conn, user_id: int, text: str, spoken: bool = True) -> Query:
    who_part, topic = split(text, spoken)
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
    who, unknown = {}, []
    for key, word in typed.items():
        small, big = _spelling(conn, user_id, key)
        if small and small >= big:
            continue  # An ordinary word, such as "police", or "stories" from "Best stories.mp4".
        in_both = any(key in in_name[v] for v in said[key])
        if who_part:
            if key in in_any_name or max(said[key].values(), default=0) >= SAID_OFTEN:
                who[key] = word
            else:
                unknown.append(word)
        elif key in in_any_name and (big or in_both):
            who[key] = word

    if who_part:
        if not typed:
            return Query(topic)  # Only "I", "he" or "a man".
        if not who:
            note = f"“{who_part}” fits no name in your videos, so this only looked for “{topic}”."
            return Query(topic, note=note)
    elif not who:
        return Query(topic)
    else:
        rest = [w for w in topic.split() if _key(w) not in who]
        while rest and _key(rest[0]) in FILLER:
            rest.pop(0)
        while rest and _key(rest[-1]) in FILLER:
            rest.pop()
        if all(re.fullmatch(_MEDIA, w, re.IGNORECASE) for w in rest):
            return Query(" ".join(who.values()))  # Nothing but a name, which is then the topic.
        topic = " ".join(rest)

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
