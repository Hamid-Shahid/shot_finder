"""Finds moments by what is said, what is shown, or both, and rates how well each one matches."""

import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass

from . import media
from .config import get_config
from .db import connect
from .models import registry
from .query import UNRELATED, Query, ask_reader, read_search, topic_words

CANDIDATES = 500
# More, because every short shot has a picture of its own.
PICTURE_CANDIDATES = 1000
# Rating a shot takes time, so only this many of the best ones are rated.
RATED = 30
# Hits in the same video closer than this are shown as one moment.
JOIN_GAP_S = 8.0
# For "both": the picture may be this far from the words.
BOTH_GAP_S = 10.0
# How far around a spoken hit to read for its rating and for the text shown with it.
NEARBY_WORDS_S = 2.0
# Fewer words than this say too little: "Yeah." seems to fit almost any search.
ENOUGH_WORDS = 6
# Roman text scores slightly high against everything, so it is lowered to compare fairly.
ROMAN_PENALTY = 0.03
# Faces are looked for every few seconds, so somebody seen this close in time is still there.
SEEN_NEARBY_S = 6.0
# What a spoken match keeps when the person is in the video, but not on screen at that moment.
OFF_SCREEN = 0.8
# What a picture keeps when clothes are looked for on somebody who is not recognised in it. Those are
# mostly the clothes of others.
NOT_ON_THEM = 0.35
# When somebody is out of sight for longer than this, a new shot starts.
OUT_OF_SIGHT_S = 12.0
LONGEST_SHOT_S = 60.0
# A word match this good counts as the same word spelled differently.
WORD_MATCH = 0.55


@dataclass
class Hit:
    video_id: int
    start: float
    end: float
    score: float
    """Only for putting hits in order before they are rated."""
    meaning: float = 0
    words: float = 0
    picture: float = 0
    on_screen: bool = False
    seen_at: float | None = None
    """When the person in the search is seen, to show a picture with them."""
    wording: str = ""
    """Which wording of the topic fits best: the English or the Hindi one."""
    frame_id: int | None = None
    said_match: float | None = None
    shown_match: float | None = None

    @property
    def match(self) -> float:
        """Both must be right, so a shot is as good as the weaker of the two."""
        return min(m for m in (self.said_match, self.shown_match) if m is not None)


class OnScreen:
    """When the people named in a search are on screen, from their faces."""

    def __init__(self, conn, query: Query):
        self.people = query.people
        self._seen: list[dict[int, tuple[list[float], list[float]]]] = []
        weights = get_config().search.person_match
        for same_name in self.people:
            videos: dict[int, tuple[list[float], list[float]]] = {}
            for row in conn.execute(
                "SELECT f.video_id, f.time_s, max(f.alike) AS alike FROM faces f"
                " WHERE f.person_id = ANY(%s) AND NOT EXISTS"  # Not the old version of a file.
                " (SELECT 1 FROM videos new WHERE new.replaces = f.video_id)"
                " GROUP BY 1, 2 ORDER BY 1, 2",
                (list(same_name),),
            ):
                times, sure = videos.setdefault(row["video_id"], ([], []))
                times.append(row["time_s"])
                sure.append(_percent(weights.start + weights.alike * row["alike"]))
            self._seen.append(videos)

    def sure(self, video_id: int, start: float, end: float) -> float:
        """How sure it is that all of them are seen in this time, from 0 to 1. 0 is not seen."""
        return min((_most(seen.get(video_id), start, end) for seen in self._seen), default=0.0)

    def closest(self, video_id: int, start: float, end: float) -> float | None:
        """When they are seen, closest to this time. When not all are seen at once, any of them."""
        times = {
            time
            for seen in self._seen
            for time in seen.get(video_id, ([], []))[0]
            if start - SEEN_NEARBY_S <= time <= end + SEEN_NEARBY_S
        }
        together = {t for t in times if self.sure(video_id, t, t)}
        return min(together or times, key=lambda t: abs(t - (start + end) / 2), default=None)

    def in_video(self, video_id: int) -> bool:
        return all(video_id in seen for seen in self._seen)

    def shots(self) -> list[Hit]:
        """Every time they come on screen. A long one is cut, so there is something to choose."""
        hits = []
        for video_id, (times, sure) in (self._seen[0] if self._seen else {}).items():
            shot: Hit | None = None
            for time, first in zip(times, sure):
                rating = min(first, self.sure(video_id, time, time))
                if not rating:
                    continue
                if (
                    shot is None
                    or time - shot.end > OUT_OF_SIGHT_S
                    or time - shot.start > LONGEST_SHOT_S
                ):
                    shot = Hit(video_id, time, time, 0, on_screen=True)
                    hits.append(shot)
                shot.end = time
                shot.score = shot.shown_match = max(shot.score, rating)
        return hits


def _most(seen: tuple[list[float], list[float]] | None, start: float, end: float) -> float:
    if seen is None:
        return 0.0
    times, sure = seen
    # Times are saved exactly, but a little room keeps rounding out of it.
    return max(sure[bisect_left(times, start - 0.01) : bisect_left(times, end + 0.01)], default=0.0)


def best(hits: list[Hit], factor: Callable[[Hit], float], count: int) -> list[Hit]:
    """The hits worth a closer look. Half are the best in any video, so that a name in the search
    never hides a perfect shot elsewhere. The rest prefer the videos that belong to the name."""
    picked = sorted(hits, key=lambda h: -h.score)[: count // 2]
    seen = {id(h) for h in picked}
    others = [h for h in hits if id(h) not in seen]
    others.sort(key=lambda h: -h.score * factor(h))
    return picked + others[: count - len(picked)]


def said_factor(query: Query, on_screen: OnScreen) -> Callable[[Hit], float]:
    """How much a spoken match keeps, given who the search is about."""

    def factor(hit: Hit) -> float:
        by_video = query.factor(hit.video_id) if query.videos or not query.people else UNRELATED
        if not query.people or hit.on_screen:
            return max(by_video, float(hit.on_screen))
        return min(OFF_SCREEN, max(by_video, OFF_SCREEN * on_screen.in_video(hit.video_id)))

    return factor


def find_said(conn, user_id: int, query: Query, on_screen: OnScreen) -> list[Hit]:
    """Looks for every wording of the topic, because the videos can be in another language than
    the search. Each line of speech keeps the wording that fits it best."""
    found: dict[tuple[int, float], Hit] = {}
    for wording in [query.topic, *query.also]:
        for hit in _find_wording(conn, user_id, wording):
            line = (hit.video_id, hit.start)
            if line not in found or hit.score > found[line].score:
                found[line] = hit
    hits = list(found.values())
    for h in hits:
        h.on_screen = bool(
            on_screen.sure(h.video_id, h.start - SEEN_NEARBY_S, h.end + SEEN_NEARBY_S)
        )
    return best(hits, said_factor(query, on_screen), CANDIDATES)


def _find_wording(conn, user_id: int, wording: str) -> list[Hit]:
    """By meaning, plus a word match that catches names and Roman spellings."""
    embedder = registry.text_embedder()
    rows = conn.execute(
        """
        WITH nearest AS (
            SELECT v.segment_id,
                   max(1 - (v.embedding <=> %(vector)s)
                       - CASE WHEN v.roman THEN %(roman_penalty)s ELSE 0 END) AS meaning
              FROM speech_vectors v
             WHERE v.model = %(model)s
             GROUP BY v.segment_id
        )
        SELECT s.video_id, s.start_s, s.end_s, n.meaning,
               (SELECT coalesce(avg(CASE WHEN m >= %(word_match)s THEN m ELSE 0 END), 0)
                  FROM unnest(%(words)s::text[]) w,
                       LATERAL (SELECT word_similarity(w, s.search_key) AS m) x) AS words
          FROM nearest n
          JOIN speech_segments s ON s.id = n.segment_id
          JOIN videos d ON d.id = s.video_id
         WHERE d.user_id = %(user)s
        """,
        {
            "vector": embedder.embed_query(wording),
            "words": topic_words(wording),
            "word_match": WORD_MATCH,
            "roman_penalty": ROMAN_PENALTY,
            "model": embedder.name,
            "user": user_id,
        },
    ).fetchall()
    return [
        Hit(
            r["video_id"],
            r["start_s"],
            r["end_s"],
            r["meaning"] + 0.3 * r["words"],
            meaning=r["meaning"],
            words=r["words"],
            wording=wording,
        )
        for r in rows
    ]


def find_shown(conn, user_id: int, query: Query) -> list[Hit]:
    """Pictures that fit, already rated. This is quick, so all of them get a rating."""
    if query.people:
        return _find_people(conn, user_id, query)
    hits = _find_pictures(conn, user_id, query)
    for hit in hits:
        hit.shown_match = _rate_picture(hit.picture) * query.factor(hit.video_id)
    return best(hits, lambda h: query.factor(h.video_id), PICTURE_CANDIDATES)


def _rate_picture(picture: float) -> float:
    weights = get_config().search.shown_match
    return _percent(weights.start + weights.picture * picture)


def _find_pictures(conn, user_id: int, query: Query) -> list[Hit]:
    embedder = registry.image_embedder()
    rows = conn.execute(
        """
        SELECT f.id, f.video_id, f.start_s, f.end_s, 1 - (v.embedding <=> %(vector)s) AS picture
          FROM frame_vectors v
          JOIN frames f ON f.id = v.frame_id
          JOIN videos d ON d.id = f.video_id
         WHERE v.model = %(model)s AND d.user_id = %(user)s
         ORDER BY f.video_id, f.start_s
        """,
        {
            "vector": embedder.embed_query(query.topic),
            "model": embedder.name,
            "user": user_id,
        },
    ).fetchall()
    return [
        Hit(
            r["video_id"],
            r["start_s"],
            r["end_s"],
            r["picture"],
            picture=r["picture"],
            frame_id=r["id"],
        )
        for r in rows
    ]


def _find_people(conn, user_id: int, query: Query) -> list[Hit]:
    """Shots of the people named in the search. What they wear is looked for only on them, so that
    somebody else's white shirt does not count."""
    on_screen = OnScreen(conn, query)
    if not query.topic:
        return _from_the_cut(conn, on_screen.shots())
    looks = _looks(conn, query)
    pictures = _find_pictures(conn, user_id, query)
    for i, hit in enumerate(pictures):
        after = pictures[i + 1] if i + 1 < len(pictures) else None
        # A picture lasts until the next one, also when the ones between looked the same.
        end = after.start - 0.02 if after and after.video_id == hit.video_id else math.inf
        sure = on_screen.sure(hit.video_id, hit.start, end)
        look = _most(looks.get(hit.video_id), hit.start, end)
        rating = _rate_picture(hit.picture)
        if sure and look:
            rating = look if query.about_looks else max(look, rating)
        hit.on_screen = bool(sure)
        unseen = NOT_ON_THEM if query.about_looks else UNRELATED
        hit.score = hit.shown_match = rating * (sure or unseen)
    return sorted(pictures, key=lambda h: -h.score)[:PICTURE_CANDIDATES]


def _from_the_cut(conn, hits: list[Hit]) -> list[Hit]:
    """The first picture of a shot is taken a moment after it starts, but it should play from the
    start."""
    cuts: dict[int, list[float]] = {}
    for row in conn.execute(
        "SELECT video_id, start_s FROM frames WHERE video_id = ANY(%s) ORDER BY 1, 2",
        (list({h.video_id for h in hits}),),
    ):
        cuts.setdefault(row["video_id"], []).append(row["start_s"])
    for hit in hits:
        starts = cuts.get(hit.video_id, [])
        before = bisect_right(starts, hit.start) - 1
        # Longer ago, it is a shot that looks the same and was not saved again.
        if before >= 0 and hit.start - starts[before] <= media.FIRST_PICTURE_S:
            hit.start = starts[before]
    return hits


def _looks(conn, query: Query) -> dict[int, tuple[list[float], list[float]]]:
    """For each video: when the people were seen, and how well they fit the search then."""
    embedder = registry.image_embedder()
    weights = get_config().search.look_match
    looks: dict[int, tuple[list[float], list[float]]] = {}
    for row in conn.execute(
        "SELECT f.video_id, f.time_s, max(1 - (l.embedding <=> %s)) AS look"
        "  FROM faces f JOIN face_looks l ON l.face_id = f.id"
        " WHERE f.person_id = ANY(%s) AND l.model = %s GROUP BY 1, 2 ORDER BY 1, 2",
        (
            embedder.embed_query(query.topic),
            [p for same_name in query.people for p in same_name],
            embedder.name,
        ),
    ):
        times, ratings = looks.setdefault(row["video_id"], ([], []))
        times.append(row["time_s"])
        ratings.append(_percent(weights.start + weights.picture * row["look"]))
    return looks


def _scaled(hits: list[Hit]) -> list[float]:
    """Scores from 0 to 1. The two models use different scales and must not be added raw."""
    if not hits:
        return []
    low, high = min(h.score for h in hits), max(h.score for h in hits)
    return [(h.score - low) / (high - low) if high > low else 1.0 for h in hits]


def join_both(said: list[Hit], shown: list[Hit]) -> list[Hit]:
    """Keeps moments where the words and the picture happen at about the same time."""
    shown_by_video: dict[int, list[tuple[Hit, float]]] = {}
    for hit, score in zip(shown, _scaled(shown)):
        shown_by_video.setdefault(hit.video_id, []).append((hit, score))
    both = []
    for hit, score in zip(said, _scaled(said)):
        near = [
            (picture, picture_score)
            for picture, picture_score in shown_by_video.get(hit.video_id, [])
            if picture.start <= hit.end + BOTH_GAP_S and picture.end >= hit.start - BOTH_GAP_S
        ]
        if near:
            picture, picture_score = max(near, key=lambda n: n[1])
            both.append(
                Hit(
                    hit.video_id,
                    hit.start,
                    hit.end,
                    score + picture_score,
                    meaning=hit.meaning,
                    words=hit.words,
                    wording=hit.wording,
                    picture=picture.picture,
                    on_screen=hit.on_screen or picture.on_screen,
                    frame_id=picture.frame_id,
                    shown_match=picture.shown_match,
                )
            )
    return sorted(both, key=lambda h: -h.score)


def group_moments(hits: list[Hit]) -> list[Hit]:
    """Joins neighbouring hits. The best hit gives the moment its time, text and picture."""
    moments: list[Hit] = []
    for hit in sorted(hits, key=lambda h: -h.score):
        near = any(
            m.video_id == hit.video_id
            and hit.start <= m.end + JOIN_GAP_S
            and hit.end >= m.start - JOIN_GAP_S
            for m in moments
        )
        if not near:
            moments.append(hit)
    return moments


def _percent(x: float) -> float:
    """Squeezes any number into 0 to 1."""
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, x))))


def said_signals(conn, moments: list[Hit], hits: list[Hit]) -> list[dict[str, float]]:
    """What the models think of each moment. `said_match` in config.yaml weighs these.
    `hits` are all the hits of this search, to know if its words are said anywhere."""
    texts = [_words(conn, m)["text"] for m in moments]
    checker = registry.match_checker()
    checked = [checker.check(m.wording, [text])[0] for m, text in zip(moments, texts)]
    most_words = max((h.words for h in hits), default=0)
    return [
        {
            "checked": score,
            "meaning": m.meaning,
            "words": m.words,
            "missing": most_words - m.words,
            "short": max(0, ENOUGH_WORDS - len(text.split())) / ENOUGH_WORDS,
        }
        for m, text, score in zip(moments, texts, checked)
    ]


def rate_said(
    conn, query: Query, factor: Callable[[Hit], float], moments: list[Hit], hits: list[Hit]
) -> None:
    """Fills in how well the words of each moment match, from 0 to 1."""
    weights = get_config().search.said_match
    for m, signals in zip(moments, said_signals(conn, moments, hits)):
        x = weights.start + sum(getattr(weights, k) * v for k, v in signals.items())
        m.said_match = _percent(x) * factor(m)


def search(user_id: int, said: str = "", shown: str = "", limit: int = RATED) -> dict:
    """The best moments, best first. Weak ones are included: the page decides what to hide."""
    reading, note = ask_reader(said, shown)
    with connect() as conn:
        said_query, shown_query = read_search(conn, user_id, said, shown, reading)
        queries = [q for q in (said_query, shown_query) if q]
        shown_hits = find_shown(conn, user_id, shown_query) if shown_query else []
        if said_query:
            on_screen = OnScreen(conn, said_query)
            factor = said_factor(said_query, on_screen)
            said_hits = find_said(conn, user_id, said_query, on_screen)
            moments = group_moments(join_both(said_hits, shown_hits) if shown_query else said_hits)
            if shown_query:
                shown_factor = said_factor(shown_query, on_screen)
                moments = best(
                    moments, lambda m: min(factor(m), shown_factor(m)), max(limit, RATED)
                )
            else:
                moments = best(moments, factor, max(limit, RATED))
            for m in moments:
                if m.on_screen:
                    m.seen_at = on_screen.closest(m.video_id, m.start, m.end)
            rate_said(conn, said_query, factor, moments, said_hits)
            moments.sort(key=lambda m: -m.match)
        elif shown_query and shown_query.people and not shown_query.topic:
            # Only a name: these are whole shots already, and joining them would lose some.
            moments = _from_each_video(shown_hits)
            if not moments and len(shown_query.people) > 1:
                never = f"{shown_query.who} are never recognised in the same picture."
                shown_query.note = " ".join(filter(None, [shown_query.note, never]))
        else:
            moments = sorted(group_moments(shown_hits), key=lambda m: -m.match)
        return {
            "results": [_describe(conn, m, queries) for m in moments[:limit]],
            "note": " ".join(dict.fromkeys(filter(None, [*(q.note for q in queries), note])))
            or None,
        }


def _from_each_video(moments: list[Hit]) -> list[Hit]:
    """The best shot of every video, then the second best of every video, and so on. For "all shots
    of Abdullah", which are all about as good, so one video would fill the page."""
    count: dict[int, int] = {}
    turns = []
    for m in sorted(moments, key=lambda m: -m.match):
        count[m.video_id] = count.get(m.video_id, 0) + 1
        turns.append((count[m.video_id], len(turns), m))
    return [m for *_, m in sorted(turns, key=lambda t: t[:2])]


def _why(query: Query, moment: Hit) -> str | None:
    if not query.people:
        return query.why(moment.video_id)
    return f"{query.who}: {'on screen' if moment.on_screen else 'not seen here'}"


def _words(conn, moment: Hit) -> dict:
    """The speech of a moment: `text` as the speech model wrote it, `roman` as the user reads it.
    Lines are short, so the words just before and after belong to it too."""
    if moment.meaning:
        start, end = moment.start - NEARBY_WORDS_S, moment.end + NEARBY_WORDS_S
    else:
        start, end = moment.start, moment.start + 10  # Found by its picture.
    return conn.execute(
        "SELECT coalesce(string_agg(text, ' ' ORDER BY start_s), '') AS text,"
        "       string_agg(roman, ' ' ORDER BY start_s) AS roman"
        "  FROM speech_segments WHERE video_id = %s AND start_s < %s AND end_s > %s",
        (moment.video_id, end, start),
    ).fetchone()


def _describe(conn, moment: Hit, queries: list[Query]) -> dict:
    video = conn.execute(
        "SELECT filename, duration_s, status FROM videos WHERE id = %s", (moment.video_id,)
    ).fetchone()
    frame_id = moment.frame_id
    if frame_id is None:
        at = moment.seen_at or (moment.end if moment.meaning else moment.start)
        frame = conn.execute(
            "SELECT id FROM frames WHERE video_id = %s AND start_s <= %s ORDER BY start_s DESC LIMIT 1",
            (moment.video_id, at),
        ).fetchone()
        frame_id = frame["id"] if frame else None

    def percent(match: float | None) -> int | None:
        return None if match is None else round(100 * match)

    return {
        "video_id": moment.video_id,
        "filename": video["filename"],
        "available": video["status"] != "missing",
        "start": round(moment.start, 2),
        "end": round(moment.end, 2),
        "match": percent(moment.match),
        "said_match": percent(moment.said_match),
        "shown_match": percent(moment.shown_match),
        "why": " · ".join(dict.fromkeys(w for q in queries if (w := _why(q, moment)))) or None,
        "said": _words(conn, moment)["roman"],
        "frame_id": frame_id,
    }
