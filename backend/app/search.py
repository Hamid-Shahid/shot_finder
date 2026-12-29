"""Finds moments by what is said, what is shown, or both, and rates how well each one matches."""

import math
from collections.abc import Callable
from dataclasses import dataclass

from .config import get_config
from .db import connect
from .models import registry
from .query import Query, has_words, topic_words, understand

CANDIDATES = 500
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
    frame_id: int | None = None
    said_match: float | None = None
    shown_match: float | None = None

    @property
    def match(self) -> float:
        """Both must be right, so a shot is as good as the weaker of the two."""
        return min(m for m in (self.said_match, self.shown_match) if m is not None)


def best(hits: list[Hit], factor: Callable[[int], float], count: int) -> list[Hit]:
    """The hits worth a closer look. Half are the best in any video, so that a name in the search
    never hides a perfect shot elsewhere. The rest prefer the videos that belong to the name."""
    picked = sorted(hits, key=lambda h: -h.score)[: count // 2]
    seen = {id(h) for h in picked}
    others = [h for h in hits if id(h) not in seen]
    others.sort(key=lambda h: -h.score * factor(h.video_id))
    return picked + others[: count - len(picked)]


def find_said(conn, user_id: int, query: Query) -> list[Hit]:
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
            "vector": embedder.embed_query(query.topic),
            "words": topic_words(query.topic),
            "word_match": WORD_MATCH,
            "roman_penalty": ROMAN_PENALTY,
            "model": embedder.name,
            "user": user_id,
        },
    ).fetchall()
    hits = [
        Hit(
            r["video_id"],
            r["start_s"],
            r["end_s"],
            r["meaning"] + 0.3 * r["words"],
            meaning=r["meaning"],
            words=r["words"],
        )
        for r in rows
    ]
    return best(hits, query.factor, CANDIDATES)


def find_shown(conn, user_id: int, query: Query) -> list[Hit]:
    embedder = registry.image_embedder()
    rows = conn.execute(
        """
        SELECT f.id, f.video_id, f.start_s, f.end_s, 1 - (v.embedding <=> %(vector)s) AS picture
          FROM frame_vectors v
          JOIN frames f ON f.id = v.frame_id
          JOIN videos d ON d.id = f.video_id
         WHERE v.model = %(model)s AND d.user_id = %(user)s
        """,
        {
            "vector": embedder.embed_query(query.topic),
            "model": embedder.name,
            "user": user_id,
        },
    ).fetchall()
    hits = [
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
    return best(hits, query.factor, CANDIDATES)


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
                    picture=picture.picture,
                    frame_id=picture.frame_id,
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


def said_signals(conn, topic: str, moments: list[Hit], hits: list[Hit]) -> list[dict[str, float]]:
    """What the models think of each moment. `said_match` in config.yaml weighs these.
    `hits` are all the hits of this search, to know if its words are said anywhere."""
    texts = [_words(conn, m)["text"] for m in moments]
    checked = registry.match_checker().check(topic, texts)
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


def rate_said(conn, query: Query, moments: list[Hit], hits: list[Hit]) -> None:
    """Fills in how well the words of each moment match, from 0 to 1."""
    weights = get_config().search.said_match
    for m, signals in zip(moments, said_signals(conn, query.topic, moments, hits)):
        x = weights.start + sum(getattr(weights, k) * v for k, v in signals.items())
        m.said_match = _percent(x) * query.factor(m.video_id)


def rate_shown(query: Query, moments: list[Hit]) -> None:
    """The same for the picture. This one is quick, so any number of moments is fine."""
    weights = get_config().search.shown_match
    for m in moments:
        m.shown_match = _percent(weights.start + weights.picture * m.picture)
        m.shown_match *= query.factor(m.video_id)


def search(user_id: int, said: str = "", shown: str = "", limit: int = RATED) -> dict:
    """The best moments, best first. Weak ones are included: the page decides what to hide."""
    with connect() as conn:
        said_query = understand(conn, user_id, said) if has_words(said) else None
        shown_query = understand(conn, user_id, shown, spoken=False) if has_words(shown) else None
        queries = [q for q in (said_query, shown_query) if q]
        said_hits = find_said(conn, user_id, said_query) if said_query else []
        shown_hits = find_shown(conn, user_id, shown_query) if shown_query else []
        both = len(queries) == 2
        moments = group_moments(
            join_both(said_hits, shown_hits) if both else said_hits + shown_hits
        )
        if said_query:
            moments = best(
                moments, lambda video: min(q.factor(video) for q in queries), max(limit, RATED)
            )
            rate_said(conn, said_query, moments, said_hits)
        if shown_query:
            rate_shown(shown_query, moments)
        moments.sort(key=lambda m: -m.match)
        return {
            "results": [_describe(conn, m, queries) for m in moments[:limit]],
            "note": " ".join(q.note for q in queries if q.note) or None,
        }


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
        frame = conn.execute(
            "SELECT id FROM frames WHERE video_id = %s AND start_s <= %s ORDER BY start_s DESC LIMIT 1",
            (moment.video_id, moment.end),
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
        "why": " · ".join(dict.fromkeys(w for q in queries if (w := q.why(moment.video_id))))
        or None,
        "said": _words(conn, moment)["roman"],
        "frame_id": frame_id,
    }
