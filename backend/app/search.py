"""Finds moments by what is said, what is shown, or both."""

from dataclasses import dataclass

from .config import get_config
from .db import connect
from .models import registry
from .roman import search_key

CANDIDATES = 200
# Hits in the same video closer than this are shown as one moment.
JOIN_GAP_S = 8.0
# For "both": the picture may be this far from the words.
BOTH_GAP_S = 10.0
# How far around a spoken hit to read for the text shown with it.
NEARBY_WORDS_S = 2.0
# Roman text scores slightly high against everything, so it is lowered to compare fairly.
ROMAN_PENALTY = 0.03
# A word match this good counts as the same word spelled differently.
WORD_MATCH = 0.55

# Words that say nothing about the topic, in English and Roman Hindi/Urdu.
_FILLER = set(
    search_key("""
    a an the is are was were be been am i you he she it we they my your his her its our their
    of in on at to for from with about and or but not this that these those what where when who
    how why do does did has have had say says said talk talks talking speak speaking tell find show
    hai hain ho hoon tha the thi ka ki ke ko se mein main par pe ne ye yeh vo woh aur ya bhi hi to
    kya kyun kaun kahan kab kaise jo so ek koi kuch nahi nahin na mat ji haan
    """).split()
)


@dataclass
class Hit:
    video_id: int
    start: float
    end: float
    score: float
    said: str | None = None
    frame_id: int | None = None


def _topic_words(query: str) -> list[str]:
    words = [w for w in search_key(query).split() if len(w) > 2]
    return [w for w in words if w not in _FILLER] or words


def find_said(conn, user_id: int, query: str) -> list[Hit]:
    """By meaning, plus a word match that catches names and Roman spellings."""
    cfg = get_config()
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
        ), scored AS (
            SELECT s.id, s.video_id, s.start_s, s.end_s, s.roman, n.meaning,
                   (SELECT coalesce(avg(CASE WHEN m >= %(word_match)s THEN m ELSE 0 END), 0)
                      FROM unnest(%(words)s::text[]) w,
                           LATERAL (SELECT word_similarity(w, s.search_key) AS m) x) AS words
              FROM nearest n
              JOIN speech_segments s ON s.id = n.segment_id
              JOIN videos d ON d.id = s.video_id
             WHERE d.user_id = %(user)s
        )
        SELECT * FROM scored
         WHERE meaning >= %(minimum)s OR words >= %(word_match)s
         ORDER BY meaning + 0.3 * words DESC
         LIMIT %(limit)s
        """,
        {
            "vector": embedder.embed_query(query),
            "words": _topic_words(query),
            "word_match": WORD_MATCH,
            "roman_penalty": ROMAN_PENALTY,
            "model": embedder.name,
            "user": user_id,
            "minimum": cfg.search.said_minimum,
            "limit": CANDIDATES,
        },
    ).fetchall()
    return [
        Hit(
            r["video_id"],
            r["start_s"],
            r["end_s"],
            r["meaning"] + 0.3 * r["words"],
            said=r["roman"],
        )
        for r in rows
    ]


def find_shown(conn, user_id: int, query: str) -> list[Hit]:
    cfg = get_config()
    embedder = registry.image_embedder()
    rows = conn.execute(
        """
        SELECT f.id, f.video_id, f.start_s, f.end_s, 1 - (v.embedding <=> %(vector)s) AS score
          FROM frame_vectors v
          JOIN frames f ON f.id = v.frame_id
          JOIN videos d ON d.id = f.video_id
         WHERE v.model = %(model)s AND d.user_id = %(user)s
         ORDER BY v.embedding <=> %(vector)s
         LIMIT %(limit)s
        """,
        {
            "vector": embedder.embed_query(query),
            "model": embedder.name,
            "user": user_id,
            "limit": CANDIDATES,
        },
    ).fetchall()
    return [
        Hit(r["video_id"], r["start_s"], r["end_s"], r["score"], frame_id=r["id"])
        for r in rows
        if r["score"] >= cfg.search.shown_minimum
    ]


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
                    said=hit.said,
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


def search(user_id: int, said: str = "", shown: str = "", limit: int | None = None) -> list[dict]:
    said, shown = said.strip(), shown.strip()
    limit = limit or get_config().search.results
    with connect() as conn:
        said_hits = find_said(conn, user_id, said) if said else []
        shown_hits = find_shown(conn, user_id, shown) if shown else []
        hits = join_both(said_hits, shown_hits) if said and shown else said_hits or shown_hits
        moments = group_moments(hits)[:limit]
        return [_describe(conn, m) for m in moments]


def _describe(conn, moment: Hit) -> dict:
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
    # Lines are short, so the words just before and after are shown too.
    if moment.said is None:
        words_from, words_to = moment.start, moment.start + 10
    else:
        words_from, words_to = moment.start - NEARBY_WORDS_S, moment.end + NEARBY_WORDS_S
    words = conn.execute(
        "SELECT string_agg(roman, ' ' ORDER BY start_s) AS text FROM speech_segments"
        " WHERE video_id = %s AND start_s < %s AND end_s > %s",
        (moment.video_id, words_to, words_from),
    ).fetchone()
    return {
        "video_id": moment.video_id,
        "filename": video["filename"],
        "available": video["status"] != "missing",
        "start": round(moment.start, 2),
        "end": round(moment.end, 2),
        "score": round(moment.score, 3),
        "said": words["text"],
        "frame_id": frame_id,
    }
