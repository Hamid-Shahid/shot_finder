"""Knows who is who. Puts the faces of the same person together, across all videos.

A face is a list of numbers, and two pictures of one person give similar numbers. The app groups
them into people without a name. The user names a person once, and that person is then known in
every video, also where nobody says the name. The limits are under `faces` in config.yaml.
"""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import get_config, get_settings
from .db import connect
from .faces import Seen
from .models.base import overlap

# Seen clearly less often than this, a face does not become a person. It can still join one.
ENOUGH_PICTURES = 3
# Two faces in one picture are two people. A few such pictures may be a mistake or a mirror:
# this many, or this part of all pictures.
TOGETHER = 1
TOGETHER_PART = 0.1
# Two scores closer than this are the same. Computers round, which could make A closest to B, B to
# C and C to A, without an end.
ROUNDING = 1e-5
# A face at the same time and place as before is the same face.
SAME_PLACE = 0.5
PORTRAITS = 4
# The user is asked for the names of people who are on screen for at least this part of a video. In
# four test videos these were 23 of 243 people: the main actors, the speakers and their guests.
# Pictures are often a bit further apart than config.yaml asks for, so in practice it is 2 to 3%.
MAIN_PART = 0.02
# A new version of a video that differs less than this in length is still the same video.
SAME_LENGTH_S = 2
# Answers of the user about a person `p`, which must not be lost when a video is done again.
ANSWERED = """(p.name IS NOT NULL
    OR EXISTS (SELECT 1 FROM people_skipped s WHERE s.person_id = p.id)
    OR EXISTS (SELECT 1 FROM people_different d WHERE p.id IN (d.person_id, d.other_id)))"""


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / (np.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-9)


def join_alike(faces: np.ndarray, limit: float) -> list[list[int]]:
    """Joins the two most alike groups again and again, until none are alike enough.
    How alike two groups are is the average over all their pairs, so one odd pair joins nothing."""
    middle = faces.astype(np.float32)
    size = np.ones(len(faces), dtype=np.float32)
    active = np.ones(len(faces), dtype=bool)
    groups = {i: [i] for i in range(len(faces))}
    chain: list[int] = []  # Each one is the most alike to the one before it.
    while active.any():
        if not chain:
            chain = [int(np.argmax(active))]
        i = chain[-1]
        alike = middle @ middle[i]
        alike[~active] = -np.inf
        alike[i] = -np.inf
        j = int(alike.argmax())
        if len(chain) > 1 and alike[chain[-2]] >= alike[j] - ROUNDING:
            j = chain[-2]
        if alike[j] < limit:
            active[i] = False  # Nothing will ever be alike enough, so this group is finished.
            chain.pop()
        elif len(chain) > 1 and j == chain[-2]:  # Each is the best match of the other.
            del chain[-2:]
            middle[i] = (size[i] * middle[i] + size[j] * middle[j]) / (size[i] + size[j])
            size[i] += size[j]
            active[j] = False
            groups[i] += groups.pop(j)
        else:
            chain.append(j)
    return list(groups.values())


def _are_two_people(together: int, pictures: int) -> bool:
    return together > max(TOGETHER, TOGETHER_PART * pictures)


def _split_lookalikes(
    faces: np.ndarray, times: list[float], group: list[int], limit: float
) -> list[list[int]]:
    """Two people who look alike and are often in the same picture must not be one group."""
    pictures = Counter(times[i] for i in group)
    twice = sum(n > 1 for n in pictures.values())
    if limit > 0.95 or not _are_two_people(twice, len(pictures)):
        return [group]
    parts = join_alike(faces[group], limit + 0.05)
    return [
        smaller
        for part in parts
        for smaller in _split_lookalikes(faces, times, [group[k] for k in part], limit + 0.05)
    ]


def group_faces(faces: np.ndarray, times: list[float]) -> list[list[int]]:
    """The people among the clear faces of one video, as lists of positions, biggest first."""
    if not len(faces):
        return []
    limits = get_config().faces
    groups = [
        set(part)
        for group in join_alike(faces, limits.same_face)
        for part in _split_lookalikes(faces, times, group, limits.same_face)
    ]
    # One person can make several groups, such as front and side views. Their averages tell.
    while True:
        groups.sort(key=len, reverse=True)
        middles = _unit(np.stack([faces[list(g)].mean(axis=0) for g in groups]))
        alike = np.triu(middles @ middles.T, 1)
        pairs = np.argwhere(alike >= limits.same_person)
        for a, b in pairs[np.argsort(-alike[tuple(pairs.T)])]:
            in_a, in_b = ({times[i] for i in groups[k]} for k in (a, b))
            if not _are_two_people(len(in_a & in_b), min(len(in_a), len(in_b))):
                groups[a] |= groups.pop(b)
                break
        else:
            return [sorted(g) for g in groups]


def lock(conn, user_id: int) -> None:
    """The worker and the web page may change people at the same time. This makes one wait.
    Call it before anything else in the transaction, or the two could wait for each other."""
    conn.execute("SELECT 1 FROM users WHERE id = %s FOR NO KEY UPDATE", (user_id,))


def remember(conn, user_id: int, video_id: int, model: str, seen: list[tuple[Seen, str]]) -> None:
    """Saves the faces of a video, each with its file, and works out who they are.
    Replaces the faces saved before. People with a name keep it, and people who were skipped are not
    asked for again."""
    limits = get_config().faces
    faces = [s for s, _ in seen]
    vectors = np.stack([f.vector for f in faces]) if faces else np.zeros((0, 1))
    clear = [i for i, f in enumerate(faces) if f.clear >= limits.clear]
    # The slow part, so it comes before the lock.
    groups = [
        [clear[k] for k in g] for g in group_faces(vectors[clear], [faces[i].time for i in clear])
    ]

    lock(conn, user_id)
    known_ids, known = _known(conn, user_id, model, video_id)
    before = conn.execute(
        "SELECT f.time_s, f.box, f.model, f.embedding,"
        f" CASE WHEN {ANSWERED} THEN p.id END AS person_id"
        "  FROM faces f LEFT JOIN people p ON p.id = f.person_id WHERE f.video_id = %s",
        (video_id,),
    ).fetchall()
    conn.execute("DELETE FROM faces WHERE video_id = %s", (video_id,))
    for old in before:
        # Another model cannot compare its faces with the old ones, but the place is the same.
        old["vector"] = as_array(old["embedding"]) if old["model"] == model else None

    person_of: dict[int, int] = {}
    group_of: dict[int, int] = {}
    alike: dict[int, float] = {}
    seen_at: defaultdict[int, set[float]] = defaultdict(set)  # Only once in each picture.
    here_ids, here = [], []

    was = [_was(before, [faces[i] for i in group]) for group in groups]
    # Those who were known here go first, or somebody who looks like them could take their place.
    for number in sorted(range(len(groups)), key=lambda n: was[n] is None):
        group, person = groups[number], was[number]
        middle = _unit(vectors[group].mean(axis=0))
        times = {faces[i].time for i in group}
        if person is None and known_ids:
            scores = known @ middle
            for k in np.argsort(-scores):
                if scores[k] < limits.same_person:
                    break
                if not _are_two_people(len(times & seen_at[known_ids[k]]), len(times)):
                    person = known_ids[k]
                    break
        if person is None:
            if len(times) < ENOUGH_PICTURES:
                continue
            person = conn.execute(
                "INSERT INTO people (user_id) VALUES (%s) RETURNING id", (user_id,)
            ).fetchone()["id"]
        seen_at[person].update(times)
        here_ids.append(person)
        here.append(middle)
        for i in group:
            person_of[i], group_of[i] = person, number
            alike[i] = float(vectors[i] @ middle)

    all_ids = [*known_ids, *here_ids]
    left = [i for i in range(len(faces)) if i not in person_of]
    if all_ids and left:
        middles = np.stack([*known, *here])
        for row, person, score in _best_first(
            vectors[left], middles, all_ids, np.isin(all_ids, here_ids)
        ):
            i = left[row]
            if faces[i].time not in seen_at[person]:
                person_of[i], alike[i] = person, score
                seen_at[person].add(faces[i].time)
    for i in left:
        # The same face at the same place as before, for example when the model has changed.
        person = None if i in person_of else _was(before, [faces[i]])
        if person is not None and faces[i].time not in seen_at[person]:
            person_of[i], alike[i] = person, limits.left_over
            seen_at[person].add(faces[i].time)

    conn.cursor().executemany(
        "INSERT INTO faces (video_id, person_id, group_no, time_s, box, clear, alike, file, model,"
        " embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [
            (
                video_id,
                person_of.get(i),
                group_of.get(i),
                face.time,
                list(face.box),
                face.clear,
                alike.get(i),
                file,
                model,
                face.vector,
            )
            for i, (face, file) in enumerate(seen)
        ],
    )
    if here_ids:
        _find_in_others(conn, user_id, video_id, model, here_ids, np.stack(here))
    remove_unused(conn, user_id)


def _best_first(
    faces: np.ndarray, middles: np.ndarray, people: list[int], in_video: np.ndarray
) -> list[tuple[int, int, float]]:
    """Which person each left-over face is most like, the surest first: when two faces in one
    picture are like the same person, the better one gets it. Unsure ones are left out.
    `in_video` tells for each face and person if the person is in the same video for sure.
    Otherwise it is much more likely somebody who looks a bit like them."""
    limits = get_config().faces
    scores = faces @ middles.T
    scores[scores < np.where(in_video, limits.left_over, limits.same_person)] = 0
    best = scores.argmax(axis=1)
    found = [(i, people[k], float(scores[i, k])) for i, k in enumerate(best) if scores[i, k]]
    return sorted(found, key=lambda f: -f[2])


def _known(conn, user_id: int, model: str, video_id: int) -> tuple[list[int], np.ndarray]:
    """The average face of everybody known so far, one for each video and each side of the face.
    From the video itself, which is being done again, only people the user has said something about.
    For somebody with a name who has no clear face left, the unclear ones must do."""
    rows = conn.execute(
        "SELECT f.person_id, avg(f.embedding) AS middle FROM faces f"
        " JOIN people p ON p.id = f.person_id"
        " WHERE p.user_id = %s AND f.model = %s"
        " AND (f.group_no IS NOT NULL OR (p.name IS NOT NULL AND NOT EXISTS"
        "      (SELECT 1 FROM faces c WHERE c.person_id = p.id AND c.group_no IS NOT NULL)))"
        f" AND (f.video_id <> %s OR {ANSWERED})"
        " GROUP BY f.person_id, f.video_id, f.group_no",
        (user_id, model, video_id),
    ).fetchall()
    if not rows:
        return [], np.zeros((0, 1))
    return [r["person_id"] for r in rows], _unit(np.stack([as_array(r["middle"]) for r in rows]))


def as_array(vector) -> np.ndarray:
    """A vector from the database."""
    return np.asarray(vector.to_numpy() if hasattr(vector, "to_numpy") else vector, np.float32)


def _was(before: list[dict], group: list[Seen]) -> int | None:
    """Who the user said this was, when most of these faces were saved before. They must also look
    the same: another video can have the name of this file now."""
    alike = get_config().faces.same_person
    votes = Counter(
        old["person_id"]
        for face in group
        for old in before
        if abs(old["time_s"] - face.time) < 0.1
        and overlap(old["box"], face.box) >= SAME_PLACE
        and (old["vector"] is None or old["vector"] @ face.vector >= alike)
    )
    del votes[None]
    if not votes:
        return None
    person, count = votes.most_common(1)[0]
    return person if 2 * count > len(group) else None


def _find_in_others(conn, user_id, video_id, model, ids: list[int], middles: np.ndarray) -> None:
    """Somebody seen too little or too unclearly in an older video may be known now."""
    rows = conn.execute(
        "SELECT f.id, f.video_id, f.time_s, f.embedding FROM faces f"
        " JOIN videos v ON v.id = f.video_id WHERE v.user_id = %s AND f.video_id <> %s"
        " AND f.model = %s AND f.person_id IS NULL",
        (user_id, video_id, model),
    ).fetchall()
    if not rows:
        return
    vectors = np.stack([as_array(r["embedding"]) for r in rows])
    videos_of: defaultdict[int, set[int]] = defaultdict(set)
    for row in conn.execute(
        "SELECT DISTINCT person_id, video_id FROM faces"
        " WHERE person_id = ANY(%s) AND group_no IS NOT NULL",
        (ids,),
    ):
        videos_of[row["person_id"]].add(row["video_id"])
    in_video = np.array([[r["video_id"] in videos_of[p] for p in ids] for r in rows])
    for i, person, alike in _best_first(vectors, middles, ids, in_video):
        conn.execute(
            "UPDATE faces SET person_id = %(person)s, alike = %(alike)s WHERE id = %(id)s"
            " AND NOT EXISTS (SELECT 1 FROM faces o WHERE o.video_id = %(video)s"
            "                 AND o.time_s = %(time)s AND o.person_id = %(person)s)",
            {
                "person": person,
                "alike": alike,
                "id": rows[i]["id"],
                "video": rows[i]["video_id"],
                "time": rows[i]["time_s"],
            },
        )


def move(conn, old_video: int, new_video: int, model: str) -> None:
    """For a new version of a video file, just before its own faces are saved, so that the names are
    not lost. Only faces of this model: others cannot be compared."""
    conn.execute(
        "UPDATE faces SET video_id = %(new)s, file = %(new)s || substr(file, strpos(file, '/'))"
        " WHERE video_id = %(old)s AND model = %(model)s",
        {"new": new_video, "old": old_video, "model": model},
    )
    # Not for a completely different video that happens to have the same file name.
    conn.execute(
        "UPDATE people_skipped s SET video_id = new.id FROM videos new, videos old"
        " WHERE new.id = %s AND old.id = %s AND s.video_id = old.id"
        " AND coalesce(abs(new.duration_s - old.duration_s), 0) < %s",
        (new_video, old_video, SAME_LENGTH_S),
    )
    folder = get_settings().faces_dir / str(old_video)
    if folder.is_dir():
        new_folder = folder.with_name(str(new_video))
        new_folder.mkdir(exist_ok=True)
        for part in folder.iterdir():
            part.rename(new_folder / part.name)


def remove_unused(conn, user_id: int) -> None:
    """Deletes people who are in no video any more. Needs the lock."""
    conn.execute(
        "DELETE FROM people p WHERE user_id = %s"
        " AND NOT EXISTS (SELECT 1 FROM faces f WHERE f.person_id = p.id)",
        (user_id,),
    )


def main_people(conn, user_id: int) -> dict[int, bool]:
    """Everybody who matters in a video, and whether the user must still be asked who it is."""
    rows = conn.execute(
        """
        SELECT p.id, p.name IS NULL AND bool_or(s.person_id IS NULL) AS ask
          FROM (SELECT f.person_id, f.video_id,
                       -- Many short shots have many pictures in a short time. That counts once.
                       count(DISTINCT floor(f.time_s / %(every)s)) AS pictures
                  FROM faces f JOIN people p ON p.id = f.person_id
                 WHERE p.user_id = %(user)s GROUP BY 1, 2) seen
          JOIN people p ON p.id = seen.person_id
          JOIN videos v ON v.id = seen.video_id
          LEFT JOIN people_skipped s ON (s.person_id, s.video_id) = (seen.person_id, seen.video_id)
         WHERE v.status <> 'missing' AND seen.pictures >= %(enough)s
           AND seen.pictures * %(every)s >= %(part)s * coalesce(v.duration_s, 0)
         GROUP BY p.id
        """,
        {
            "user": user_id,
            "enough": ENOUGH_PICTURES,
            "every": get_config().indexing.frame_every_seconds,
            "part": MAIN_PART,
        },
    )
    return {r["id"]: r["ask"] for r in rows}


def _maybe_same(conn, user_id: int) -> dict[int, int]:
    """For people without a name: who they look like a bit, among those with a name. Not when the
    user said no, or when the two are in one picture."""
    groups = conn.execute(
        "SELECT f.person_id, f.model, p.name IS NOT NULL AS named, avg(f.embedding) AS middle"
        "  FROM faces f JOIN people p ON p.id = f.person_id"
        " WHERE p.user_id = %s AND f.group_no IS NOT NULL"
        " GROUP BY f.person_id, p.name, f.model, f.video_id, f.group_no",
        (user_id,),
        binary=True,  # Reading so many numbers as text takes as long as all the rest.
    ).fetchall()
    alike: dict[tuple[int, int], float] = {}
    for model in {g["model"] for g in groups}:
        named = [g for g in groups if g["model"] == model and g["named"]]
        nameless = [g for g in groups if g["model"] == model and not g["named"]]
        if not named or not nameless:
            continue
        one, two = (
            _unit(np.stack([as_array(g["middle"]) for g in part])) for part in (nameless, named)
        )
        scores = one @ two.T
        for i, k in np.argwhere(scores >= get_config().faces.maybe_same):
            pair = nameless[i]["person_id"], named[k]["person_id"]
            alike[pair] = max(alike.get(pair, 0), float(scores[i, k]))
    if not alike:
        return {}
    everybody = [person for pair in alike for person in pair]
    for row in conn.execute(
        "SELECT person_id, other_id FROM people_different WHERE person_id = ANY(%s)", (everybody,)
    ):
        one, other = row["person_id"], row["other_id"]
        alike.pop((one, other), None)
        alike.pop((other, one), None)
    seen_at: defaultdict[int, set] = defaultdict(set)
    for row in conn.execute(
        "SELECT DISTINCT person_id, video_id, time_s FROM faces WHERE person_id = ANY(%s)",
        (everybody,),
    ):
        seen_at[row["person_id"]].add((row["video_id"], row["time_s"]))
    found: dict[int, int] = {}
    for (person, other), _ in sorted(alike.items(), key=lambda pair: -pair[1]):
        a, b = seen_at[person], seen_at[other]
        if person not in found and not _are_two_people(len(a & b), min(len(a), len(b))):
            found[person] = other
    return found


def list_people(conn, user_id: int) -> list[dict]:
    """People with a name first, then those seen most. `faces` are typical pictures of them, from
    different parts of the videos, so that a wrong group is easy to notice. `main` are those who
    matter in a video, `ask` those of them the user should name, and `maybe` is the id of somebody
    with a name who can be the same person."""
    listed = conn.execute(
        """
        WITH parts AS (
            SELECT f.id, f.person_id, f.video_id, f.time_s, f.alike, ntile(%(portraits)s) OVER (
                       PARTITION BY f.person_id ORDER BY f.video_id, f.time_s) AS part
              FROM faces f JOIN people p ON p.id = f.person_id
             WHERE p.user_id = %(user)s
        ), typical AS (
            SELECT DISTINCT ON (person_id, part) person_id, part, id
              FROM parts ORDER BY person_id, part, alike DESC, id
        )
        SELECT p.id, p.name, n.videos, t.faces,
               EXISTS (SELECT 1 FROM people_skipped s WHERE s.person_id = p.id) AS skipped
          FROM people p
          JOIN (SELECT person_id, count(DISTINCT video_id) AS videos,
                       count(DISTINCT (video_id, time_s)) AS pictures
                  FROM parts GROUP BY person_id) n ON n.person_id = p.id
          JOIN (SELECT person_id, array_agg(id ORDER BY part) AS faces
                  FROM typical GROUP BY person_id) t ON t.person_id = p.id
         ORDER BY p.name IS NULL, lower(p.name), n.pictures DESC, p.id
        """,
        {"user": user_id, "portraits": PORTRAITS},
    ).fetchall()
    main = main_people(conn, user_id)
    maybe = _maybe_same(conn, user_id)
    return [
        {**p, "main": p["id"] in main, "ask": main.get(p["id"], False), "maybe": maybe.get(p["id"])}
        for p in listed
    ]


def skip(conn, user_id: int, person_id: int) -> bool:
    """Do not ask who this is, for all videos they are in now."""
    lock(conn, user_id)
    conn.execute(
        "INSERT INTO people_skipped SELECT DISTINCT f.person_id, f.video_id"
        "  FROM faces f JOIN people p ON p.id = f.person_id WHERE p.id = %s AND p.user_id = %s"
        " ON CONFLICT DO NOTHING",
        (person_id, user_id),
    )
    return _exist(conn, user_id, person_id)


def say_same(conn, user_id: int, person_id: int, other_id: int) -> bool:
    """The first one becomes a part of the other one."""
    lock(conn, user_id)
    if person_id == other_id or not _exist(conn, user_id, person_id, other_id):
        return False
    _join(conn, person_id, other_id)
    return True


def _join(conn, person_id: int, into: int) -> None:
    conn.execute("UPDATE faces SET person_id = %s WHERE person_id = %s", (into, person_id))
    # Whoever is not this person is not the other one either.
    conn.execute(
        "INSERT INTO people_different"
        " SELECT %(into)s, other_id FROM people_different"
        "  WHERE person_id = %(person)s AND other_id <> %(into)s"
        " UNION SELECT person_id, %(into)s FROM people_different"
        "  WHERE other_id = %(person)s AND person_id <> %(into)s ON CONFLICT DO NOTHING",
        {"person": person_id, "into": into},
    )
    conn.execute("DELETE FROM people WHERE id = %s", (person_id,))


def say_different(conn, user_id: int, person_id: int, other_id: int) -> bool:
    """Do not ask again if these two are the same person."""
    lock(conn, user_id)
    if not _exist(conn, user_id, person_id, other_id):
        return False
    conn.execute(
        "INSERT INTO people_different VALUES (%s, %s) ON CONFLICT DO NOTHING", (person_id, other_id)
    )
    return True


def _exist(conn, user_id: int, *people: int) -> bool:
    found = conn.execute(
        "SELECT count(*) AS n FROM people WHERE user_id = %s AND id = ANY(%s)",
        (user_id, list(people)),
    ).fetchone()
    return found["n"] == len(set(people))


def rename(conn, user_id: int, person_id: int, name: str) -> int | None:
    """Gives a person a name. If somebody has exactly that name already, the two become one person.
    Returns the id of the person, which is the one that had the name first, or None when the person
    is gone."""
    lock(conn, user_id)
    name = " ".join("".join(c if c.isprintable() else " " for c in name).split())
    same = conn.execute(
        "SELECT id FROM people WHERE user_id = %s AND id <> %s AND lower(name) = lower(%s)"
        " ORDER BY id LIMIT 1",
        (user_id, person_id, name),
    ).fetchone()
    done = conn.execute(
        "UPDATE people SET name = %s WHERE id = %s AND user_id = %s RETURNING id",
        (name or None, person_id, user_id),
    ).fetchone()
    if not done:
        return None
    if same:
        _join(conn, person_id, same["id"])
        return same["id"]
    return person_id


def _maybe_them(conn, user_id: int, person_id: int) -> list[int]:
    """Faces of nobody that look a bit like this person."""
    averages = conn.execute(
        "SELECT model, avg(embedding) AS middle FROM faces"
        " WHERE person_id = %s AND group_no IS NOT NULL GROUP BY model, video_id, group_no",
        (person_id,),
    ).fetchall()
    found = []
    for model in {r["model"] for r in averages}:
        middles = np.stack([as_array(r["middle"]) for r in averages if r["model"] == model])
        for face in conn.execute(
            "SELECT f.id, f.embedding FROM faces f JOIN videos v ON v.id = f.video_id"
            " WHERE v.user_id = %s AND f.model = %s AND f.person_id IS NULL",
            (user_id, model),
        ):
            alike = _unit(middles) @ as_array(face["embedding"])
            if alike.max() >= get_config().faces.same_face:
                found.append(face["id"])
    return found


def forget(user_id: int, person_id: int) -> bool:
    """Deletes a person with all saved faces and pictures of them, also those that were too unclear
    to be sure. The videos are not touched."""
    with connect() as conn:
        lock(conn, user_id)
        if not conn.execute(
            "SELECT 1 FROM people WHERE id = %s AND user_id = %s", (person_id, user_id)
        ).fetchone():
            return False
        files = conn.execute(
            "DELETE FROM faces WHERE person_id = %s OR id = ANY(%s) RETURNING file",
            (person_id, _maybe_them(conn, user_id, person_id)),
        ).fetchall()
        conn.execute("DELETE FROM people WHERE id = %s", (person_id,))
    for row in files:
        picture = get_settings().faces_dir / row["file"]
        picture.unlink(missing_ok=True)
        portrait_file(picture).unlink(missing_ok=True)
    return True


def portrait_file(picture: Path) -> Path:
    """The picture of only the face, next to the picture of the person."""
    return picture.with_name(f"{picture.stem}_face.jpg")
