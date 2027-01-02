"""Scans sources and indexes videos.

Each stage saves its result and the model that made it. If a job is interrupted or a
model is changed in config.yaml, only the missing stages run again.
"""

import logging
import shutil
import tempfile
import uuid
from collections.abc import Callable, Iterator
from itertools import batched
from pathlib import Path

from PIL import Image

from . import faces, media, people, speech
from .config import get_config, get_settings
from .db import connect
from .models import registry
from .roman import romanize, search_key
from .sources import open_source
from .sources.base import FileGone, SourceFile

log = logging.getLogger(__name__)


class FileChanged(Exception):
    """The file is gone, another video has its name now, or it is still being copied. Needs a new
    scan."""

    def __init__(self, source_id: int):
        super().__init__("The file has changed")
        self.source_id = source_id


def _wanted() -> dict[str, str]:
    """What a finished video should have been made with, according to config.yaml."""
    cfg = get_config()
    return {
        "frames_key": f"{cfg.indexing.frame_every_seconds}/{cfg.indexing.same_frame_difference}"
        f" v{media.VERSION}",
        "image_model": f"{cfg.image_search.provider}:{cfg.image_search.model}",
        "face_model": f"{cfg.face_finder.provider}:{cfg.face_finder.model} {_recognizer()}"
        f" {cfg.indexing.frame_every_seconds} v{faces.VERSION}.{media.VERSION}",
        "look_model": f"{cfg.image_search.provider}:{cfg.image_search.model}",
        "speech_model": " ".join(
            f"{m.provider}:{m.model}"
            for m in (cfg.hindi_speech, cfg.english_speech, cfg.language_detector)
        )
        + f" v{speech.VERSION}",
        "text_model": f"{cfg.text_search.provider}:{cfg.text_search.model}",
    }


def _recognizer() -> str:
    """Only faces that were read by the same model can be compared."""
    cfg = get_config().face_recognition
    return f"{cfg.provider}:{cfg.model}"


def scan_source(source_id: int, look_in: Callable[[int], None] | None = None) -> list[int]:
    """Update the video list from the source. Returns the ids of videos that need indexing.
    When a video is gone, look_in is called with the user's other sources: it can be there now."""
    with connect() as conn:
        source = conn.execute("SELECT * FROM sources WHERE id = %s", (source_id,)).fetchone()
    files = list(open_source(source["kind"], source["location"]).list_files())
    with connect() as conn:
        people.lock(conn, source["user_id"])
        rows = conn.execute("SELECT * FROM videos WHERE source_id = %s ORDER BY id", (source_id,))
        left = {r["id"]: r for r in rows}
        old_keys = {video_id: r["source_key"] for video_id, r in left.items()}

        # First by what is in the files: names of files change, and can even be swapped.
        same: dict[int, SourceFile] = {}
        new = files
        for same_name in (True, False):
            files, new = new, []
            for file in files:
                video_id = _find(left, file, same_name)
                if video_id is None:
                    new.append(file)
                else:
                    same[video_id] = file
                    del left[video_id]
        by_key = {r["source_key"]: r for r in left.values()}
        replaced = {f.key: left.pop(by_key[f.key]["id"]) for f in new if f.key in by_key}
        lost = any(
            v["status"] != "missing" and not _never_read(v)
            for v in [*left.values(), *replaced.values()]
        )

        for video_id in [*same, *(r["id"] for r in replaced.values())]:
            _set(conn, video_id, source_key=f"{video_id} is moving")  # Two videos may swap names.
        names = {file.key for file in same.values()}
        for gone, video in left.items():
            if _never_read(video):  # It has nothing to keep.
                conn.execute("DELETE FROM videos WHERE id = %s", (gone,))
                continue
            _set(conn, gone, status="missing", stage=None)
            if video["source_key"] in names:  # Another video has its name now.
                _set(conn, gone, source_key=f"{gone} was {video['source_key']}")
        for video_id, file in same.items():
            _set(conn, video_id, source_key=file.key, filename=file.filename)
        conn.execute(
            "UPDATE videos SET status = 'waiting', error = NULL WHERE (status = 'missing'"
            " AND id = ANY(%s)) OR (status = 'failed' AND id = ANY(%s))",
            (list(same), [i for i, file in same.items() if file.key != old_keys[i]]),
        )
        for file in new:
            old = replaced.get(file.key)
            video_id = conn.execute(
                "INSERT INTO videos (user_id, source_id, source_key, filename, size_bytes,"
                " fingerprint, status) VALUES (%s, %s, %s, %s, %s, %s, 'duplicate') RETURNING id",
                (
                    source["user_id"],
                    source_id,
                    file.key,
                    file.filename,
                    file.size_bytes,
                    file.fingerprint,
                ),
            ).fetchone()["id"]
            if old and (_never_read(old) or old["replaces"]):
                # It never got faces of its own, but the one before it may have.
                _set(conn, video_id, replaces=old["replaces"])
                conn.execute("DELETE FROM videos WHERE id = %s", (old["id"],))
                delete_files(old["id"])
            elif old:
                _set(conn, video_id, replaces=old["id"])
                _set(conn, old["id"], status="missing", stage=None)
        others = _use_duplicates(conn, source["user_id"], source_id)
        for old in replaced.values():
            _forget_index(conn, old["id"])
        people.remove_unused(conn, source["user_id"])
        # Finished videos go back on the list when a model or setting has changed since.
        conn.execute(
            "UPDATE videos SET status = 'waiting' WHERE source_id = %(source)s AND status = 'done'"
            " AND (frames_key, image_model, face_model, look_model, speech_model, text_model)"
            " IS DISTINCT FROM (%(frames_key)s, %(image_model)s, %(face_model)s, %(look_model)s,"
            " %(speech_model)s, %(text_model)s)",
            {"source": source_id, **_wanted()},
        )
        waiting = conn.execute(
            "SELECT id FROM videos WHERE source_id = %s AND status = 'waiting' ORDER BY id",
            (source_id,),
        ).fetchall()
        other_sources = conn.execute(
            "SELECT id FROM sources WHERE user_id = %s AND id <> %s ORDER BY id",
            (source["user_id"], source_id),
        ).fetchall()
    if lost and look_in:
        for other in other_sources:
            look_in(other["id"])
    return [*(r["id"] for r in waiting), *others]


def _never_read(video: dict) -> bool:
    """Copies, and videos that were gone or replaced before their turn."""
    return video["frames_key"] is None and video["face_model"] is None


def _forget_index(conn, video_id: int) -> None:
    """Of an old version of a file, only the faces are of use. Not when it has turned up elsewhere."""
    if conn.execute(
        "UPDATE videos SET frames_key = NULL, image_model = NULL, speech_model = NULL,"
        " text_model = NULL WHERE id = %s AND status = 'missing' RETURNING id",
        (video_id,),
    ).fetchone():
        conn.execute("DELETE FROM frames WHERE video_id = %s", (video_id,))
        conn.execute("DELETE FROM speech_segments WHERE video_id = %s", (video_id,))
        shutil.rmtree(get_settings().thumbs_dir / str(video_id), ignore_errors=True)


def _find(videos: dict[int, dict], file: SourceFile, same_name: bool) -> int | None:
    for video_id, video in videos.items():
        if video["fingerprint"] == file.fingerprint and (
            not same_name or video["source_key"] == file.key
        ):
            return video_id
    return None


def _use_duplicates(conn, user_id: int, source_id: int) -> list[int]:
    """The same video in two places is indexed once. When that one is gone, the other takes over,
    with everything that is known. Returns the ones in other sources that need indexing."""
    others = []
    for video in conn.execute(
        "SELECT * FROM videos WHERE user_id = %s AND status = 'duplicate' ORDER BY id", (user_id,)
    ).fetchall():
        twins = conn.execute(
            "SELECT id, status FROM videos WHERE user_id = %s AND fingerprint = %s AND id <> %s"
            " AND status <> 'duplicate' ORDER BY id",
            (user_id, video["fingerprint"], video["id"]),
        ).fetchall()
        if any(t["status"] != "missing" for t in twins):
            continue
        video_id = video["id"]
        if twins:
            video_id = twins[0]["id"]
            conn.execute("DELETE FROM videos WHERE id = %s", (video["id"],))
            delete_files(video["id"])
            _set(conn, video_id, **{k: video[k] for k in ("source_id", "source_key", "filename")})
        _set(conn, video_id, status="waiting", error=None)
        if video["source_id"] != source_id:
            others.append(video_id)
    conn.execute(
        "UPDATE videos new SET replaces = NULL FROM videos old WHERE old.id = new.replaces"
        " AND new.user_id = %s AND (old.status <> 'missing' OR new.status = 'duplicate')",
        (user_id,),
    )
    return others


def remove_source(source_id: int, user_id: int) -> list[int]:
    """Forgets a folder with all its search data. Videos that are also in another folder keep
    theirs. Returns the ids of those, to look them over again."""
    with connect() as conn:
        people.lock(conn, user_id)
        conn.execute(
            "DELETE FROM videos WHERE source_id = %s AND status = 'duplicate'", (source_id,)
        )
        conn.execute("UPDATE videos SET status = 'missing' WHERE source_id = %s", (source_id,))
        others = _use_duplicates(conn, user_id, source_id)
        videos = conn.execute("SELECT id FROM videos WHERE source_id = %s", (source_id,)).fetchall()
        conn.execute("DELETE FROM sources WHERE id = %s", (source_id,))
        people.remove_unused(conn, user_id)
    for video in videos:
        delete_files(video["id"])
    return others


def index_video(video_id: int, last_try: bool = False) -> None:
    with connect() as conn:
        video = conn.execute(
            "SELECT v.*, s.kind, s.location FROM videos v JOIN sources s ON s.id = v.source_id"
            " WHERE v.id = %s",
            (video_id,),
        ).fetchone()
        if video is None or video["status"] in ("duplicate", "missing"):
            return
        _set(conn, video_id, status="processing", error=None)
    source = open_source(video["kind"], video["location"])

    def check_file() -> None:
        if source.fingerprint(video["source_key"]) != video["fingerprint"]:
            raise FileChanged(video["source_id"])

    try:
        with source.open_local(video["source_key"]) as path:
            check_file()
            _index(video, path, check_file)
    except Exception as error:
        changed = isinstance(error, FileChanged | FileGone)
        with connect() as conn:
            conn.execute(
                "UPDATE videos SET status = %s, stage = NULL, error = %s"
                " WHERE id = %s AND status = 'processing'",
                (
                    "failed" if last_try and not changed else "waiting",
                    None if changed else str(error)[:500],
                    video_id,
                ),
            )
        if changed:
            raise FileChanged(video["source_id"]) from error
        raise
    finally:
        registry.release_models()


def _index(video: dict, path: Path, check_file: Callable[[], None]) -> None:
    """check_file is called when a step has read the file and before it saves anything, because
    files can be renamed or replaced at any time."""
    wanted = _wanted()
    video_id = video["id"]
    info = media.probe(path)
    with connect() as conn:
        _set(conn, video_id, duration_s=info["duration"])

    # Pictures first: they take minutes, while speech can take much longer.
    cuts: list[media.Cut] = []
    if any(video[key] != wanted[key] for key in ("frames_key", "face_model")):
        cuts = _find_cuts(video_id, path, info["duration"])
    if video["frames_key"] != wanted["frames_key"]:
        _save_frames(video_id, path, info["duration"], cuts, wanted["frames_key"], check_file)
        video["image_model"] = None
    if video["image_model"] != wanted["image_model"]:
        _save_frame_vectors(video_id, wanted["image_model"])
        registry.release_models()
    if video["face_model"] != wanted["face_model"]:
        _save_faces(video, path, info["duration"], cuts, wanted["face_model"], check_file)
        registry.release_models()
        video["look_model"] = None
    if video["look_model"] != wanted["look_model"]:
        _save_looks(video, wanted["look_model"])
        registry.release_models()
    if video["speech_model"] != wanted["speech_model"]:
        _save_speech(video_id, path, info, wanted["speech_model"], check_file)
        registry.release_models()
        video["text_model"] = None
    if video["text_model"] != wanted["text_model"]:
        _save_speech_vectors(video_id, wanted["text_model"])

    with connect() as conn:
        conn.execute(
            "UPDATE videos SET status = 'done', stage = NULL, progress = 1, error = NULL,"
            " indexed_at = now() WHERE id = %s AND status = 'processing'",
            (video_id,),
        )
    log.info("Indexed %s", video["filename"])


def _find_cuts(video_id: int, path: Path, duration: float) -> list[media.Cut]:
    _progress(video_id, "Finding shots", 0)
    cuts = []
    for cut in media.find_cuts(path):
        cuts.append(cut)
        if len(cuts) % 20 == 0 and duration:
            _progress(video_id, "Finding shots", cut.start / duration)
    return cuts


def _save_frames(
    video_id: int,
    path: Path,
    duration: float,
    cuts: list[media.Cut],
    frames_key: str,
    check_file: Callable[[], None],
) -> None:
    cfg = get_config().indexing
    _progress(video_id, "Reading pictures", 0)
    folder = get_settings().thumbs_dir / str(video_id)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    rows = []
    frames = media.sample_frames(
        path, cfg.frame_every_seconds, cfg.same_frame_difference, duration, cuts
    )
    for n, frame in enumerate(frames):
        name = f"{video_id}/{n:06d}.jpg"
        frame.image.save(get_settings().thumbs_dir / name, quality=80)
        rows.append((video_id, frame.start, frame.end, name))
        if n % 50 == 0 and duration:
            _progress(video_id, "Reading pictures", frame.start / duration)
    check_file()
    with connect() as conn:
        _set(conn, video_id, frames_key=frames_key, image_model=None)
        conn.execute("DELETE FROM frames WHERE video_id = %s", (video_id,))
        conn.cursor().executemany(
            "INSERT INTO frames (video_id, start_s, end_s, thumb) VALUES (%s, %s, %s, %s)", rows
        )


def _save_frame_vectors(video_id: int, model: str) -> None:
    """Works from the saved thumbnails, so changing the model does not need the video."""
    _progress(video_id, "Understanding pictures", 0)
    with connect() as conn:
        frames = conn.execute(
            "SELECT id, thumb FROM frames WHERE video_id = %s ORDER BY id", (video_id,)
        ).fetchall()
    embedder = registry.image_embedder()
    rows = []
    for batch in batched(frames, 16):
        images = [Image.open(get_settings().thumbs_dir / f["thumb"]) for f in batch]
        rows += [(f["id"], model, v) for f, v in zip(batch, embedder.embed_images(images))]
        _progress(video_id, "Understanding pictures", len(rows) / len(frames))
    with connect() as conn:
        _set(conn, video_id, image_model=model)
        conn.execute(
            "DELETE FROM frame_vectors WHERE frame_id IN (SELECT id FROM frames WHERE video_id = %s)",
            (video_id,),
        )
        conn.cursor().executemany("INSERT INTO frame_vectors VALUES (%s, %s, %s)", rows)


def _save_faces(
    video: dict,
    path: Path,
    duration: float,
    cuts: list[media.Cut],
    model: str,
    check_file: Callable[[], None],
) -> None:
    _progress(video["id"], "Finding faces", 0)
    # A new folder each time: the old pictures are still shown until the new faces are saved.
    folder = f"{video['id']}/{uuid.uuid4().hex[:8]}"
    everything = get_settings().faces_dir / folder
    everything.mkdir(parents=True)
    seen = []
    try:
        every = get_config().indexing.frame_every_seconds
        for n, (time, found) in enumerate(faces.find_faces(path, every, cuts)):
            for face in found:
                name = f"{folder}/{len(seen):06d}.jpg"
                picture = get_settings().faces_dir / name
                face.person.save(picture, quality=85)
                face.portrait.save(people.portrait_file(picture), quality=85)
                face.person = face.portrait = None  # Thousands of these would fill the memory.
                seen.append((face, name))
            if n % 10 == 0 and duration:
                _progress(video["id"], "Finding faces", time / duration)
        check_file()
        _use_old_version(video)
        with connect() as conn:
            people.remember(conn, video["user_id"], video["id"], _recognizer(), seen)
            _set(conn, video["id"], face_model=model, look_model=None)
    except BaseException:
        # Nobody's face may stay behind, for example when the folder was removed in the meantime.
        shutil.rmtree(everything, ignore_errors=True)
        raise
    for old in everything.parent.iterdir():
        if old != everything:
            shutil.rmtree(old, ignore_errors=True)


def _use_old_version(video: dict) -> None:
    """The faces of the version that this file has replaced say who is who. Then it can go."""
    with connect() as conn:
        people.lock(conn, video["user_id"])
        old = conn.execute(
            "SELECT old.id FROM videos new JOIN videos old ON old.id = new.replaces"
            " WHERE new.id = %s AND old.status = 'missing'",
            (video["id"],),
        ).fetchone()
        if old:
            people.move(conn, old["id"], video["id"], _recognizer())
            conn.execute("DELETE FROM videos WHERE id = %s", (old["id"],))
    if old:
        delete_files(old["id"])


def _save_looks(video: dict, model: str) -> None:
    """What people wear and do. Works from the saved pictures of them, so changing the model does
    not need the video. Also does people in older videos who were only recognised now."""
    _progress(video["id"], "Understanding people", 0)
    with connect() as conn:
        todo = conn.execute(
            "SELECT f.id, f.file FROM faces f JOIN videos v ON v.id = f.video_id"
            " WHERE v.user_id = %s AND f.person_id IS NOT NULL AND NOT EXISTS"
            " (SELECT 1 FROM face_looks l WHERE l.face_id = f.id AND l.model = %s) ORDER BY f.id",
            (video["user_id"], model),
        ).fetchall()
    embedder = registry.image_embedder()
    done = 0
    for batch in batched(todo, 16):
        found = []
        for face in batch:
            try:
                with Image.open(get_settings().faces_dir / face["file"]) as image:
                    found.append((face["id"], image.convert("RGB")))
            except FileNotFoundError:
                continue  # The user made the app forget this person just now.
        if found:
            vectors = embedder.embed_images([image for _, image in found])
            with connect() as conn:
                conn.cursor().executemany(
                    "INSERT INTO face_looks SELECT id, %s, %s FROM faces WHERE id = %s"
                    " ON CONFLICT DO NOTHING",
                    [(model, vector, face_id) for (face_id, _), vector in zip(found, vectors)],
                )
        done += len(batch)
        _progress(video["id"], "Understanding people", done / len(todo))
    with connect() as conn:
        _set(conn, video["id"], look_model=model)
        conn.execute(
            "DELETE FROM face_looks l USING faces f"
            " WHERE f.id = l.face_id AND f.video_id = %s AND l.model <> %s",
            (video["id"], model),
        )


def _save_speech(
    video_id: int, path: Path, info: dict, model: str, check_file: Callable[[], None]
) -> None:
    _progress(video_id, "Listening to speech", 0)
    rows = []
    if info["has_audio"]:
        get_settings().temp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=get_settings().temp_dir) as tmp:
            audio = Path(tmp) / "audio.wav"
            media.extract_audio(path, audio)
            check_file()
            for s in speech.listen(audio):
                rows.append(
                    (video_id, s.start, s.end, s.text, romanize(s.text), search_key(s.text))
                )
                if info["duration"]:
                    _progress(video_id, "Listening to speech", s.end / info["duration"])
    with connect() as conn:
        _set(conn, video_id, speech_model=model, text_model=None)
        conn.execute("DELETE FROM speech_segments WHERE video_id = %s", (video_id,))
        conn.cursor().executemany(
            "INSERT INTO speech_segments (video_id, start_s, end_s, text, roman, search_key)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            rows,
        )


def with_context(texts: list[str]) -> Iterator[str]:
    """Each line together with its neighbours, because one short line says too little."""
    for i in range(len(texts)):
        yield " ".join(texts[max(0, i - 1) : i + 2])


def _save_speech_vectors(video_id: int, model: str) -> None:
    _progress(video_id, "Understanding speech", 0)
    with connect() as conn:
        segments = conn.execute(
            "SELECT id, text, roman FROM speech_segments WHERE video_id = %s ORDER BY start_s, id",
            (video_id,),
        ).fetchall()
    ids = [s["id"] for s in segments]
    original = list(with_context([s["text"] for s in segments]))
    roman = list(with_context([s["roman"] for s in segments]))
    todo = [(i, False, text) for i, text in zip(ids, original)]
    # English lines are already in Roman letters, so they need only one vector.
    todo += [(i, True, r) for i, text, r in zip(ids, original, roman) if r != text]
    # Lines of similar length together waste less work on padding.
    todo.sort(key=lambda t: len(t[2]))
    rows = []
    for batch in batched(todo, 16):
        vectors = registry.text_embedder().embed_texts([text for *_, text in batch])
        rows += [(i, model, is_roman, v) for (i, is_roman, _), v in zip(batch, vectors)]
        _progress(video_id, "Understanding speech", len(rows) / len(todo))
    with connect() as conn:
        _set(conn, video_id, text_model=model)
        conn.execute(
            "DELETE FROM speech_vectors WHERE segment_id IN"
            " (SELECT id FROM speech_segments WHERE video_id = %s)",
            (video_id,),
        )
        conn.cursor().executemany("INSERT INTO speech_vectors VALUES (%s, %s, %s, %s)", rows)


def _set(conn, video_id: int, **values) -> None:
    """Call it first in a transaction. Removing a folder also starts with these rows, and in another
    order the two could wait for each other."""
    # Column names come from this file only, never from the user.
    columns = ", ".join(f"{name} = %s" for name in values)
    conn.execute(f"UPDATE videos SET {columns} WHERE id = %s", (*values.values(), video_id))


def _progress(video_id: int, stage: str, progress: float) -> None:
    with connect() as conn:
        _set(conn, video_id, stage=stage, progress=min(1.0, progress))


def delete_files(video_id: int) -> None:
    shutil.rmtree(get_settings().thumbs_dir / str(video_id), ignore_errors=True)
    shutil.rmtree(get_settings().faces_dir / str(video_id), ignore_errors=True)
    for clip in get_settings().clips_dir.glob(f"{video_id}_*.mp4"):
        clip.unlink()


def remove_leftovers() -> None:
    """Deletes pictures of videos that are not in the library any more, which can stay behind when
    the program is stopped at the wrong moment. Only for when nothing is being indexed."""
    with connect() as conn:
        videos = {str(r["id"]) for r in conn.execute("SELECT id FROM videos")}
        used = {
            str(Path(r["file"]).parent) for r in conn.execute("SELECT DISTINCT file FROM faces")
        }
    faces_dir, thumbs_dir = get_settings().faces_dir, get_settings().thumbs_dir
    for folder in [*thumbs_dir.glob("*/"), *faces_dir.glob("*/")]:
        if folder.name.isdigit() and folder.name not in videos:
            shutil.rmtree(folder, ignore_errors=True)
    for folder in faces_dir.glob("*/*/"):
        if str(folder.relative_to(faces_dir)) not in used:
            shutil.rmtree(folder, ignore_errors=True)
