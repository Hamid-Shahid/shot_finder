"""Scans sources and indexes videos.

Each stage saves its result and the model that made it. If a job is interrupted or a
model is changed in config.yaml, only the missing stages run again.
"""

import logging
import shutil
import tempfile
from collections.abc import Iterator
from itertools import batched
from pathlib import Path

from PIL import Image

from . import media, speech
from .config import get_config, get_settings
from .db import connect
from .models import registry
from .roman import romanize, search_key
from .sources import open_source

log = logging.getLogger(__name__)


def _wanted() -> dict[str, str]:
    """What a finished video should have been made with, according to config.yaml."""
    cfg = get_config()
    return {
        "frames_key": f"{cfg.indexing.frame_every_seconds}/{cfg.indexing.same_frame_difference}",
        "image_model": f"{cfg.image_search.provider}:{cfg.image_search.model}",
        "speech_model": " ".join(
            f"{m.provider}:{m.model}"
            for m in (cfg.hindi_speech, cfg.english_speech, cfg.language_detector)
        )
        + f" v{speech.VERSION}",
        "text_model": f"{cfg.text_search.provider}:{cfg.text_search.model}",
    }


def scan_source(source_id: int) -> list[int]:
    """Update the video list from the source. Returns the ids of videos that need indexing."""
    with connect() as conn:
        source = conn.execute("SELECT * FROM sources WHERE id = %s", (source_id,)).fetchone()
    files = list(open_source(source["kind"], source["location"]).list_files())
    with connect() as conn:
        known = {
            r["source_key"]: r
            for r in conn.execute("SELECT * FROM videos WHERE source_id = %s", (source_id,))
        }
        for file in files:
            old = known.pop(file.key, None)
            if old and old["fingerprint"] == file.fingerprint:
                if old["status"] == "missing":
                    _set(conn, old["id"], status="waiting", error=None)
                continue
            if old:
                # The file was replaced by a different one, so its old index is wrong.
                conn.execute("DELETE FROM videos WHERE id = %s", (old["id"],))
                delete_files(old["id"])
            twin = conn.execute(
                "SELECT 1 FROM videos WHERE user_id = %s AND fingerprint = %s"
                " AND status NOT IN ('duplicate', 'missing')",
                (source["user_id"], file.fingerprint),
            ).fetchone()
            conn.execute(
                "INSERT INTO videos (user_id, source_id, source_key, filename, size_bytes,"
                " fingerprint, status) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    source["user_id"],
                    source_id,
                    file.key,
                    file.filename,
                    file.size_bytes,
                    file.fingerprint,
                    "duplicate" if twin else "waiting",
                ),
            )
        for gone in known.values():
            _set(conn, gone["id"], status="missing", stage=None)
        # Finished videos go back on the list when a model or setting has changed since.
        conn.execute(
            "UPDATE videos SET status = 'waiting' WHERE source_id = %(source)s AND status = 'done'"
            " AND (frames_key, image_model, speech_model, text_model) IS DISTINCT FROM"
            " (%(frames_key)s, %(image_model)s, %(speech_model)s, %(text_model)s)",
            {"source": source_id, **_wanted()},
        )
        return [
            r["id"]
            for r in conn.execute(
                "SELECT id FROM videos WHERE source_id = %s AND status = 'waiting' ORDER BY id",
                (source_id,),
            )
        ]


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
    try:
        with open_source(video["kind"], video["location"]).open_local(video["source_key"]) as path:
            _index(video, path)
    except Exception as error:
        with connect() as conn:
            _set(
                conn,
                video_id,
                status="failed" if last_try else "waiting",
                stage=None,
                error=str(error)[:500],
            )
        raise
    finally:
        registry.release_models()


def _index(video: dict, path: Path) -> None:
    wanted = _wanted()
    video_id = video["id"]
    info = media.probe(path)
    with connect() as conn:
        _set(conn, video_id, duration_s=info["duration"])

    # Pictures first: they take minutes, while speech can take much longer.
    if video["frames_key"] != wanted["frames_key"]:
        _save_frames(video_id, path, info["duration"], wanted["frames_key"])
        video["image_model"] = None
    if video["image_model"] != wanted["image_model"]:
        _save_frame_vectors(video_id, wanted["image_model"])
        registry.release_models()
    if video["speech_model"] != wanted["speech_model"]:
        _save_speech(video_id, path, info, wanted["speech_model"])
        registry.release_models()
        video["text_model"] = None
    if video["text_model"] != wanted["text_model"]:
        _save_speech_vectors(video_id, wanted["text_model"])

    with connect() as conn:
        conn.execute(
            "UPDATE videos SET status = 'done', stage = NULL, progress = 1, error = NULL,"
            " indexed_at = now() WHERE id = %s",
            (video_id,),
        )
    log.info("Indexed %s", video["filename"])


def _save_frames(video_id: int, path: Path, duration: float, frames_key: str) -> None:
    cfg = get_config().indexing
    _progress(video_id, "Reading pictures", 0)
    folder = get_settings().thumbs_dir / str(video_id)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    rows = []
    frames = media.sample_frames(path, cfg.frame_every_seconds, cfg.same_frame_difference, duration)
    for n, frame in enumerate(frames):
        name = f"{video_id}/{n:06d}.jpg"
        frame.image.save(get_settings().thumbs_dir / name, quality=80)
        rows.append((video_id, frame.start, frame.end, name))
        if n % 50 == 0 and duration:
            _progress(video_id, "Reading pictures", frame.start / duration)
    with connect() as conn:
        conn.execute("DELETE FROM frames WHERE video_id = %s", (video_id,))
        conn.cursor().executemany(
            "INSERT INTO frames (video_id, start_s, end_s, thumb) VALUES (%s, %s, %s, %s)", rows
        )
        _set(conn, video_id, frames_key=frames_key, image_model=None)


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
        conn.execute(
            "DELETE FROM frame_vectors WHERE frame_id IN (SELECT id FROM frames WHERE video_id = %s)",
            (video_id,),
        )
        conn.cursor().executemany("INSERT INTO frame_vectors VALUES (%s, %s, %s)", rows)
        _set(conn, video_id, image_model=model)


def _save_speech(video_id: int, path: Path, info: dict, model: str) -> None:
    _progress(video_id, "Listening to speech", 0)
    rows = []
    if info["has_audio"]:
        get_settings().temp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=get_settings().temp_dir) as tmp:
            audio = Path(tmp) / "audio.wav"
            media.extract_audio(path, audio)
            for s in speech.listen(audio):
                rows.append(
                    (video_id, s.start, s.end, s.text, romanize(s.text), search_key(s.text))
                )
                if info["duration"]:
                    _progress(video_id, "Listening to speech", s.end / info["duration"])
    with connect() as conn:
        conn.execute("DELETE FROM speech_segments WHERE video_id = %s", (video_id,))
        conn.cursor().executemany(
            "INSERT INTO speech_segments (video_id, start_s, end_s, text, roman, search_key)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            rows,
        )
        _set(conn, video_id, speech_model=model, text_model=None)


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
        conn.execute(
            "DELETE FROM speech_vectors WHERE segment_id IN"
            " (SELECT id FROM speech_segments WHERE video_id = %s)",
            (video_id,),
        )
        conn.cursor().executemany("INSERT INTO speech_vectors VALUES (%s, %s, %s, %s)", rows)
        _set(conn, video_id, text_model=model)


def _set(conn, video_id: int, **values) -> None:
    # Column names come from this file only, never from the user.
    columns = ", ".join(f"{name} = %s" for name in values)
    conn.execute(f"UPDATE videos SET {columns} WHERE id = %s", (*values.values(), video_id))


def _progress(video_id: int, stage: str, progress: float) -> None:
    with connect() as conn:
        _set(conn, video_id, stage=stage, progress=min(1.0, progress))


def delete_files(video_id: int) -> None:
    shutil.rmtree(get_settings().thumbs_dir / str(video_id), ignore_errors=True)
    for clip in get_settings().clips_dir.glob(f"{video_id}_*.mp4"):
        clip.unlink()
