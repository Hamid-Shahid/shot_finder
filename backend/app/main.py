"""The API used by the web page."""

import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import db, indexer, jobs, media, people, search
from .config import get_settings
from .db import connect
from .models import registry
from .sources import open_source

CLIP_SECONDS = 30
MAX_SAVED_CLIPS = 200
GONE = "This person is gone. The video was probably read again just now."
_clip_lock = threading.Lock()


def _warm_up() -> None:
    """Load the search models now, so the first search is not slow."""
    registry.search_reader()  # Looks up where Google's server is.
    registry.text_embedder().embed_query("warm up")
    registry.image_embedder().embed_query("warm up")
    registry.match_checker().check("warm up", ["warm up"])


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield
    jobs.close()
    db.close()


app = FastAPI(title="ShotFinder", lifespan=lifespan)
# There is no login yet, so only this computer may use the API.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


def current_user() -> int:
    """Every query goes through this, so real logins can be added in one place."""
    with connect() as conn:
        return db.default_user_id(conn)


class NewSource(BaseModel):
    folder: str


class PersonName(BaseModel):
    name: str = Field(max_length=80)


def _owned(conn, table: str, row_id: int, user_id: int) -> dict:
    row = conn.execute(
        f"SELECT * FROM {table} WHERE id = %s AND user_id = %s", (row_id, user_id)
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Not found")
    return row


@app.get("/api/library")
def library(user_id: int = Depends(current_user)) -> dict:
    with connect() as conn:
        sources = conn.execute(
            "SELECT id, kind, location FROM sources WHERE user_id = %s ORDER BY id", (user_id,)
        ).fetchall()
        videos = conn.execute(
            "SELECT id, source_id, filename, size_bytes, duration_s, status, stage, progress, error"
            " FROM videos v WHERE user_id = %s AND NOT EXISTS"  # Not the old version of a file.
            " (SELECT 1 FROM videos new WHERE new.replaces = v.id) ORDER BY filename",
            (user_id,),
        ).fetchall()
    return {"sources": sources, "videos": videos}


@app.post("/api/sources", status_code=201)
def add_source(new: NewSource, user_id: int = Depends(current_user)) -> dict:
    folder = Path(new.folder.strip()).expanduser()
    try:
        exists = folder.is_absolute() and folder.is_dir()
    except (OSError, ValueError):  # A name that is too long, or has impossible letters.
        exists = False
    if not exists:
        raise HTTPException(400, "That folder does not exist. Use the full path.")
    with connect() as conn:
        source = conn.execute(
            "INSERT INTO sources (user_id, kind, location) VALUES (%s, 'local_folder', %s)"
            " ON CONFLICT (user_id, kind, location) DO UPDATE SET location = EXCLUDED.location"
            " RETURNING id",
            (user_id, str(folder.resolve())),
        ).fetchone()
    jobs.add_scan(source["id"])
    return source


@app.post("/api/sources/{source_id}/scan", status_code=202)
def rescan(source_id: int, user_id: int = Depends(current_user)) -> dict:
    with connect() as conn:
        _owned(conn, "sources", source_id, user_id)
    jobs.add_scan(source_id)
    return {"ok": True}


@app.delete("/api/sources/{source_id}")
def remove_source(source_id: int, user_id: int = Depends(current_user)) -> dict:
    """Forgets the folder and its search data. The videos themselves are not touched."""
    with connect() as conn:
        _owned(conn, "sources", source_id, user_id)
    for video_id in indexer.remove_source(source_id, user_id):
        jobs.add_index(video_id)
    return {"ok": True}


@app.post("/api/videos/{video_id}/index", status_code=202)
def index_again(video_id: int, user_id: int = Depends(current_user)) -> dict:
    """Retry a failed video, or apply a model change from config.yaml."""
    with connect() as conn:
        _owned(conn, "videos", video_id, user_id)
        conn.execute(
            "UPDATE videos SET status = 'waiting', error = NULL WHERE id = %s"
            " AND status IN ('failed', 'done')",
            (video_id,),
        )
    jobs.add_index(video_id)
    return {"ok": True}


@app.get("/api/people")
def all_people(user_id: int = Depends(current_user)) -> list[dict]:
    with connect() as conn:
        return people.list_people(conn, user_id)


@app.get("/api/people/naming")
def naming(user_id: int = Depends(current_user)) -> dict[str, int]:
    """How many of the main people have a name, or were skipped."""
    with connect() as conn:
        main = people.main_people(conn, user_id)
    return {"people": len(main), "done": len(main) - sum(main.values())}


@app.patch("/api/people/{person_id}")
def name_person(
    person_id: int, new: PersonName, user_id: int = Depends(current_user)
) -> dict[str, int]:
    """Two people with the same name become one."""
    with connect() as conn:
        found = people.rename(conn, user_id, person_id, new.name)
    if found is None:
        raise HTTPException(404, GONE)
    return {"id": found}


@app.post("/api/people/{person_id}/skip")
def skip_person(person_id: int, user_id: int = Depends(current_user)) -> dict:
    """Do not ask who this is, until they matter in a new video."""
    with connect() as conn:
        if not people.skip(conn, user_id, person_id):
            raise HTTPException(404, GONE)
    return {"ok": True}


@app.post("/api/people/{person_id}/is/{other_id}")
def is_same(person_id: int, other_id: int, user_id: int = Depends(current_user)) -> dict:
    """The user says that these two are one person."""
    with connect() as conn:
        if not people.say_same(conn, user_id, person_id, other_id):
            raise HTTPException(404, GONE)
    return {"ok": True}


@app.post("/api/people/{person_id}/is-not/{other_id}")
def is_not(person_id: int, other_id: int, user_id: int = Depends(current_user)) -> dict:
    """The user says that these are two people."""
    with connect() as conn:
        if not people.say_different(conn, user_id, person_id, other_id):
            raise HTTPException(404, GONE)
    return {"ok": True}


@app.delete("/api/people/{person_id}")
def forget_person(person_id: int, user_id: int = Depends(current_user)) -> dict:
    """Deletes everything saved about this face. The videos themselves are not touched."""
    if not people.forget(user_id, person_id):
        raise HTTPException(404, "Not found")
    return {"ok": True}


@app.get("/api/faces/{face_id}")
def face(face_id: int, user_id: int = Depends(current_user)) -> FileResponse:
    with connect() as conn:
        row = conn.execute(
            "SELECT f.file FROM faces f JOIN videos v ON v.id = f.video_id"
            " WHERE f.id = %s AND v.user_id = %s",
            (face_id, user_id),
        ).fetchone()
    path = people.portrait_file(get_settings().faces_dir / row["file"]) if row else None
    if path is None or not path.is_file():
        raise HTTPException(404, "Not found")
    # Not saved by the browser for long, so a forgotten face is really gone.
    return FileResponse(path, headers={"Cache-Control": "private, max-age=600"})


@app.get("/api/search")
def run_search(
    said: str = Query("", max_length=300),
    shown: str = Query("", max_length=300),
    limit: int = Query(search.RATED, ge=1, le=100),
    user_id: int = Depends(current_user),
) -> dict:
    if not said.strip() and not shown.strip():
        raise HTTPException(400, "Type something to search for")
    return search.search(user_id, said, shown, limit)


@app.get("/api/frames/{frame_id}")
def frame(frame_id: int, user_id: int = Depends(current_user)) -> FileResponse:
    with connect() as conn:
        row = conn.execute(
            "SELECT f.thumb FROM frames f JOIN videos v ON v.id = f.video_id"
            " WHERE f.id = %s AND v.user_id = %s",
            (frame_id, user_id),
        ).fetchone()
    path = get_settings().thumbs_dir / row["thumb"] if row else None
    if path is None or not path.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})


@app.get("/api/videos/{video_id}/clip")
def clip(
    video_id: int, start: float = Query(ge=0), user_id: int = Depends(current_user)
) -> FileResponse:
    """A short copy that any browser can play. Made when first asked for, then reused."""
    with connect() as conn:
        video = _owned(conn, "videos", video_id, user_id)
        source = _owned(conn, "sources", video["source_id"], user_id)
    if video["duration_s"]:
        start = min(start, max(0.0, video["duration_s"] - 1))
    out = get_settings().clips_dir / f"{video_id}_{round(start * 10)}.mp4"
    with _clip_lock:
        if not out.is_file():
            try:
                files = open_source(source["kind"], source["location"])
                if files.fingerprint(video["source_key"]) != video["fingerprint"]:
                    jobs.add_scan(source["id"])  # Another video has this name now.
                    raise HTTPException(
                        410, "The video file has changed. Please search again soon."
                    )
                with files.open_local(video["source_key"]) as path:
                    media.make_clip(path, start, CLIP_SECONDS, out)
            except FileNotFoundError:
                raise HTTPException(410, "The original video is not available right now") from None
            _remove_old_clips()
    return FileResponse(out, media_type="video/mp4")


def _remove_old_clips() -> None:
    clips = sorted(get_settings().clips_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    for old in clips[:-MAX_SAVED_CLIPS]:
        old.unlink(missing_ok=True)
