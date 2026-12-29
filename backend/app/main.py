"""The API used by the web page."""

import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import db, indexer, jobs, media, search
from .config import get_settings
from .db import connect
from .models import registry
from .sources import open_source

CLIP_SECONDS = 30
MAX_SAVED_CLIPS = 200
_clip_lock = threading.Lock()


def _warm_up() -> None:
    """Load the search models now, so the first search is not slow."""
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
            " FROM videos WHERE user_id = %s ORDER BY filename",
            (user_id,),
        ).fetchall()
    return {"sources": sources, "videos": videos}


@app.post("/api/sources", status_code=201)
def add_source(new: NewSource, user_id: int = Depends(current_user)) -> dict:
    folder = Path(new.folder.strip()).expanduser()
    if not folder.is_absolute() or not folder.is_dir():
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
        videos = conn.execute("SELECT id FROM videos WHERE source_id = %s", (source_id,)).fetchall()
        conn.execute("DELETE FROM sources WHERE id = %s", (source_id,))
    for video in videos:
        indexer.delete_files(video["id"])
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
