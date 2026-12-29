import os
import shutil

import pytest

from app import indexer, media, search
from app.config import get_config, get_settings
from app.db import connect, default_user_id
from app.sources.local_folder import LocalFolder

from .conftest import FakeSpeech


def add_source(folder) -> int:
    with connect() as conn:
        return conn.execute(
            "INSERT INTO sources (user_id, kind, location) VALUES (%s, 'local_folder', %s)"
            " RETURNING id",
            (default_user_id(conn), str(folder)),
        ).fetchone()["id"]


def rows(sql, *args):
    with connect() as conn:
        return conn.execute(sql, args).fetchall()


def user() -> int:
    with connect() as conn:
        return default_user_id(conn)


def find(**query) -> list[dict]:
    return search.search(user(), **query)["results"]


def index(folder) -> int:
    (video_id,) = indexer.scan_source(add_source(folder))
    indexer.index_video(video_id)
    return video_id


def test_scan_twice_adds_nothing(library):
    source = add_source(library)
    assert indexer.scan_source(source) == indexer.scan_source(source)
    assert len(rows("SELECT * FROM videos")) == 1


def test_scan_notices_copies_missing_and_replaced_files(library):
    source = add_source(library)
    shutil.copy(library / "VID_001.mp4", library / "copy.mp4")
    (library / "notes.txt").write_text("not a video")
    indexer.scan_source(source)
    assert sorted(r["status"] for r in rows("SELECT status FROM videos")) == [
        "duplicate",
        "waiting",
    ]

    (library / "copy.mp4").unlink()
    indexer.scan_source(source)
    assert rows("SELECT status FROM videos WHERE filename = 'copy.mp4'")[0]["status"] == "missing"

    before = rows("SELECT id FROM videos WHERE filename = 'VID_001.mp4'")[0]["id"]
    with (library / "VID_001.mp4").open("ab") as f:
        f.write(b"changed")
    indexer.scan_source(source)
    assert rows("SELECT id FROM videos WHERE filename = 'VID_001.mp4'")[0]["id"] != before


def test_index_then_search_each_way(library):
    video_id = index(library)
    video = rows("SELECT * FROM videos WHERE id = %s", video_id)[0]
    assert video["status"] == "done"
    assert video["duration_s"] == pytest.approx(20, abs=0.2)

    # Same-looking frames are kept once: one red, one blue.
    frames = rows("SELECT * FROM frames ORDER BY start_s")
    assert [round(f["start_s"]) for f in frames] == [0, 10]

    said = find(said="bitcoin")
    assert said[0]["start"] == 0
    assert said[0]["said"] == "talking about bitcoin nothing here"  # with the words after it
    shown = find(shown="blue")
    assert shown[0]["start"] == pytest.approx(10, abs=0.2)
    assert shown[0]["said"] == "nothing here hunza mountain"

    # The words are at 14s, while blue is on screen.
    assert find(said="mountain", shown="blue")[0]["said"] == "hunza mountain"
    assert find(said="Hunza")[0]["start"] == 14


def test_hindi_lines_are_searchable_in_both_scripts(library):
    index(library)
    counts = rows(
        "SELECT s.text, count(*) AS n FROM speech_segments s JOIN speech_vectors v"
        " ON v.segment_id = s.id GROUP BY s.id ORDER BY s.start_s"
    )
    # The first two lines have only English around them. The last two touch a Hindi word.
    assert [c["n"] for c in counts] == [1, 1, 2, 2]


def test_both_needs_the_same_time():
    said = [search.Hit(1, 0, 3, 0.9)]
    assert search.join_both(said, [search.Hit(1, 60, 65, 0.5, frame_id=1)]) == []
    assert search.join_both(said, [search.Hit(2, 0, 5, 0.5, frame_id=2)]) == []
    assert len(search.join_both(said, [search.Hit(1, 5, 9, 0.5, frame_id=3)])) == 1


def test_right_shots_rate_high_and_wrong_ones_low(library):
    index(library)
    for query, right in (({"said": "bitcoin"}, 0), ({"shown": "blue"}, 10)):
        best, *others = find(**query)
        assert best["start"] == pytest.approx(right, abs=0.2)
        assert best["match"] >= 80
        assert all(o["match"] <= 20 for o in others)
    # Nobody talks about police, and it is not in the picture. Weak shots are still listed.
    assert all(r["match"] <= 20 for r in find(said="police") + find(shown="police"))


def test_both_rates_as_the_weaker_of_the_two(library):
    index(library)
    (right,) = find(said="mountain", shown="blue")[:1]
    assert right["match"] == min(right["said_match"], right["shown_match"]) >= 80
    (wrong,) = find(said="bitcoin", shown="mountain")[:1]
    assert wrong["said_match"] >= 80
    assert wrong["match"] == wrong["shown_match"] <= 20


def test_only_punctuation_finds_nothing(library):
    index(library)
    assert find(said="...?") == find(said="?", shown="!") == []
    assert find(said="?", shown="blue") == find(shown="blue")


def test_limit_returns_the_best(library):
    index(library)
    everything = find(said="bitcoin")
    assert [r["match"] for r in everything] == sorted(
        (r["match"] for r in everything), reverse=True
    )
    assert find(said="bitcoin", limit=1) == everything[:1]


def test_other_users_see_nothing(library):
    index(library)
    assert search.search(user() + 1, said="bitcoin")["results"] == []
    assert search.search(user() + 1, shown="blue")["results"] == []


def test_index_again_repeats_no_work(library):
    video_id = index(library)
    indexer.index_video(video_id)
    assert FakeSpeech.calls == 1
    assert len(rows("SELECT * FROM speech_segments")) == 4


def test_changed_search_model_does_not_need_the_video(library, monkeypatch):
    video_id = index(library)
    monkeypatch.setattr(get_config().text_search, "model", "new-model")
    monkeypatch.setattr(get_config().image_search, "model", "new-model")
    monkeypatch.setattr(media, "sample_frames", lambda *a: pytest.fail("read the video again"))
    indexer.index_video(video_id)
    assert FakeSpeech.calls == 1
    models = rows("SELECT DISTINCT model FROM speech_vectors UNION SELECT model FROM frame_vectors")
    assert sorted(m["model"] for m in models) == ["bge_m3:new-model", "siglip2:new-model"]


def test_rescan_picks_up_a_model_change(library, monkeypatch):
    video_id = index(library)
    source = rows("SELECT id FROM sources")[0]["id"]
    assert indexer.scan_source(source) == []
    monkeypatch.setattr(get_config().text_search, "model", "new-model")
    assert indexer.scan_source(source) == [video_id]


def test_broken_file_is_reported(library):
    (library / "VID_001.mp4").write_bytes(b"this is not a video" * 1000)
    (video_id,) = indexer.scan_source(add_source(library))
    with pytest.raises(RuntimeError):
        indexer.index_video(video_id, last_try=True)
    video = rows("SELECT * FROM videos")[0]
    assert video["status"] == "failed"
    assert video["error"]


def test_folder_cannot_be_escaped(library):
    (library.parent / "secret.mp4").write_bytes(b"x")
    with pytest.raises(PermissionError), LocalFolder(str(library)).open_local("../secret.mp4"):
        pass


def test_originals_are_not_changed(library):
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in library.iterdir()}
    index(library)
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in library.iterdir()} == before
    assert list(get_settings().thumbs_dir.rglob("*.jpg"))


def test_ffmpeg_gets_no_keyboard():
    """FFmpeg reading the terminal used to freeze the whole API while making a clip."""
    keyboard, typed = os.pipe()
    os.write(typed, b"typed")
    os.close(typed)
    real = os.dup(0)
    os.dup2(keyboard, 0)
    try:
        assert media._run(["cat"]) == ""
    finally:
        os.dup2(real, 0)
        os.close(real)
        os.close(keyboard)
