"""Tells who from what in a search, and finds the videos that belong to a name."""

import pytest

from app import query, search
from app.db import connect, default_user_id
from app.roman import search_key


@pytest.mark.parametrize(
    ("text", "who", "topic"),
    [
        ("hypnotize", "", "hypnotize"),
        ("talking about hypnotize", "", "hypnotize"),
        ("Max Amini is talking about hypnotize", "Max Amini is", "hypnotize"),
        ("give me videos where Max Amini talks about hypnotize", "Max Amini", "hypnotize"),
        ("shots of max amini where there is a talk about ghosts", None, "ghosts"),
        ("Find the part where I talked about communism.", "I", "communism"),
        ("clips where he mentions Hunza", "he", "Hunza"),
        ("shaadi ke baare mein baat kar raha hai", "", "shaadi"),
        ("shots of snowy mountains", "", "snowy mountains"),
        # These only look like a request, or have no topic after it.
        ("where is the money", "", "where is the money"),
        ("show me the money", "", "show me the money"),
        ("parts of the body", "", "parts of the body"),
        ("what are they talking about", "", "what are they talking about"),
        ("Kennedy speech about secrets", "", "Kennedy speech about secrets"),
    ],
)
def test_split(text, who, topic):
    got_who, got_topic = query.split(text)
    assert got_topic == topic
    assert who is None or got_who == who


def test_a_picture_search_is_not_split():
    text = "two men discussing at a table"
    assert query.split(text, spoken=False) == ("", text)


def add_video(filename: str, *lines: str) -> int:
    with connect() as conn:
        user = default_user_id(conn)
        source = conn.execute(
            "INSERT INTO sources (user_id, kind, location) VALUES (%s, 'local_folder', '/x')"
            " ON CONFLICT (user_id, kind, location) DO UPDATE SET kind = 'local_folder'"
            " RETURNING id",
            (user,),
        ).fetchone()["id"]
        video = conn.execute(
            "INSERT INTO videos (user_id, source_id, source_key, filename, size_bytes, fingerprint,"
            " duration_s, status) VALUES (%s, %s, %s, %s, 1, %s, 600, 'done') RETURNING id",
            (user, source, filename, filename.split("/")[-1], filename),
        ).fetchone()["id"]
        for n, line in enumerate(lines):
            conn.execute(
                "INSERT INTO speech_segments (video_id, start_s, end_s, text, roman, search_key)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (video, n * 60, n * 60 + 5, line, line, search_key(line)),
            )
    return video


def understand(text: str) -> query.Query:
    with connect() as conn:
        return query.understand(conn, default_user_id(conn), text)


def test_name_in_the_file_name():
    amini = add_video("Best-Max-Amini-Comedy_720p.mp4", "so Max Amini is here", "the best comedy")
    other = add_video("VID_001.mp4", "nothing")
    for text in ("max amini talking about ghosts", "max amini ghosts", "ghosts with Max Amini"):
        found = understand(text)
        assert found.topic == "ghosts"
        assert found.factor(amini) == 1
        assert found.factor(other) == query.UNRELATED
        assert found.why(amini).lower() == "max amini: in the file name, said 1 time"
        assert found.why(other).endswith("not in this video")


def test_name_in_the_folder_name():
    video = add_video("Mooroo/VID_002.mp4", "nothing")
    assert understand("mooroo talking about zombies").factor(video) == 1


def test_name_only_said_in_the_video():
    often = add_video("VID_001.mp4", *["and then Vijay came"] * 5)
    once = add_video("VID_002.mp4", "I know Vijay", *["nothing"] * 4)
    never = add_video("VID_003.mp4", "nothing")
    found = understand("Vijay talking about cameras")
    assert found.topic == "cameras"
    assert found.factor(often) > 0.9
    assert 0.6 > found.factor(once) > found.factor(never)
    assert found.why(often) == "Vijay: said 5 times"


def test_ordinary_words_are_not_names():
    add_video("Best stories to fall asleep.mp4", *["he told the police his best stories"] * 5)
    assert understand("best stories").topic == "best stories"
    assert understand("how to fall asleep").topic == "how to fall asleep"
    found = understand("police talking about cameras")
    assert (found.topic, found.videos) == ("cameras", {})
    assert "police" in found.note


def test_ordinary_words_in_other_forms_are_not_names():
    add_video("VID_001.mp4", *["then the doctors came"] * 5)
    assert understand("doctor talking about medicine").videos == {}


def test_short_names_do_not_match_longer_words():
    add_video("VID_001.mp4", *["khana kha lo"] * 5)
    assert understand("Khan talking about cricket").videos == {}


@pytest.mark.parametrize("text", ["Max Amini", "Max Amini videos", "shots of Max Amini"])
def test_a_name_alone_is_the_topic(text):
    add_video("Max-Amini.mp4", "so Max Amini is here")
    found = understand(text)
    assert (found.topic, found.videos, found.note) == ("Max Amini", {}, None)


def test_name_with_s_and_name_after_the_topic():
    video = add_video("Max-Amini.mp4", "so Max Amini is here")
    for text in ("Max Amini's ghosts", "ghosts ke baare mein Max Amini kya bolta hai"):
        found = understand(text)
        assert found.topic == "ghosts"
        assert found.factor(video) == 1


def test_note_names_the_part_that_was_not_found():
    add_video("Shahrukh-Khan.mp4", "nothing")
    found = understand("Salman Khan talking about cricket")
    assert found.note == "“Salman” fits no name in your videos, only “Khan” does."


@pytest.mark.parametrize("who", ["I", "he", "a man", "ek aadmi"])
def test_no_note_when_nobody_is_named(who):
    add_video("VID_001.mp4", "nothing")
    found = understand(f"the part where {who} talked about communism")
    assert (found.topic, found.videos, found.note) == ("communism", {}, None)


def test_empty_library():
    assert understand("max amini talking about ghosts").topic == "ghosts"


def test_a_name_lowers_other_videos_but_never_removes_them():
    query_ = query.Query("ghosts", {1: query.Related(1, "a"), 2: query.Related(0, "b")})
    with connect() as conn:
        factor = search.said_factor(query_, search.OnScreen(conn, query_))
    assert factor(search.Hit(1, 0, 5, 0)) == 1
    assert factor(search.Hit(2, 0, 5, 0)) == query.UNRELATED


def test_a_name_leaves_room_for_perfect_shots_in_other_videos():
    named = [search.Hit(1, i * 60, i * 60 + 5, 0.5) for i in range(100)]
    perfect = search.Hit(2, 0, 5, 0.9)

    def factor(hit):
        return 1.0 if hit.video_id == 1 else query.UNRELATED

    picked = search.best([*named, perfect], factor, 30)
    assert len(picked) == 30
    assert perfect in picked
    # The name still matters: the rest of the places prefer its videos.
    weak = [search.Hit(2, i * 60, i * 60 + 5, 0.6) for i in range(100)]
    assert sum(h.video_id == 1 for h in search.best(named + weak, factor, 30)) == 15
