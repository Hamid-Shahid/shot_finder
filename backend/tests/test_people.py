import shutil
import subprocess

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from app import faces, indexer, media, people, search, worker
from app.config import get_config, get_settings
from app.db import connect, default_user_id
from app.faces import sharpness  # The real one: the tests use a fixed number.
from app.main import app
from app.models import registry
from app.models.base import Face, overlap
from app.query import read_search

from .test_indexing import add_source, find, index, rows, user

MODEL = "a model"


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def often(monkeypatch):
    """A picture every 2 seconds, so the 20 seconds of the test video are enough to know people."""
    monkeypatch.setattr(get_config().indexing, "frame_every_seconds", 2)


@pytest.fixture
def known(library, often) -> dict[str, int]:
    """The test video, with Anna in the red half (0-10 s) and Abdullah in the blue half."""
    index(library)
    by_time = rows("SELECT DISTINCT ON (person_id) person_id, time_s FROM faces ORDER BY 1, 2")
    anna, abdullah = (r["person_id"] for r in sorted(by_time, key=lambda r: r["time_s"]))
    with connect() as conn:
        people.rename(conn, user(), anna, "Anna Malik")
        people.rename(conn, user(), abdullah, "Abdullah")
    return {"anna": anna, "abdullah": abdullah}


def face(vector, time, clear=0.3, left=0.1) -> faces.Seen:
    vector = np.asarray(vector, dtype=np.float32)
    box = (left, 0.1, 0.1, 0.2)
    return faces.Seen(time, box, clear, vector / np.linalg.norm(vector), None, None)


def video(name: str) -> int:
    with connect() as conn:
        source = conn.execute(
            "INSERT INTO sources (user_id, kind, location) VALUES (%s, 'local_folder', '/x')"
            " ON CONFLICT (user_id, kind, location) DO UPDATE SET location = '/x' RETURNING id",
            (default_user_id(conn),),
        ).fetchone()["id"]
        return conn.execute(
            "INSERT INTO videos (user_id, source_id, source_key, filename, size_bytes, fingerprint)"
            " VALUES (%s, %s, %s, %s, 1, %s) RETURNING id",
            (default_user_id(conn), source, name, name, name),
        ).fetchone()["id"]


def remember(video_id: int, seen: list[faces.Seen], model: str = MODEL) -> list[int | None]:
    """Who each face is, in the same order."""
    with connect() as conn:
        files = [(s, f"{video_id}/{i}.jpg") for i, s in enumerate(seen)]
        people.remember(conn, user(), video_id, model, files)
    return who(video_id)


def who(video_id: int) -> list[int | None]:
    return [
        r["person_id"]
        for r in rows("SELECT person_id FROM faces WHERE video_id = %s ORDER BY id", video_id)
    ]


# Somebody from the front, from the side, and somebody else.
FRONT, SIDE, OTHER = [1, 0, 0, 0], [0.3, 1, 0, 0], [0, 0, 1, 0]


def test_join_alike_uses_the_average_and_a_limit():
    vectors = np.array([[1, 0], [0.95, 0.31], [0, 1], [0.1, 0.99]], dtype=np.float32)
    groups = people.join_alike(vectors, 0.5)
    assert sorted(sorted(g) for g in groups) == [[0, 1], [2, 3]]
    assert len(people.join_alike(vectors, 0.999)) == 4
    assert people.join_alike(np.zeros((0, 4)), 0.5) == []


@pytest.mark.parametrize("alike", [0.4, 0.7, 0.9])
def test_two_faces_in_the_same_pictures_are_two_people(alike):
    twin = [alike, np.sqrt(1 - alike**2), 0, 0]
    vectors = np.array([FRONT] * 10 + [twin] * 10, dtype=np.float32)
    times = [5 * i for i in range(10)]
    both = [list(range(10)), list(range(10, 20))]
    assert sorted(people.group_faces(vectors, times + times)) == both
    # Never together in a picture: the same person from two sides.
    if alike > get_config().faces.same_person:
        assert len(people.group_faces(vectors, times + [t + 100 for t in times])) == 1


def test_nearly_equal_faces_do_not_run_forever():
    """The same photo again and again. Rounding can make A closest to B, B to C and C to A."""
    rng = np.random.default_rng(0)
    for size in (3, 4, 30, 60):
        for noise in (1e-7, 1e-6, 1e-5, 1e-4):
            kinds = rng.normal(size=(1, 512)) + noise * rng.normal(size=(4, 512))
            vectors = kinds[rng.integers(4, size=size)].astype(np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            assert len(people.join_alike(vectors, 0.5)) == 1


def test_same_person_is_found_in_two_videos():
    one, two = video("one.mp4"), video("two.mp4")
    first = remember(one, [face(FRONT, t) for t in (0, 5, 10)])
    second = remember(two, [face(FRONT, 0), face(OTHER, 5), face(OTHER, 10), face(OTHER, 15)])
    assert len(set(first)) == 1
    assert second[0] == first[0]
    assert second[1] == second[2] == second[3] != first[0]


def test_a_face_seen_too_little_stays_nameless_until_known_from_a_later_video():
    one, two = video("one.mp4"), video("two.mp4")
    assert remember(one, [face(FRONT, 0), face(FRONT, 5)]) == [None, None]
    (person,) = set(remember(two, [face(FRONT, t) for t in (0, 5, 10)]))
    assert who(one) == [person, person]


def test_unclear_faces_join_but_never_make_a_person():
    one = video("one.mp4")
    assert remember(one, [face(FRONT, t, clear=0.05) for t in range(6)]) == [None] * 6
    seen = [face(FRONT, t) for t in (0, 5, 10)] + [face([1, 0.8, 0, 0], 15, clear=0.05)]
    assert len(set(remember(one, seen))) == 1


def test_an_unclear_face_in_another_video_must_be_more_alike():
    one, two, three = video("one.mp4"), video("two.mp4"), video("three.mp4")
    bit_alike = face([0.5, np.sqrt(0.75), 0, 0], 40, clear=0.05)
    assert remember(one, [bit_alike]) == [None]
    him, *_ = remember(two, [face(FRONT, t) for t in (0, 5, 10)])
    assert who(one) == [None]
    assert remember(three, [bit_alike]) == [None]
    # In a video where he is seen clearly, the same face is his.
    assert remember(three, [face(FRONT, t) for t in (0, 5, 10)] + [bit_alike]) == [him] * 4


def test_a_person_is_only_once_in_a_picture():
    one = video("one.mp4")
    seen = [face(FRONT, t) for t in (0, 5, 10)] + [face(FRONT, 5, clear=0.05, left=0.6)]
    *him, lookalike = remember(one, seen)
    assert lookalike is None
    assert None not in him


def test_names_stay_when_faces_are_done_again_with_another_model():
    one = video("one.mp4")
    (person,) = set(remember(one, [face(FRONT, t) for t in (0, 5, 10)]))
    with connect() as conn:
        people.rename(conn, user(), person, "Abdullah")
    again = remember(one, [face([0, 0, 0, 1], t) for t in (0, 5, 10)], model="another model")
    assert set(again) == {person}
    assert rows("SELECT name FROM people") == [{"name": "Abdullah"}]


def test_faces_of_different_models_are_not_compared():
    one, two = video("one.mp4"), video("two.mp4")
    first = remember(one, [face(FRONT, t) for t in (0, 5, 10)])
    second = remember(two, [face([1, 0], t) for t in (0, 5, 10)], model="another model")
    assert set(first).isdisjoint(second)


def test_video_without_faces():
    one = video("one.mp4")
    remember(one, [face(FRONT, t) for t in (0, 5, 10)])
    assert remember(one, []) == []
    assert rows("SELECT * FROM people") == []


def test_same_name_makes_one_person():
    one = video("one.mp4")
    seen = [face(FRONT, t) for t in (0, 5, 10)] + [face(OTHER, t) for t in (15, 20, 25)]
    front, *_, other = remember(one, seen)
    assert front != other
    with connect() as conn:
        assert people.rename(conn, user(), front, " Abdullah ") == front
        assert people.rename(conn, user(), other, "ABDULLAH") == front
    assert set(who(one)) == {front}
    assert [p["name"] for p in rows("SELECT name FROM people")] == ["Abdullah"]
    # Both sides of him are remembered for the next video.
    assert set(remember(video("two.mp4"), [face(OTHER, t) for t in (0, 5, 10)])) == {front}


@pytest.mark.parametrize(
    "one, two", [("Joe", "Zoe"), ("Анна", "Юрий"), ("李", "王"), ("😀", "...")]
)
def test_names_that_only_sound_alike_stay_two_people(one, two):
    seen = [face(FRONT, t) for t in (0, 5, 10)] + [face(OTHER, t) for t in (15, 20, 25)]
    front, *_, other = remember(video("one.mp4"), seen)
    with connect() as conn:
        assert people.rename(conn, user(), front, one) == front
        assert people.rename(conn, user(), other, two) == other
    assert find_people(one) == [{front}]
    assert find_people(two) == [{other}]


def find_people(text: str) -> list[set[int]]:
    with connect() as conn:
        return (
            read_search(conn, user(), "", text)[1].people
            if text.strip(".😀")
            else [{r["id"]} for r in conn.execute("SELECT id FROM people WHERE name = %s", (text,))]
        )


def test_names_stay_when_faces_are_done_again_at_other_times():
    one = video("one.mp4")
    (person,) = set(remember(one, [face(FRONT, t) for t in (0, 5, 10)]))
    with connect() as conn:
        people.rename(conn, user(), person, "Abdullah")
    assert set(remember(one, [face(FRONT, t) for t in (3, 11, 19)])) == {person}
    # Also when none of them is clear any more, with the same model and with another one.
    assert set(remember(one, [face(FRONT, t, clear=0.1) for t in (3, 11, 19)])) == {person}
    again = [face([0, 1], t, clear=0.1) for t in (3, 11, 19)]
    assert set(remember(one, again, model="another model")) == {person}
    assert rows("SELECT name FROM people") == [{"name": "Abdullah"}]


def test_a_name_with_only_an_unclear_face_left():
    one, two = video("one.mp4"), video("two.mp4")
    him, *_ = remember(one, [face(FRONT, t) for t in (0, 5, 10)])
    with connect() as conn:
        people.rename(conn, user(), him, "Abdullah")
    unclear = face([0.6, 0.8, 0, 0], 20, clear=0.05)
    assert remember(two, [unclear]) == [him]
    with connect() as conn:
        conn.execute("DELETE FROM videos WHERE id = %s", (one,))
    # The only one left still shows who he is, also when it is read again.
    assert remember(two, [unclear]) == [him]
    assert set(remember(video("three.mp4"), [face([0.6, 0.8, 0, 0], t) for t in (0, 5, 10)])) == {
        him
    }


def test_many_faces_in_one_picture_are_not_one_person():
    wall = [face(FRONT, 5, left=x) for x in (0.1, 0.3, 0.5, 0.7)]
    assert remember(video("one.mp4"), wall) == [None] * 4


def test_one_wrong_face_does_not_give_away_a_name():
    one = video("one.mp4")
    his = [face(FRONT, t) for t in (0, 5, 10)]
    omar = [face(OTHER, t) for t in range(20, 75, 5)]
    abdullah, *_ = remember(one, his + omar)
    with connect() as conn:
        people.rename(conn, user(), abdullah, "Abdullah")
        conn.execute("UPDATE faces SET person_id = %s WHERE time_s = 20", (abdullah,))
    his = [face([1, 0], t) for t in (0, 5, 10)]
    omar = [face([0, 1], t) for t in range(20, 75, 5)]
    again = remember(one, his + omar, model="another model")
    assert set(again[:3]) == {abdullah}
    assert abdullah not in again[3:]


def test_the_best_face_in_a_picture_gets_the_person():
    one, two = video("one.mp4"), video("two.mp4")
    seen = [face([0.6, 0.8, 0, 0], 20, clear=0.05), face(FRONT, 20, clear=0.05, left=0.6)]
    worse, better = remember(two, seen)
    assert worse is better is None
    him, *_ = remember(one, [face(FRONT, t) for t in (0, 5, 10)] + seen)
    assert who(one)[3:] == [None, him]
    assert who(two) == [None, him]


def test_naming_somebody_who_is_gone(client):
    assert client.patch("/api/people/77", json={"name": "Abdullah"}).status_code == 404
    (person,) = set(remember(video("one.mp4"), [face(FRONT, t) for t in (0, 5, 10)]))
    assert client.patch(f"/api/people/{person}", json={"name": "A\0b"}).status_code == 200
    assert rows("SELECT name FROM people") == [{"name": "A b"}]


def test_a_name_can_be_taken_away():
    (person,) = set(remember(video("one.mp4"), [face(FRONT, t) for t in (0, 5, 10)]))
    with connect() as conn:
        people.rename(conn, user(), person, "Abdullah")
        people.rename(conn, user(), person, "  ")
    assert rows("SELECT name FROM people") == [{"name": None}]


def test_index_saves_people_looks_and_pictures(known):
    assert len(rows("SELECT * FROM faces")) == 10
    assert len(rows("SELECT * FROM face_looks")) == 10
    assert len(list(get_settings().faces_dir.rglob("*.jpg"))) == 20


def test_changed_picture_model_redoes_looks_without_the_video(known, monkeypatch):
    monkeypatch.setattr(get_config().image_search, "model", "new-model")
    monkeypatch.setattr(faces, "find_faces", lambda *a: pytest.fail("looked for faces again"))
    source = rows("SELECT id FROM sources")[0]["id"]
    for video_id in indexer.scan_source(source):
        indexer.index_video(video_id)
    assert rows("SELECT DISTINCT model FROM face_looks") == [{"model": "siglip2:new-model"}]
    assert rows("SELECT count(*) AS n FROM face_looks") == [{"n": 10}]


def test_find_by_face(known):
    (shot, *_) = find(shown="Abdullah")
    assert shot["start"] == pytest.approx(10, abs=0.2)
    assert shot["match"] >= 90
    assert shot["why"] == "Abdullah: on screen"
    assert shot["frame_id"]
    # The same from a whole sentence, in either box.
    for text in ("give me shots in which abdullah appears", "clips where Abdulla is on screen"):
        assert find(shown=text) == find(said=text) == find(shown="Abdullah")


def test_only_a_name_finds_every_shot_and_starts_with_one_of_each_video():
    one, two = video("one.mp4"), video("two.mp4")
    long = [face(FRONT, t) for t in range(0, 180, 5)]  # Three minutes without a break.
    remember(one, long + [face(FRONT, 300)])
    (person,) = set(remember(two, [face([1, 0.5, 0, 0], t) for t in (0, 5, 60)]))
    with connect() as conn:
        people.rename(conn, user(), person, "Abdullah")
    shots = find(shown="Abdullah")
    assert {(s["video_id"], s["start"]) for s in shots} == {
        *((one, t) for t in (0, 65, 130, 300)),
        *((two, t) for t in (0, 60)),
    }
    assert [s["video_id"] for s in shots[:4]] == [one, two, one, two]


def test_a_shot_of_a_person_starts_at_the_cut():
    one = video("one.mp4")
    (person,) = set(remember(one, [face(FRONT, t) for t in (1, 41, 100)]))
    with connect() as conn:
        people.rename(conn, user(), person, "Abdullah")
        for start, end in ((0, 40.2), (40.2, 120)):
            conn.execute(
                "INSERT INTO frames (video_id, start_s, end_s, thumb) VALUES (%s, %s, %s, '')",
                (one, start, end),
            )
    # Nothing was saved shortly before 100 s, so nobody knows when that one starts.
    assert sorted(s["start"] for s in find(shown="Abdullah")) == [0, 40.2, 100]


def test_find_by_face_and_looks(known):
    """The pictures "look" red or blue. Only blue ones have Abdullah."""
    (right, *_) = find(shown="abdullah wearing a blue shirt")
    assert right["match"] >= 80
    # Red is on Anna, never on him, so nothing is a good match.
    assert all(s["match"] <= 50 for s in find(shown="abdullah wearing a red shirt"))
    sentence = "where abdullah is wearing blue shirt and talking about something"
    assert find(said=sentence)[0] == find(shown=sentence)[0] == right


def test_the_picture_shows_the_person(known):
    """The words end at 9.5 s, when only Anna is seen. Abdullah comes 0.5 s later."""
    (his, *_) = [
        s
        for s in find(said="abdullah talking about nothing here")
        if s["why"].endswith("on screen")
    ]
    frame = rows("SELECT start_s FROM frames WHERE id = %s", his["frame_id"])[0]["start_s"]
    assert frame == pytest.approx(10, abs=0.2)


def test_who_talks_must_be_on_screen_for_a_full_match(known):
    (his,) = find(said="abdullah talking about mountain")[:1]
    assert (his["start"], his["why"]) == (14, "Abdullah: on screen")
    assert his["match"] >= 80
    # Bitcoin is mentioned at 0 s, when only Anna is there.
    (hers,) = find(said="anna talking about bitcoin")[:1]
    (not_his,) = find(said="abdullah talking about bitcoin")[:1]
    assert hers["start"] == not_his["start"] == 0
    assert not_his["match"] == pytest.approx(hers["match"] * search.OFF_SCREEN, abs=1)
    assert not_his["why"] == "Abdullah: not seen here"


def test_looks_and_speech_in_one_sentence(known):
    (shot, *_) = find(said="Abdullah wearing a blue shirt and talking about mountain")
    assert shot["match"] == min(shot["said_match"], shot["shown_match"]) >= 80
    assert shot["start"] == 14


def test_only_a_name_under_said_looks_for_the_name(known):
    result = search.search(user(), said="Abdullah")
    assert "type it under Shown" in result["note"]
    assert all(r["match"] <= 20 for r in result["results"])


def plan(said="", shown=""):
    with connect() as conn:
        return read_search(conn, user(), said, shown)


def test_sentences_are_split_over_speech_and_pictures(known):
    said, shown = plan(said="a man in a white shirt talking about cricket")
    assert (said.topic, shown.topic, shown.people) == ("cricket", "a man in a white shirt", [])
    said, shown = plan(shown="Abdullah talking about cricket")
    assert (said.topic, shown.topic, shown.who) == ("cricket", "", "Abdullah")
    # The clothes in one box belong to the name in the other one.
    said, shown = plan(said="Abdullah talking about cricket", shown="white shirt")
    assert shown.people == said.people == [{known["abdullah"]}]
    # Nobody with a face has this name, and nothing here is about clothes.
    said, shown = plan(said="Salman talking about cricket")
    assert (said.topic, shown) == ("cricket", None)
    said, shown = plan(shown="two men talking about something at a table")
    assert (said, shown.topic) == (None, "two men talking about something at a table")


def test_two_names_must_both_be_there(known):
    _, shown = plan(shown="Anna and Abdullah")
    assert len(shown.people) == 2
    nothing = search.search(user(), shown="Anna and Abdullah")
    assert nothing["results"] == []
    assert "never recognised in the same picture" in nothing["note"]
    # One of them is always there.
    assert [(s["start"], s["end"]) for s in find(shown="Anna or Abdullah")] == [(0, 19)]


def test_part_of_a_name_is_enough(known):
    assert plan(shown="malik")[1].people == [{known["anna"]}]
    assert plan(shown="anna's red shirt")[1].topic == "red shirt"
    assert plan(shown="a snowy mountain")[1].people == []


@pytest.fixture
def names() -> dict[str, int]:
    some = ["Abdullah", "Abdullah Khan", "Imran Khan", "Salma", "Salman", "Walter White", "Red Cap"]
    with connect() as conn:
        return {
            name: conn.execute(
                "INSERT INTO people (user_id, name) VALUES (%s, %s) RETURNING id", (user(), name)
            ).fetchone()["id"]
            for name in [*some, "Sunny", "May", "Kay", "White", "Red", "José"]
        }


@pytest.mark.parametrize(
    "text, who, topic",
    [
        ("Abdullah", "Abdullah", ""),
        ("Abdullah Khan", "Abdullah Khan", ""),
        ("Abdullah and Imran Khan", "Abdullah and Imran Khan", ""),
        ("Khan", "Abdullah Khan or Imran Khan", ""),
        ("salman", "Salman", ""),
        ("May", "May", ""),
        ("Kay", "Kay", ""),
        ("Walter White", "Walter White", ""),
        ("walter in a car", "Walter White", "car"),
        # Ordinary words that are also part of a name.
        ("a white car", "", "a white car"),
        ("a red car", "", "a red car"),
        ("a man with a cap", "", "a man with a cap"),
        ("a sunny beach", "", "a sunny beach"),
        ("he may fall", "", "he may fall"),
        # Words that sound like Hindi or English filler words.
        ("Abdullah with long hair", "Abdullah", "long hair"),
        ("Abdullah's hair", "Abdullah", "hair"),
        ("Abdullah with two men", "Abdullah", "two men"),
        ("Abdullah wearing a white shirt", "Abdullah", "wearing a white shirt"),
        ("Abdullah in white", "Abdullah", "a person wearing white clothes, a white saree"),
        ("Abdullah in a white car", "Abdullah", "white car"),
        ("Abdullah safed kapdon mein", "Abdullah", "a person wearing white clothes, a white saree"),
        ("Abdullah ne safed salwar pehni hai", "Abdullah", "white salwar wearing"),
        ("Abdullah kaale kurte mein", "Abdullah", "black kurta"),
        ("Abdullah khana kha raha hai", "Abdullah", "eating"),
        ("Abdullah gaari chala rha hai", "Abdullah", "driving a car"),
        ("Abdullah hans rahi hai", "Abdullah", "laughing"),
        ("Abdullah kursi par baitha hai", "Abdullah", "chair par sitting"),
        ("aadmi gaari chala raha hai", "", "aadmi driving a car"),
        ("a hare in a black hat", "", "a hare in a black hat"),
        ("Abdullah stage par baat kar raha hai", "Abdullah", "stage"),
        ("Abdullah cigarette pee raha hai", "Abdullah", "smoking a cigarette"),
        ("Abdullah aur Salman khana kha rahay hain", "Abdullah and Salman", "eating"),
        ("Abdullah betha hua hai", "Abdullah", "sitting"),
        ("Abdullah khadi kurta mein", "Abdullah", "khadi kurta"),
        ("Abdullah chashma lagaye hue", "Abdullah", "wearing glasses"),
        ("people bathe in the river", "", "people bathe in the river"),
        ("boats on the Nile", "", "boats on the Nile"),
        ("a pile of clothes on the main road", "", "a pile of clothes on the main road"),
        ("kale kapron main aadmi", "", "black clothes main aadmi"),
        ("gaari chal rahi hai", "", "car"),
        ("Lal Qila", "", "Lal Qila"),
        ("Hari wearing a hat", "", "Hari wearing a hat"),
        ("Hawa Mahal", "", "Hawa Mahal"),
        ("a jab near a pile of gloves", "", "a jab near a pile of gloves"),
        ("khadi fabric", "", "khadi fabric"),
        ("Abdullah khadi hai", "Abdullah", "standing"),
        ("lal saree", "", "red saree"),
        ("Abdullah,Imran Khan", "Abdullah and Imran Khan", ""),
        ("Abdullah or Imran Khan", "Abdullah or Imran Khan", ""),
        ("Abdullah ya Salman", "Abdullah or Salman", ""),
        ("Jose", "José", ""),
        # People called White and Red.
        ("a man in white shirt", "", "a man in white shirt"),
        ("White wearing a hat", "White", "wearing a hat"),
        ("Abdullah in red saree", "Abdullah", "red saree"),
        ("mujhe Abdullah ke shots chahiye", "Abdullah", ""),
        ("mujhe Abdullah ke shots dikhao", "Abdullah", ""),
        ("Abdullah wale shots", "Abdullah", ""),
        ("every shot of Abdullah", "Abdullah", ""),
    ],
)
def test_who_and_what_is_meant(names, text, who, topic):
    said, shown = plan(shown=text)
    assert (said, shown.who, shown.topic) == (None, who, topic)
    if who and (shown.about_looks or "shot" in text):
        assert plan(said=text) == (said, shown)


@pytest.mark.parametrize(
    "text, looks",
    [
        ("Abdullah ne safed shirt pehni hai aur cricket", "white shirt wearing"),
        ("Abdullah safed shirt pehne hue cricket", "white shirt wearing"),
        ("Abdullah safed shirt mein cricket", "white shirt"),
        ("Abdullah kaali jacket pehen kar cricket", "black jacket wearing"),
        ("Abdullah khana kha raha hai aur cricket", "eating"),
        ("Abdullah safed kurte mein tha aur cricket", "white kurta"),
        ("Abdullah laal saree pehn kar cricket", "red saree wearing"),
        ("woh clip dikhao jisme Abdullah cricket", None),
        ("wo part jahan Abdullah cricket", None),
        ("Abdullah cricket", None),
        ("Abdullah shaadi ke kapde", None),
    ],
)
@pytest.mark.parametrize(
    "about",
    [
        "ke baare mein baat kar raha hai",
        "ke baray mein baat kar raha hai",
        "k bary main baat kr rha hai",
        "ki baat kar raha hai",
    ],
)
def test_looks_and_topic_in_roman_hindi(names, text, looks, about):
    for box in ("said", "shown"):
        said, shown = plan(**{box: f"{text} {about}"})
        assert (said.who, said.topic) == (
            "Abdullah",
            "cricket" if "cricket" in text else "shaadi ke kapde",
        )
        if looks:
            assert (shown.who, shown.topic) == ("Abdullah", looks)
        elif box == "said":
            assert shown is None


def test_an_action_and_a_topic(names):
    said, shown = plan(said="Abdullah drinking water while talking about cricket")
    assert (said.topic, said.note, shown.who, shown.topic) == (
        "cricket",
        None,
        "Abdullah",
        "drinking water",
    )
    assert plan(shown="Abdullah phone par baat kar raha hai")[0] is None


def test_what_belongs_to_whom(names):
    # "At a table" can be seen, it is not a topic.
    said, shown = plan(shown="Abdullah discussing at a table")
    assert (said, shown.who, shown.topic) == (None, "Abdullah", "discussing at a table")
    # The dress is hers, not his.
    said, shown = plan(said="Abdullah talking about weddings", shown="a woman in a red dress")
    assert (said.who, shown.who, shown.topic) == ("Abdullah", "", "a woman in a red dress")


def test_people_in_the_api(client, known):
    listed = client.get("/api/people").json()
    assert [(p["name"], p["videos"]) for p in listed] == [("Abdullah", 1), ("Anna Malik", 1)]
    picture = client.get(f"/api/faces/{listed[0]['faces'][0]}")
    assert picture.headers["content-type"] == "image/jpeg"

    anna = f"/api/people/{known['anna']}"
    assert client.patch(anna, json={"name": "Abdullah"}).json() == {"id": known["abdullah"]}
    assert [p["name"] for p in client.get("/api/people").json()] == ["Abdullah"]
    assert len(rows("SELECT * FROM faces WHERE person_id = %s", known["abdullah"])) == 10
    assert client.patch(anna, json={"name": "x"}).status_code == 404
    assert client.patch(anna, json={"name": "x" * 81}).status_code == 422
    assert client.get("/api/faces/999").status_code == 404
    assert client.delete("/api/people/999").status_code == 404


def seen_often(vector, start=0) -> list[faces.Seen]:
    return [face(vector, start + 5 * i) for i in range(4)]


def rename(person_id: int, name: str) -> int | None:
    with connect() as conn:
        return people.rename(conn, user(), person_id, name)


def skip(person_id: int) -> None:
    with connect() as conn:
        assert people.skip(conn, user(), person_id)


def is_not(person_id: int, other_id: int) -> None:
    with connect() as conn:
        assert people.say_different(conn, user(), person_id, other_id)


def listed() -> dict[int, dict]:
    with connect() as conn:
        found = {p["id"]: p for p in people.list_people(conn, user())}
        main = people.main_people(conn, user())
    assert main == {i: p["ask"] for i, p in found.items() if p["main"]}
    return found


def asked() -> set[int]:
    return {i for i, p in listed().items() if p["ask"]}


def test_only_main_people_are_asked_for():
    film = video("film.mp4")
    with connect() as conn:
        conn.execute("UPDATE videos SET duration_s = 1250 WHERE id = %s", (film,))
    # 2% of the film are 25 seconds, so 5 pictures.
    actor, *_, extra = remember(film, [face(FRONT, 5 * i) for i in range(5)] + seen_often(OTHER))
    assert asked() == {actor}
    assert not listed()[extra]["main"]
    with connect() as conn:
        conn.execute("UPDATE videos SET duration_s = 100 WHERE id = %s", (film,))
    assert asked() == {actor, extra}
    with connect() as conn:
        conn.execute("UPDATE videos SET status = 'missing' WHERE id = %s", (film,))
    assert asked() == set()


def test_how_long_somebody_is_on_screen():
    """Not how many faces were saved: a mirror shows somebody twice in one picture."""
    film = video("film.mp4")
    with connect() as conn:
        conn.execute("UPDATE videos SET duration_s = 1250 WHERE id = %s", (film,))
    mirror = [face(FRONT, t, left=left) for t in (0, 5, 10, 15) for left in (0.1, 0.6)]
    person = remember(film, mirror)[0]
    with connect() as conn:
        conn.execute("UPDATE faces SET person_id = %s", (person,))
    assert asked() == set()  # 20 of 1250 seconds
    with connect() as conn:
        conn.execute("UPDATE videos SET duration_s = 900 WHERE id = %s", (film,))
    assert asked() == {person}


def test_many_short_shots_are_a_short_time():
    """Four pictures in one second are not 20 seconds on screen."""
    film = video("film.mp4")
    with connect() as conn:
        conn.execute("UPDATE videos SET duration_s = 100 WHERE id = %s", (film,))
    (person,) = set(remember(film, [face(FRONT, t) for t in (0, 0.3, 0.6, 0.9)]))
    assert person and asked() == set()


def test_a_name_is_asked_for_only_once():
    (person,) = set(remember(video("one.mp4"), seen_often(FRONT)))
    assert asked() == {person}
    rename(person, "Abdullah")
    assert asked() == set()
    assert set(remember(video("two.mp4"), seen_often(FRONT))) == {person}
    assert asked() == set()
    assert listed()[person]["videos"] == 2


def test_a_skip_is_only_for_the_videos_so_far():
    one = video("one.mp4")
    (person,) = set(remember(one, seen_often(FRONT)))
    assert not listed()[person]["skipped"]
    skip(person)
    skip(person)
    assert asked() == set()
    assert listed()[person]["main"] and listed()[person]["skipped"]
    # In the background of a second video: still nothing to ask.
    remember(video("two.mp4"), [face(FRONT, 0), face(FRONT, 5)])
    assert listed()[person]["videos"] == 2 and asked() == set()
    # But in the third one they matter.
    remember(video("three.mp4"), seen_often(FRONT))
    assert asked() == {person}
    skip(person)
    assert asked() == set()


@pytest.mark.parametrize("model", [MODEL, "another model"])
def test_a_skip_is_kept_when_the_video_is_done_again(model):
    one = video("one.mp4")
    people_there = remember(one, seen_often(FRONT) + seen_often(OTHER, 100))
    person, other = people_there[0], people_there[-1]
    skip(person)
    again = remember(one, seen_often(FRONT) + seen_often(OTHER, 100), model)
    assert set(again[:4]) == {person}
    assert asked() == {again[-1]} != {other}


def test_a_skip_is_kept_when_other_pictures_are_taken():
    one = video("one.mp4")
    (person,) = set(remember(one, seen_often(FRONT)))
    skip(person)
    assert set(remember(one, seen_often(FRONT, start=2))) == {person}
    assert asked() == set()


@pytest.mark.parametrize("length, ask", [(100.5, False), (160, True)])
def test_a_skip_is_kept_for_a_new_version_but_not_for_another_video(length, ask):
    old, new = video("old.mp4"), video("new.mp4")
    (person,) = set(remember(old, seen_often(FRONT)))
    skip(person)
    with connect() as conn:
        conn.execute("UPDATE videos SET duration_s = 100 WHERE id = %s", (old,))
        conn.execute("UPDATE videos SET duration_s = %s WHERE id = %s", (length, new))
        people.move(conn, old, new, MODEL)
        conn.execute("DELETE FROM videos WHERE id = %s", (old,))
    (person,) = set(remember(new, seen_often(FRONT)))
    assert asked() == ({person} if ask else set())


@pytest.mark.parametrize("answer", ["skip", "no", "name"])
def test_an_answer_does_not_join_two_who_look_alike(answer):
    """Both are in the same pictures. The one seen less often gets the answer."""
    one = video("one.mp4")
    twin = [0.6, 0.8, 0, 0]
    seen = [face(FRONT, 5 * i) for i in range(8)]
    seen += [face(twin, 5 * i, left=0.6) for i in range(5)]
    before = remember(one, seen)
    first, second = before[0], before[-1]
    assert before == [first] * 8 + [second] * 5 and first != second
    if answer == "skip":
        skip(second)
    elif answer == "name":
        rename(second, "Abdullah")
    else:
        (other,) = set(remember(video("two.mp4"), seen_often(OTHER)))
        is_not(second, other)
    again = remember(one, seen)
    assert again[8:] == [second] * 5
    assert len(set(again[:8])) == 1 and again[0] != second


# A bit like FRONT: too little to be sure, enough to ask.
MAYBE = [0.5, 0, 0, np.sqrt(0.75)]


def test_is_this_also_somebody_with_a_name():
    (abdullah,) = set(remember(video("one.mp4"), seen_often(FRONT)))
    (person,) = set(remember(video("two.mp4"), seen_often(MAYBE)))
    (other,) = set(remember(video("three.mp4"), seen_often(OTHER)))
    assert len({abdullah, person, other}) == 3
    assert {p["maybe"] for p in listed().values()} == {None}  # Nobody has a name yet.
    rename(abdullah, "Abdullah")
    assert {i: p["maybe"] for i, p in listed().items() if p["maybe"]} == {person: abdullah}
    is_not(person, abdullah)
    is_not(person, abdullah)
    assert listed()[person]["maybe"] is None
    assert asked() == {person, other}
    # Also after the video is done again.
    assert set(remember(rows("SELECT id FROM videos ORDER BY id")[1]["id"], seen_often(MAYBE))) == {
        person
    }
    assert listed()[person]["maybe"] is None
    # When the other one turns out to be somebody else with a name, the answer still counts.
    rename(other, "Bilal")
    assert rename(abdullah, "bilal") == other
    assert listed()[person]["maybe"] is None


def test_no_counts_in_both_directions():
    (abdullah,) = set(remember(video("one.mp4"), seen_often(FRONT)))
    two = video("two.mp4")
    (person,) = set(remember(two, seen_often(MAYBE)))
    rename(abdullah, "Abdullah")
    is_not(person, abdullah)
    # Now it is the other one who has a name.
    rename(abdullah, "")
    rename(person, "Bilal")
    assert listed()[abdullah]["maybe"] is None
    # Without a name they still keep their id, or the answer would be lost.
    assert set(remember(rows("SELECT min(id) AS id FROM videos")[0]["id"], seen_often(FRONT))) == {
        abdullah
    }


def test_the_most_alike_is_asked_for_first():
    (abdullah,) = set(remember(video("one.mp4"), seen_often(FRONT)))
    (bilal,) = set(remember(video("two.mp4"), seen_often(OTHER)))
    (person,) = set(remember(video("three.mp4"), seen_often([0.46, 0, 0.52, 0.72])))
    rename(abdullah, "Abdullah")
    rename(bilal, "Bilal")
    assert listed()[person]["maybe"] == bilal
    is_not(person, bilal)
    assert listed()[person]["maybe"] == abdullah


def test_faces_of_another_model_or_user_are_not_compared():
    (abdullah,) = set(remember(video("one.mp4"), seen_often(FRONT)))
    (person,) = set(remember(video("two.mp4"), seen_often(MAYBE), "another model"))
    rename(abdullah, "Abdullah")
    assert listed()[person]["maybe"] is None
    (person,) = set(remember(video("three.mp4"), seen_often(MAYBE)))
    assert listed()[person]["maybe"] == abdullah
    with connect() as conn:
        stranger = conn.execute(
            "INSERT INTO users (name) VALUES ('stranger') ON CONFLICT (name)"
            " DO UPDATE SET name = 'stranger' RETURNING id"
        ).fetchone()["id"]
        conn.execute("UPDATE people SET user_id = %s WHERE id = %s", (stranger, abdullah))
    assert listed()[person]["maybe"] is None


def test_yes_joins_the_person_and_not_the_name(client):
    (abdullah,) = set(remember(video("one.mp4"), seen_often(FRONT)))
    (person,) = set(remember(video("two.mp4"), seen_often(MAYBE)))
    rename(abdullah, "Abdullah Khan")
    assert client.post(f"/api/people/{person}/is/{abdullah}").status_code == 200
    assert [(p["id"], p["videos"]) for p in client.get("/api/people").json()] == [(abdullah, 2)]
    for path in (f"{person}/is/{abdullah}", f"{abdullah}/is/{abdullah}", f"{abdullah}/is/999"):
        assert client.post(f"/api/people/{path}").status_code == 404
    with connect() as conn:
        assert not people.say_same(conn, user() + 1, abdullah, abdullah)


def test_two_people_in_one_picture_are_not_the_same():
    one, two = video("one.mp4"), video("two.mp4")
    abdullah = remember(one, seen_often(FRONT))[0]
    person = remember(two, seen_often(MAYBE))[0]
    rename(abdullah, "Abdullah")
    assert listed()[person]["maybe"] == abdullah
    beside = [face(FRONT, 5 * i, left=0.6) for i in range(4)]
    assert set(remember(two, seen_often(MAYBE) + beside)[4:]) == {abdullah}
    (person,) = set(who(two)) - {abdullah}
    assert listed()[person]["maybe"] is None


def test_naming_in_the_api(client, library, often):
    index(library)
    one, two = (p["id"] for p in client.get("/api/people").json())
    assert client.get("/api/people/naming").json() == {"people": 2, "done": 0}
    assert client.post(f"/api/people/{one}/skip").status_code == 200
    assert client.get("/api/people/naming").json() == {"people": 2, "done": 1}
    assert client.patch(f"/api/people/{two}", json={"name": "Anna"}).status_code == 200
    assert client.get("/api/people/naming").json() == {"people": 2, "done": 2}
    assert client.post(f"/api/people/{one}/is-not/{two}").status_code == 200
    # Their id, but not theirs to see.
    with connect() as conn:
        assert not people.skip(conn, user() + 1, one)
        assert not people.say_different(conn, user() + 1, one, two)
        assert people.main_people(conn, user() + 1) == {}
    for path in ("999/skip", f"{one}/is-not/999", f"999/is-not/{two}"):
        assert client.post(f"/api/people/{path}").status_code == 404
    # "Yes, the same" is giving the same name.
    assert client.patch(f"/api/people/{one}", json={"name": "Anna"}).json() == {"id": two}
    assert client.get("/api/people/naming").json() == {"people": 1, "done": 1}
    client.delete(f"/api/people/{two}")
    assert rows("SELECT * FROM people_skipped") == rows("SELECT * FROM people_different") == []


def test_forget_deletes_everything_about_a_face(client, known):
    assert client.delete(f"/api/people/{known['anna']}").status_code == 200
    assert [p["name"] for p in client.get("/api/people").json()] == ["Abdullah"]
    assert len(rows("SELECT * FROM faces")) == len(rows("SELECT * FROM face_looks")) == 5
    assert len(list(get_settings().faces_dir.rglob("*.jpg"))) == 10


def test_forget_deletes_unclear_faces_that_look_like_them(client):
    one = video("one.mp4")
    unsure = face([0.4, np.sqrt(0.84), 0, 0], 40, clear=0.05)
    him, *_, maybe, other = remember(
        one, [face(FRONT, t) for t in (0, 5, 10)] + [unsure, face(OTHER, 50)]
    )
    assert maybe is other is None
    assert client.delete(f"/api/people/{him}").status_code == 200
    assert [r["time_s"] for r in rows("SELECT time_s FROM faces")] == [50]


def test_removing_the_folder_deletes_all_faces(client, known):
    client.delete(f"/api/sources/{rows('SELECT id FROM sources')[0]['id']}")
    for table in ("faces", "face_looks", "people"):
        assert rows(f"SELECT * FROM {table}") == []
    assert not list(get_settings().faces_dir.rglob("*.jpg"))


def test_other_users_cannot_see_people(known):
    with connect() as conn:
        assert people.list_people(conn, user() + 1) == []
        assert read_search(conn, user() + 1, "", "Abdullah")[1].people == []


def test_old_videos_get_faces_and_nothing_else(library, monkeypatch):
    """Videos from before faces were added have an empty face_model."""
    video_id = index(library)
    with connect() as conn:
        conn.execute("DELETE FROM faces")
        conn.execute("UPDATE videos SET face_model = NULL, look_model = NULL")
    for name in ("_save_frames", "_save_frame_vectors", "_save_speech", "_save_speech_vectors"):
        monkeypatch.setattr(indexer, name, lambda *a: pytest.fail("did other work again"))
    source = rows("SELECT id FROM sources")[0]["id"]
    assert indexer.scan_source(source) == [video_id]
    indexer.index_video(video_id)
    assert rows("SELECT * FROM faces")
    assert indexer.scan_source(source) == []


@pytest.mark.parametrize("size, turn", [(60, 0), (60, 25), (700, -15)])
def test_straighten_puts_eyes_and_mouth_in_place(size, turn):
    picture = Image.new("RGB", (1600, 1000), "white")
    draw = ImageDraw.Draw(picture)
    angle, middle = np.radians(turn), np.array([800, 500])
    turned = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = (faces._POINTS - 56) / 112 * size @ turned.T + middle
    for (x, y), colour in zip(points, ["red", "red", "lime", "blue", "blue"]):
        r = size / 25
        draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)
    straight = np.asarray(faces.straighten(picture, points), dtype=int)
    for (x, y), channel in zip(faces._POINTS.round().astype(int), [0, 0, 1, 2, 2]):
        pixel = straight[y, x]
        assert pixel[channel] > 180
        assert sum(pixel) - pixel[channel] < 150


def test_overlap():
    assert overlap((0, 0, 2, 2), (0, 0, 2, 2)) == 1
    assert overlap((0, 0, 2, 2), (2, 2, 2, 2)) == 0
    assert overlap((0, 0, 2, 2), (1, 0, 2, 2)) == pytest.approx(1 / 3)


def test_sharpness_of_a_blurry_and_a_sharp_picture():
    noise = np.random.default_rng(1).integers(0, 255, (112, 112, 3), "uint8")
    sharp = Image.fromarray(noise).filter(ImageFilter.GaussianBlur(1))
    blurry = sharp.filter(ImageFilter.GaussianBlur(6))
    dark = sharp.point(lambda v: v // 2)
    assert sharpness(blurry) < get_config().faces.clear < sharpness(dark) < sharpness(sharp)
    # A sharp edge of something in front does not make a blurry face clear.
    ImageDraw.Draw(blurry).rectangle((0, 80, 112, 112), fill="black")
    assert sharpness(blurry) < get_config().faces.clear


def test_new_faces_get_a_new_folder(known, monkeypatch):
    """Until they are saved, the old pictures must stay as they are."""
    old = {p: p.read_bytes() for p in get_settings().faces_dir.rglob("*.jpg")}
    real = people.remember

    def remember_and_look(*args):
        assert all(p.read_bytes() == data for p, data in old.items())
        real(*args)

    monkeypatch.setattr(people, "remember", remember_and_look)
    with connect() as conn:
        conn.execute("UPDATE videos SET face_model = NULL")
    indexer.index_video(1)
    now = {str(p.relative_to(get_settings().faces_dir)) for p in old if p.exists()}
    assert not now
    saved = [r["file"] for r in rows("SELECT file FROM faces")]
    assert len(saved) == 10
    assert all((get_settings().faces_dir / f).exists() for f in saved)
    assert {p["name"] for p in rows("SELECT name FROM people")} == {"Abdullah", "Anna Malik"}


def test_no_face_stays_when_the_folder_is_removed_meanwhile(client, library, often, monkeypatch):
    real = faces.find_faces

    def slow(*args):
        for n, found in enumerate(real(*args)):
            if n == 5:
                assert client.delete("/api/sources/1").status_code == 200
            yield found

    monkeypatch.setattr(faces, "find_faces", slow)
    with pytest.raises((FileNotFoundError, psycopg.errors.ForeignKeyViolation)):
        index(library)
    assert not list(get_settings().faces_dir.rglob("*.jpg"))
    assert rows("SELECT * FROM people") == []


def test_leftovers_are_deleted(known):
    settings = get_settings()
    for place in (settings.faces_dir, settings.thumbs_dir):
        (place / "99").mkdir()
        (place / "99" / "old.jpg").write_bytes(b"x")
    # From a worker that was killed while it was finding faces.
    (settings.faces_dir / "1" / "abcd").mkdir()
    (settings.faces_dir / "1" / "abcd" / "000000.jpg").write_bytes(b"x")
    before = len(list(settings.data_dir.rglob("*.jpg")))
    indexer.remove_leftovers()
    assert len(list(settings.data_dir.rglob("*.jpg"))) == before - 3


def test_a_new_version_of_a_video_keeps_the_names(client, known, library):
    path = library / "VID_001.mp4"
    path.write_bytes(path.read_bytes() + b"\0" * 5000)
    source = rows("SELECT id FROM sources")[0]["id"]
    (new,) = indexer.scan_source(source)
    assert new != 1
    listed = client.get("/api/people").json()
    assert {p["name"] for p in listed} == {"Abdullah", "Anna Malik"}
    assert client.get(f"/api/faces/{listed[0]['faces'][0]}").status_code == 200
    indexer.index_video(new)
    assert {p["id"]: p["name"] for p in rows("SELECT id, name FROM people")} == {
        known["abdullah"]: "Abdullah",
        known["anna"]: "Anna Malik",
    }
    assert [p.name for p in get_settings().faces_dir.iterdir()] == [str(new)]
    assert len(rows("SELECT * FROM faces")) == 10


def add_video(path, sample_video, extra: bytes) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(sample_video.read_bytes() + extra)


def scan(folder) -> list[int]:
    """Looks for changes and does what is needed, as the worker does."""
    todo = indexer.scan_source(add_source_again(folder))
    for video_id in todo:
        indexer.index_video(video_id)
    return todo


def state() -> dict[str, tuple[int, str]]:
    return {r["source_key"]: (r["id"], r["status"]) for r in rows("SELECT * FROM videos")}


def test_files_that_swap_names_keep_everything(known, library, sample_video):
    a, b = library / "VID_001.mp4", library / "b.mp4"
    add_video(b, sample_video, b"b")
    assert scan(library) == [2]
    # In a chain, and then a real swap.
    a.rename(library / "old.mp4")
    b.rename(a)
    assert scan(library) == []
    assert state() == {"old.mp4": (1, "done"), "VID_001.mp4": (2, "done")}
    a.rename(library / "x")
    (library / "old.mp4").rename(a)
    (library / "x").rename(library / "old.mp4")
    assert scan(library) == []
    assert state() == {"old.mp4": (2, "done"), "VID_001.mp4": (1, "done")}
    assert {p["name"] for p in rows("SELECT name FROM people")} == {"Abdullah", "Anna Malik"}


def test_a_video_that_gets_the_name_of_a_deleted_one(known, library, sample_video):
    a, b = library / "VID_001.mp4", library / "b.mp4"
    add_video(b, sample_video, b"b")
    scan(library)
    first = a.read_bytes()
    b.replace(a)
    assert scan(library) == []
    assert sorted(state().values()) == [(1, "missing"), (2, "done")]
    assert state()["VID_001.mp4"] == (2, "done")
    b.write_bytes(first)  # It is back, with the other name.
    scan(library)
    assert state() == {"VID_001.mp4": (2, "done"), "b.mp4": (1, "done")}


def test_a_file_that_changes_while_it_waits(known, library, sample_video):
    """The name belongs to another video now. It must not get the pictures of that one."""
    a, b = library / "b.mp4", library / "c.mp4"
    add_video(a, sample_video, b"b")
    add_video(b, sample_video, b"c")
    first, second = indexer.scan_source(add_source_again(library))
    a.rename(library / "old.mp4")
    b.rename(a)
    with pytest.raises(indexer.FileChanged):
        indexer.index_video(first, last_try=True)
    with pytest.raises(indexer.FileChanged):  # It is gone.
        indexer.index_video(second, last_try=True)
    assert rows("SELECT * FROM frames WHERE video_id > 1") == []
    assert scan(library) == [first, second]
    assert state() == {
        "VID_001.mp4": (1, "done"),
        "old.mp4": (first, "done"),
        "b.mp4": (second, "done"),
    }


@pytest.mark.parametrize("step", ["sample_frames", "extract_audio"])
def test_a_file_that_changes_while_it_is_read(library, monkeypatch, step):
    path, real = library / "VID_001.mp4", getattr(media, step)

    def change(*args):
        result = real(*args)
        yield from result or []
        path.write_bytes(path.read_bytes() + b"x")

    def change_now(*args):
        list(change(*args))

    (video_id,) = indexer.scan_source(add_source(library))
    monkeypatch.setattr(media, step, change if step == "sample_frames" else change_now)
    with pytest.raises(indexer.FileChanged):
        indexer.index_video(video_id)
    saved = rows("SELECT frames_key, speech_model, status FROM videos")[0]
    assert saved["speech_model"] is None
    assert (saved["frames_key"] is None) == (step == "sample_frames")
    assert saved["status"] == "waiting"


def test_another_video_with_the_same_name_does_not_get_the_names():
    """Both sat in the middle of the picture."""
    one = video("VID_001.mp4")
    (him, *_) = remember(one, [face(FRONT, t) for t in (0, 5, 10)])
    with connect() as conn:
        people.rename(conn, user(), him, "Abdullah")
    stranger = [0.0, 0.0, 0.0, 1.0]
    assert him not in remember(one, [face(stranger, t) for t in (0, 5, 10)])
    assert rows("SELECT * FROM people WHERE name IS NOT NULL") == []


def test_no_clip_of_another_video(client, known, library, sample_video):
    add_video(library / "VID_001.mp4", sample_video, b"another video")
    answer = client.get("/api/videos/1/clip?start=0")
    assert answer.status_code == 410
    assert len(rows("SELECT * FROM procrastinate_jobs WHERE task_name = 'scan_source'")) == 1


def test_a_file_that_is_still_being_copied_leaves_nothing_behind(known, library, sample_video):
    copy = library / "copy.mp4"
    for size in (1000, 2000, 3000):
        copy.write_bytes(sample_video.read_bytes()[:size])
        indexer.scan_source(add_source_again(library), look_in=pytest.fail)
    copy.write_bytes(sample_video.read_bytes())
    assert scan(library) == []
    assert sorted(v[1] for v in state().values()) == ["done", "duplicate"]


def test_the_first_version_comes_back(known, library, sample_video):
    path = library / "VID_001.mp4"
    first = path.read_bytes()
    path.write_bytes(first + b"new")
    indexer.scan_source(add_source_again(library))
    path.write_bytes(first)
    scan(library)
    assert state() == {"VID_001.mp4": (1, "done")}
    assert {p["name"] for p in rows("SELECT name FROM people")} == {"Abdullah", "Anna Malik"}


def test_only_failed_videos_that_moved_are_tried_again(library):
    indexer.scan_source(source := add_source(library))
    rows("UPDATE videos SET status = 'failed' RETURNING id")
    assert indexer.scan_source(source) == []
    (library / "VID_001.mp4").rename(library / "b.mp4")
    assert indexer.scan_source(source) == [1]


def test_only_the_first_worker_cleans_up(monkeypatch):
    done = []
    monkeypatch.setattr(worker.indexer, "remove_leftovers", lambda: done.append(1))
    url = get_settings().database_url
    a, b, c = (psycopg.connect(url, autocommit=True) for _ in range(3))
    worker._clean_up(a)
    worker._clean_up(b)
    assert len(done) == 1
    a.close()
    worker._clean_up(c)  # b is still busy.
    assert len(done) == 1
    b.close()
    c.close()


def test_a_deleted_copy_that_comes_back_is_a_copy_again(known, library, sample_video):
    first, copy = library / "VID_001.mp4", library / "copy.mp4"
    for name in ("copy.mp4", "again.mp4"):
        add_video(library / name, sample_video, b"")
        assert scan(library) == []
        assert state() == {
            "VID_001.mp4": (1, "done"),
            name: (rows("SELECT max(id) FROM videos")[0]["max"], "duplicate"),
        }
        (library / name).unlink()
        scan(library)
        assert state() == {"VID_001.mp4": (1, "done")}
    first.rename(copy)
    assert scan(library) == []
    assert state() == {"copy.mp4": (1, "done")}


@pytest.mark.parametrize("order", [("one", "two"), ("two", "one")])
def test_a_name_is_kept_when_another_video_gets_the_old_file_name(
    known, library, sample_video, tmp_path, order
):
    """Cameras use the same names again and again."""
    folders = {"one": library, "two": tmp_path / "two"}
    add_video(folders["two"] / "moved.mp4", sample_video, b"")
    add_video(library / "VID_001.mp4", sample_video, b"another video")
    for name in order:
        indexer.scan_source(add_source_again(folders[name]))
    for video in rows("SELECT id FROM videos WHERE status = 'waiting' ORDER BY id DESC"):
        indexer.index_video(video["id"])
    now = state()
    assert now["moved.mp4"] == (1, "done")
    assert now["VID_001.mp4"][1] == "done"
    assert len(now) == 2
    assert {p["name"] for p in rows("SELECT name FROM people")} == {"Abdullah", "Anna Malik"}
    assert len(rows("SELECT * FROM faces WHERE video_id = 1")) == 10


def test_a_scan_that_loses_a_video_looks_in_the_other_folders(known, library, tmp_path):
    source = add_source_again(library)
    other = tmp_path / "other"
    other.mkdir()
    other = add_source_again(other)
    asked = []
    indexer.scan_source(source, asked.append)
    assert asked == []
    (library / "VID_001.mp4").unlink()
    indexer.scan_source(source, asked.append)
    assert asked == [other]
    indexer.scan_source(source, asked.append)
    assert asked == [other]  # Only the first time.


def test_removing_a_folder_keeps_videos_that_are_in_another(client, known, library, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(library / "VID_001.mp4", other / "same.mp4")
    scan(other)
    assert state()["same.mp4"][1] == "duplicate"
    source = rows("SELECT source_id FROM videos WHERE id = 1")[0]["source_id"]
    assert client.delete(f"/api/sources/{source}").status_code == 200
    indexer.index_video(1)
    assert state() == {"same.mp4": (1, "done")}
    assert {p["name"] for p in rows("SELECT name FROM people")} == {"Abdullah", "Anna Malik"}
    assert len(find(shown="Abdullah")) == 1


def test_an_old_version_is_not_listed(client, known, library, sample_video):
    add_video(library / "VID_001.mp4", sample_video, b"new")
    indexer.scan_source(add_source_again(library))
    assert find(shown="Abdullah") == []
    assert [v["status"] for v in client.get("/api/library").json()["videos"]] == ["waiting"]
    assert find(shown="black") == []


def test_a_copy_takes_over_when_the_first_one_is_gone(known, library, sample_video):
    first, copy = library / "VID_001.mp4", library / "sub" / "copy.mp4"
    add_video(copy, sample_video, b"")
    scan(library)
    assert state()["sub/copy.mp4"] == (2, "duplicate")
    first.unlink()
    scan(library)
    assert state() == {"sub/copy.mp4": (1, "done")}
    assert len(find(shown="Abdullah")) == 1


def test_a_video_that_moves_to_another_folder(known, library, sample_video, tmp_path):
    other = tmp_path / "other"
    add_video(other / "moved.mp4", sample_video, b"")
    (library / "VID_001.mp4").unlink()
    scan(other)
    scan(library)
    assert state() == {"moved.mp4": (1, "done")}
    assert {p["name"] for p in rows("SELECT name FROM people")} == {"Abdullah", "Anna Malik"}


def test_a_renamed_file_keeps_everything(known, library):
    (library / "VID_001.mp4").rename(library / "holiday.mp4")
    assert indexer.scan_source(rows("SELECT id FROM sources")[0]["id"]) == []
    assert rows("SELECT id, filename, source_key, status FROM videos") == [
        {"id": 1, "filename": "holiday.mp4", "source_key": "holiday.mp4", "status": "done"}
    ]


def test_faces_outside_the_picture_are_left_out(library, monkeypatch):
    class Outside:
        def find(self, image):
            points = np.array([[1, 1], [9, 1], [5, 5], [2, 8], [8, 8]], dtype=float)
            return [Face((-90.0, -90.0, 50.0, 50.0), points, 0.9)]

    monkeypatch.setattr(registry, "face_finder", lambda: Outside())
    index(library)
    assert rows("SELECT * FROM faces") == []
    assert rows("SELECT * FROM speech_segments")


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_phone_videos_are_turned_upright(tmp_path, turn):
    """The same as ffmpeg does it, and every player."""
    plain, turned, still = tmp_path / "plain.mp4", tmp_path / "turned.mp4", tmp_path / "still.png"
    quiet = ["ffmpeg", "-v", "error", "-y"]
    subprocess.run(
        [*quiet, "-f", "lavfi", "-i", "testsrc=s=320x180:r=5:d=2", str(plain)], check=True
    )
    turn_it = ["-c", "copy", "-metadata:s:v:0", f"rotate={turn}"]
    subprocess.run([*quiet, "-i", str(plain), *turn_it, str(turned)], check=True)
    subprocess.run([*quiet, "-i", str(turned), "-frames:v", "1", str(still)], check=True)
    right = Image.open(still).convert("RGB")
    _, raw = next(media.keyframes(turned))
    image = media.upright(raw, 1920)
    assert image.size == right.size == ((180, 320) if turn % 180 else (320, 180))
    difference = np.asarray(image, dtype=int) - np.asarray(right, dtype=int)
    assert np.abs(difference).mean() < 5
    assert media.upright(raw, 90).width == 90


def test_adding_a_folder_twice_keeps_names(known, library):
    source = add_source_again(library)
    assert indexer.scan_source(source) == []
    assert {p["name"] for p in rows("SELECT name FROM people")} == {"Abdullah", "Anna Malik"}


def add_source_again(library) -> int:
    found = rows("SELECT id FROM sources WHERE location = %s", str(library))
    return found[0]["id"] if found else add_source(library)
