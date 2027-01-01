"""Understanding a search with an AI model. Google is never asked here: the answers are made up."""

import json
import threading
import time

import httpx
import pytest

from app import config, query, search
from app.db import connect, default_user_id
from app.models import gemini_reader, registry
from app.models.base import Reading
from app.query import read_search

from .test_indexing import find, index
from .test_indexing import user as default_user
from .test_query import add_video

ANSWER = {
    "who": "max amini",
    "said": "sammohan",
    "said_english": "hypnosis",
    "said_hindi": "सम्मोहन",
    "shown": "",
}


class Google:
    """Answers in place of Google, and remembers what it was asked."""

    def __init__(self, monkeypatch):
        self.asked: list[httpx.Request] = []
        self.answer = httpx.Response(200, json=self.saying(json.dumps(ANSWER)))
        monkeypatch.setattr(gemini_reader, "_find_server", self._no_internet)
        self.reader = gemini_reader.GeminiSearchReader("some-model", "secret-key")
        self.reader._client = httpx.Client(transport=httpx.MockTransport(self._reply))
        self.now = 1000.0
        monkeypatch.setattr(gemini_reader.time, "monotonic", lambda: self.now)

    @staticmethod
    def saying(text: str) -> dict:
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    @staticmethod
    def _no_internet() -> str:
        raise OSError("tests never look for Google")

    def _reply(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def wait_for(done) -> None:
    for _ in range(500):
        if done():
            return
        threading.Event().wait(0.01)
    raise AssertionError("this takes too long")


@pytest.fixture
def google(monkeypatch) -> Google:
    return Google(monkeypatch)


def test_only_the_search_is_sent(google):
    reading = google.reader.read("max amini sammohan ki baat", "")
    assert reading == Reading("max amini", ["sammohan", "hypnosis", "सम्मोहन"], "")
    (request,) = google.asked
    assert "secret-key" not in str(request.url)
    sent = json.loads(request.content)
    assert json.loads(sent["contents"][0]["parts"][0]["text"]) == {
        "SAID": "max amini sammohan ki baat",
        "SHOWN": "",
    }


def test_the_same_search_is_asked_once(google):
    for _ in range(3):
        google.reader.read("sammohan", "")
    google.reader.read("", "sammohan")
    assert len(google.asked) == 2


def test_the_same_words_are_looked_for_once(google):
    same = ANSWER | {"said": "Hypnosis", "said_english": "hypnosis ", "said_hindi": ""}
    google.answer = httpx.Response(200, json=google.saying(json.dumps(same)))
    assert google.reader.read("x", "").said == ["Hypnosis"]


def no_secrets(text: str) -> bool:
    return "Gemini did not answer" in text and "private" not in text and "secret-key" not in text


@pytest.mark.parametrize(
    "problem",
    [
        httpx.Response(429, json={"error": {"message": "too many"}}),
        httpx.Response(503),
        httpx.ReadTimeout("slow"),
        httpx.ConnectError("no internet"),
    ],
)
def test_after_a_problem_it_waits_before_asking_again(google, problem, caplog):
    google.reader.read("asked before", "")
    fine, google.answer = google.answer, problem
    assert google.reader.read("my private search", "") is None
    assert no_secrets(caplog.text)
    google.answer = fine
    asked = len(google.asked)
    assert google.reader.read("my private search", "") is None
    assert google.reader.read("asked before", "").who == "max amini"
    assert len(google.asked) == asked
    google.now += gemini_reader.PAUSE_S + 1
    assert google.reader.read("my private search", "").who == "max amini"


@pytest.mark.parametrize(
    "strange",
    [
        {"promptFeedback": {"blockReason": "OTHER"}},
        Google.saying("not json"),
        Google.saying('{"who": ""}'),
        Google.saying("[]"),
        Google.saying(json.dumps(ANSWER | {"said": None})),
        Google.saying(json.dumps(ANSWER | {"said": ["a", "b"]})),
    ],
)
def test_a_strange_answer_does_not_stop_the_next_search(google, strange, caplog):
    fine, google.answer = google.answer, httpx.Response(200, json=strange)
    assert google.reader.read("my private search", "") is None
    assert no_secrets(caplog.text)
    google.answer = fine
    assert google.reader.read("something else", "").who == "max amini"


def replies(google, *plan) -> list[int]:
    """Lets Google answer each request with the next part of the plan. Gives the count so far."""
    count: list[int] = []

    def reply(request: httpx.Request) -> httpx.Response:
        count.append(len(count) + 1)
        step = plan[min(len(count), len(plan)) - 1]
        if isinstance(step, threading.Event):
            step.wait(5)
            step = google.answer
        if isinstance(step, Exception):
            raise step
        return step

    google.reader._client = httpx.Client(transport=httpx.MockTransport(reply))
    return count


@pytest.mark.parametrize("problem", [httpx.Response(503), httpx.ConnectError("lost")])
def test_one_lost_request_is_no_problem(google, problem):
    asked = replies(google, problem, google.answer)
    assert google.reader.read("x", "").who == "max amini"
    assert len(asked) == 2


def test_a_slow_answer_gets_a_second_try(google, monkeypatch):
    monkeypatch.setattr(gemini_reader, "SECOND_TRY_S", 0.05)
    go_on = threading.Event()
    asked = replies(google, go_on, google.answer)
    assert google.reader.read("x", "").who == "max amini"
    assert len(asked) == 2
    go_on.set()


@pytest.mark.parametrize("status", [429, 400, 403])
def test_a_refusal_is_not_asked_twice(google, status):
    asked = replies(google, httpx.Response(status))
    assert google.reader.read("x", "") is None
    assert len(asked) == 1
    assert (google.reader.read("y", "") is None) and len(asked) == (1 if status == 429 else 2)


def test_a_lost_lookup_holds_up_no_search(google, monkeypatch):
    """The last address is used while a new one is looked up, and only one lookup runs."""
    address, go_on, lookups = gemini_reader._Address(), threading.Event(), []
    wait_for(lambda: not address._looking.locked())
    address._last, address._found_at = "192.0.2.1", google.now
    monkeypatch.setattr(gemini_reader, "_find_server", lambda: lookups.append(1) or go_on.wait(5))
    assert address.get() == "192.0.2.1" and not lookups
    google.now += gemini_reader.NEW_ADDRESS_S + 1
    assert [address.get(), address.get()] == ["192.0.2.1"] * 2
    wait_for(lambda: lookups)
    go_on.set()
    wait_for(lambda: not address._looking.locked())
    assert len(lookups) == 1 and address._found_at == google.now


@pytest.mark.parametrize(
    ("address", "host"), [("192.0.2.1", "192.0.2.1"), ("2001:db8::1", "2001:db8::1")]
)
def test_an_address_is_asked_first_and_then_the_name(google, address, host):
    google.reader._address._last = address
    google.answer = httpx.ConnectError("lost")
    assert google.reader.read("x", "") is None
    first, second = google.asked
    assert (first.url.host, second.url.host) == (host, gemini_reader.HOST)
    for request in google.asked:
        # Otherwise the key could go to a server that is not Google's.
        assert request.url.scheme == "https"
        assert request.headers["host"] == gemini_reader.HOST
        assert request.extensions["sni_hostname"] == gemini_reader.HOST


def test_a_refused_second_try_does_not_lose_the_first_answer(google, monkeypatch):
    monkeypatch.setattr(gemini_reader, "SECOND_TRY_S", 0.05)
    go_on = threading.Event()
    replies(google, go_on, httpx.Response(429))
    threading.Timer(0.3, go_on.set).start()
    assert google.reader.read("x", "").who == "max amini"


def test_a_search_never_waits_long(google, monkeypatch):
    monkeypatch.setattr(gemini_reader, "SECOND_TRY_S", 0.05)
    monkeypatch.setattr(gemini_reader, "LONGEST_WAIT_S", 0.1)
    go_on = threading.Event()
    asked = replies(google, go_on)
    started = time.perf_counter()
    assert google.reader.read("x", "") is None
    assert time.perf_counter() - started < 1 and len(asked) == 2
    go_on.set()


def test_no_key_means_no_reader(monkeypatch):
    monkeypatch.undo()  # The real registry, not the one from conftest.py.
    registry.search_reader.cache_clear()
    assert not config.get_settings().gemini_api_key.get_secret_value()
    assert registry.search_reader() is None
    registry.search_reader.cache_clear()


@pytest.fixture
def reads():
    """Gives the two queries for a search, when the model answers with this reading."""

    def plan(reading: Reading, said: str = "", shown: str = ""):
        with connect() as conn:
            return read_search(conn, default_user_id(conn), said, shown, reading)

    return plan


@pytest.fixture
def answers(monkeypatch):
    """Lets a test decide what the model answers in a real search."""

    def set_answer(reading: Reading | None) -> None:
        class Reader:
            def read(self, said, shown):
                return reading

        monkeypatch.setattr(registry, "search_reader", lambda: Reader())

    return set_answer


def name_faces(*names: str) -> list[int]:
    with connect() as conn:
        user = default_user_id(conn)
        return [
            conn.execute(
                "INSERT INTO people (user_id, name) VALUES (%s, %s) RETURNING id", (user, name)
            ).fetchone()["id"]
            for name in names
        ]


def test_a_sentence_the_rules_cannot_read(reads):
    video = add_video("Max-Amini.mp4", "so Max Amini is here")
    text = "mujhe wo shots do jaha max amini hypnotizing ki baat kar rha"
    said, shown = reads(Reading("max amini", ["hypnotizing", "सम्मोहन"], ""), said=text)
    assert (said.topic, said.also, said.note, shown) == ("hypnotizing", ["सम्मोहन"], None, None)
    assert said.factor(video) == 1


def test_a_made_up_name_is_left_out(reads):
    add_video("Max-Amini.mp4", "so Max Amini is here")
    said, _ = reads(Reading("Max Amini", ["ghosts"], ""), said="someone talks about ghosts")
    assert (said.topic, said.videos, said.note) == ("ghosts", {}, None)


def test_an_unknown_name(reads):
    add_video("VID_001.mp4", "nothing")
    # In any language, the subject without the name comes first.
    text = "mujhe wo shots do jaha salman cricket ki baat kar rha"
    said, _ = reads(Reading("salman", ["cricket", "क्रिकेट"], ""), said=text)
    assert said.topic == "cricket" and "“salman” fits no name" in said.note
    # Maybe they talk about Salman, so that is looked for as well.
    assert said.also == ["क्रिकेट", "salman cricket", "salman क्रिकेट"]
    said, _ = reads(Reading("salman", ["cricket"], ""), said="salman cricket")
    assert (said.topic, said.also) == ("cricket", ["salman cricket"])
    assert "“salman” fits no name" in said.note


def test_a_known_name_is_not_looked_for_in_the_speech(reads):
    add_video("Max-Amini.mp4", "so Max Amini is here")
    said, _ = reads(Reading("Max Amini", ["ghosts"], ""), said="Max Amini talks about ghosts")
    assert said.also == []


@pytest.mark.parametrize("typed", ["Rogans ghosts", "[Rogan] ghosts", "x,Rogan/ghosts", "Rogan's"])
def test_a_name_that_is_typed_differently_still_counts(reads, typed):
    video = add_video("Rogan.mp4", "nothing")
    said, _ = reads(Reading("Rogan", ["ghosts"], ""), said=typed)
    assert said.videos[video].strength == 1


def test_a_name_in_the_middle_of_the_topic(reads):
    video = add_video("Max-Amini.mp4", "so Max Amini is here")
    text = "Jack Ruby shot Oswald"
    said, _ = reads(Reading("Jack Ruby, Oswald", ["shot", "गोली मारना"], ""), said=text)
    assert (said.topic, said.note) == (text, None)
    # Only a name and a topic: the name still says which video is meant.
    said, _ = reads(Reading("max amini", ["ghosts", "भूत"], ""), said="max amini ghosts")
    assert (said.topic, said.also, said.factor(video)) == ("ghosts", ["भूत"], 1)


def test_spoken_things_are_not_looked_for_in_pictures(reads):
    text = "horoscope matching with the priest"
    said, shown = reads(Reading("", ["horoscope matching"], "a priest"), said=text)
    assert (said.topic, shown) == ("horoscope matching", None)
    assert "“a priest” was left out" in said.note
    # Clothes are.
    text = "laal topi wala aadmi barish ke bare me bol raha"
    said, shown = reads(Reading("", ["barish", "rain"], "a man in a red hat"), said=text)
    assert (said.topic, shown.topic, said.note) == ("barish", "a man in a red hat", None)


def test_speech_typed_under_shown_is_told(reads):
    said, shown = reads(Reading("", ["ghosts"], ""), shown="talking about ghosts")
    assert (said.topic, shown) == ("ghosts", None)
    assert said.note == "This looks for where “ghosts” is said."


@pytest.mark.parametrize(
    ("reading", "said", "shown"),
    [
        (Reading("", [], ""), "max amini", ""),
        (Reading("", [], "a hat"), "ghosts", ""),
        (Reading("", [], ""), "", "a red hat"),
        (Reading("", ["ghosts"], ""), "ghosts", "a red hat"),
        (Reading("", [], "a red hat"), "ghosts", "a red hat"),
    ],
)
def test_nothing_that_was_typed_is_dropped(reads, reading, said, shown):
    """When the model leaves out what is in a box, the rules read the search."""
    said_query, shown_query = reads(reading, said=said, shown=shown)
    assert (said_query.topic if said_query else "") == said
    assert (shown_query.topic if shown_query else "") == shown
    assert all(q.note is None for q in (said_query, shown_query) if q)


def test_the_page_is_told_when_the_rules_had_to_help(answers, library):
    index(library)
    user = default_user()
    answers(None)
    found = search.search(user, said="talking about bitcoin")
    assert found["results"][0]["match"] > 80 and found["note"] == query.SIMPLE_RULES
    assert search.search(user, shown="a red hat")["note"] == query.SIMPLE_RULES
    assert search.search(user, said="?")["note"] is None
    # Next to another note, and not in its place.
    name_faces("Abdullah", "Anna")
    note = search.search(user, shown="Abdullah and Anna")["note"]
    assert "never recognised" in note and query.SIMPLE_RULES in note


def test_a_person_with_a_face(reads):
    (person,) = name_faces("Abdullah")
    reading = Reading("abdullah", ["shaadi", "marriage"], "wearing a white shirt")
    said, shown = reads(reading, shown="jaha abdullah safed shirt me shaadi ki baat kr rha")
    assert said.people == shown.people == [{person}]
    assert (said.topic, said.also) == ("shaadi", ["marriage"])
    assert shown.topic == "wearing a white shirt"
    # Typed under Shown, so they must be on screen.
    said, shown = reads(Reading("abdullah", ["shaadi"], ""), shown="abdullah shaadi ki baat")
    assert (said.topic, shown.topic, shown.who) == ("shaadi", "", "Abdullah")
    # Only what they wear, typed under Said.
    said, shown = reads(Reading("abdullah", [], "in a black shirt"), said="abdullah kaali shirt me")
    assert (said, shown.topic, shown.people) == (None, "in a black shirt", [{person}])


def test_a_person_the_model_does_not_know(reads):
    """The model never hears whose faces are saved, so "papa" is no name for it."""
    (papa,) = name_faces("Papa")
    said, _ = reads(Reading("", ["cricket"], ""), said="papa talking about cricket")
    assert (said.topic, said.people) == ("cricket", [{papa}])
    _, shown = reads(Reading("papa", [], "papa wearing a hat"), shown="papa topi me")
    assert (shown.topic, shown.people) == ("wearing a hat", [{papa}])
    _, shown = reads(Reading("", [], "papa wearing a hat"), shown="Papa topi me")
    assert (shown.topic, shown.people) == ("wearing a hat", [{papa}])
    # But not when it is what they talk about.
    said, _ = reads(Reading("", ["papa ka ghar"], ""), said="jaha papa ka ghar ki baat ho")
    assert (said.topic, said.people) == ("papa ka ghar", [])


def test_two_people(reads):
    abdullah, anna = name_faces("Abdullah", "Anna")
    reading = Reading("Abdullah, Anna", ["cricket"], "a red dress")
    said, shown = reads(reading, said="Abdullah talking about cricket", shown="Anna in a red dress")
    assert (said.people, shown.people) == ([{abdullah}], [{anna}])
    # The clothes in the other box belong to the only person who is named.
    reading = Reading("Abdullah", ["cricket"], "a red shirt")
    said, shown = reads(reading, said="Abdullah talking about cricket", shown="red shirt")
    assert said.people == shown.people == [{abdullah}]
    reading = Reading("Abdullah, Anna", [], "wearing a hat")
    assert reads(reading, shown="Abdullah or Anna wearing a hat")[1].people == [{abdullah, anna}]
    assert reads(reading, shown="Abdullah,Anna wearing hats")[1].people == [{abdullah}, {anna}]
    _, shown = reads(Reading("Abdullah, Salman", [], "hats"), shown="Abdullah and Salman in hats")
    assert shown.people == [{abdullah}]
    assert shown.note == "No face is named “Salman”, so this only looked for Abdullah."
    for typed in ("Abdullah and Anna", "Abdullah or Anna", "Abdullah aur Anna"):
        reading = Reading(typed, ["cricket"], "")
        assert reads(reading, said=f"{typed} talking about cricket")[0].note is None
    # Named in both boxes, or once more in the topic.
    reading = Reading("Anna", ["Anna"], "a red dress")
    _, shown = reads(reading, said="Anna", shown="Anna in a red dress")
    assert (shown.people, shown.note) == ([{anna}], None)
    reading = Reading("Abdullah", ["Abdullah's father"], "")
    said, _ = reads(reading, said="Abdullah talking about Abdullah's father")
    assert (said.people, said.note) == ([{abdullah}], None)
    assert said.who == "Abdullah"
    # Nothing in a box is dropped.
    assert reads(Reading("Anna", [], "a hat"), said="Anna", shown="Anna in a hat")[0] is not None


def test_clothes_of_somebody_without_a_face(reads):
    """Max Amini has no saved face, but that does not make it Abdullah's shirt."""
    add_video("Max-Amini.mp4", "so Max Amini is here")
    name_faces("Abdullah")
    reading = Reading("Abdullah, Max Amini", ["cricket"], "a red shirt")
    text = "Max Amini in a red shirt"
    _, shown = reads(reading, said="Abdullah talking about cricket", shown=text)
    assert (shown.people, shown.note) == ([], None)
    assert max(v.strength for v in shown.videos.values()) == 1


@pytest.mark.parametrize(
    ("name", "typed", "reading"),
    [
        ("Sunny", "sunny beach", Reading("", [], "a sunny beach")),
        ("Rose", "red rose on a table", Reading("", [], "a red rose on a table")),
        ("Khushi", "shaadi me khushi se dance", Reading("", [], "happy dancing at a wedding")),
    ],
)
def test_an_ordinary_word_is_no_person(reads, name, typed, reading):
    (person,) = name_faces(name)
    _, shown = reads(reading, shown=typed)
    assert (shown.people, shown.topic) == ([], reading.shown)
    assert "Write a name with a capital letter" in shown.note
    _, shown = reads(reading, shown=typed.replace(name.lower(), name))
    assert shown.people == [{person}]


def test_wala_is_no_person(reads):
    name_faces("Sidhu Moose Wala")
    text = "laal topi wala aadmi barish ke bare me bol raha"
    said, shown = reads(Reading("", ["barish"], "a man in a red hat"), said=text)
    assert said.people == shown.people == []
    assert said.note is shown.note is None


def test_every_wording_is_looked_for(answers, library):
    """The video says "bitcoin". The search has another word for it, and the model knows both."""
    index(library)
    assert find(said="sikka")[0]["match"] < 40
    answers(Reading("", ["sikka", "bitcoin"], ""))
    best = find(said="sikka")[0]
    assert (best["start"], best["match"] >= 80) == (0, True)
