"""Tests use their own database (shotfinder_test), a temporary data folder and fake models.

To run two parts at the same time, give one of them TEST_DATABASE=shotfinder_test_2."""

import os
import subprocess
from pathlib import Path

import numpy as np
import psycopg
import pytest

from app import config

TEST_DATABASE = os.environ.get("TEST_DATABASE", "shotfinder_test")
assert TEST_DATABASE.startswith("shotfinder_test")


def _test_database_url() -> str:
    url = config.Settings().database_url
    admin = psycopg.connect(url, autocommit=True)
    if not admin.execute(
        "SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DATABASE,)
    ).fetchone():
        admin.execute(f"CREATE DATABASE {TEST_DATABASE}")
    admin.close()
    return url.rsplit("/", 1)[0] + "/" + TEST_DATABASE


# Set before the app is imported, so nothing can reach the real database.
os.environ["DATABASE_URL"] = _test_database_url()
# A test must never download a model.
os.environ["HF_HUB_OFFLINE"] = "1"
# And never ask Google.
os.environ["GEMINI_API_KEY"] = ""
config.get_settings.cache_clear()

from app import faces, indexer, setup_db
from app.db import connect
from app.models import registry
from app.models.base import Face, SpeechSegment

WORDS = ["bitcoin", "mountain", "police", "red", "blue"]


def fake_vector(text: str) -> np.ndarray:
    v = np.array([float(w in text.lower()) for w in WORDS] + [0.01], dtype=np.float32)
    return v / np.linalg.norm(v)


class FakeSpeech:
    calls = 0

    @staticmethod
    def listen(audio: Path):
        assert audio.stat().st_size > 1000
        FakeSpeech.calls += 1
        yield SpeechSegment(0.0, 3.0, "talking about bitcoin", 0.9)
        yield SpeechSegment(3.0, 9.5, "nothing here", 0.9)
        yield SpeechSegment(9.5, 11.0, "nothing here", 0.9)
        yield SpeechSegment(14.0, 18.0, "हुंज़ा mountain", 0.9)


class FakeText:
    name = "bge_m3:Xenova/bge-m3"

    def embed_texts(self, texts):
        return np.stack([fake_vector(t) for t in texts])

    def embed_query(self, query):
        return fake_vector(query)


class FakeImages:
    name = "siglip2:onnx-community/siglip2-base-patch16-256-ONNX"

    def embed_images(self, images):
        out = []
        for image in images:
            r, _, b = np.asarray(image.convert("RGB"), dtype=float).mean(axis=(0, 1))
            out.append(fake_vector("red" if r > b else "blue"))
        return np.stack(out)

    def embed_query(self, query):
        return fake_vector(query)


class FakeFaceFinder:
    """One face in every picture."""

    def find(self, image):
        points = np.array([[120, 60], [140, 60], [130, 72], [122, 84], [138, 84]], dtype=float)
        return [Face((105.0, 40.0, 50.0, 60.0), points, 0.9)]


class FakeRecognizer:
    """Somebody else in the red pictures than in the blue ones."""

    def embed_faces(self, images):
        out = []
        for image in images:
            r, _, b = np.asarray(image.convert("RGB"), dtype=float).mean(axis=(0, 1))
            out.append([1.0, 0.0] if r > b else [0.0, 1.0])
        return np.array(out, dtype=np.float32)


class FakeChecker:
    """Very sure when a searched word is in the text, very sure of the opposite when not."""

    def check(self, query, texts):
        words = query.lower().split()
        return [8.0 if any(w in t.lower() for w in words) else -8.0 for t in texts]


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    setup_db.main()
    with connect() as conn:
        assert conn.execute("SELECT current_database() AS d").fetchone()["d"] == TEST_DATABASE
        conn.execute(
            "TRUNCATE sources, videos, people, procrastinate_jobs RESTART IDENTITY CASCADE"
        )
    monkeypatch.setattr(config.get_settings(), "data_dir", tmp_path / "data")
    monkeypatch.setattr(indexer.speech, "listen", FakeSpeech.listen)
    monkeypatch.setattr(registry, "search_reader", lambda: None)
    monkeypatch.setattr(registry, "text_embedder", lambda: FakeText())
    monkeypatch.setattr(registry, "image_embedder", lambda: FakeImages())
    monkeypatch.setattr(registry, "match_checker", lambda: FakeChecker())
    monkeypatch.setattr(registry, "face_finder", lambda: FakeFaceFinder())
    monkeypatch.setattr(registry, "face_recognizer", lambda: FakeRecognizer())
    monkeypatch.setattr(faces, "sharpness", lambda face: 0.3)
    monkeypatch.setattr(registry, "release_models", lambda: None)
    FakeSpeech.calls = 0


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory) -> Path:
    """20 seconds: a red picture, then a blue one, with a tone as sound."""
    out = tmp_path_factory.mktemp("video") / "VID_001.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "color=red:s=320x180:r=10:d=10",
         "-f", "lavfi", "-i", "color=blue:s=320x180:r=10:d=10",
         "-f", "lavfi", "-i", "sine=440:d=20",
         "-filter_complex", "[0][1]concat=n=2[v]", "-map", "[v]", "-map", "2",
         "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)],
        check=True,
    )  # fmt: skip
    return out


@pytest.fixture
def library(tmp_path, sample_video) -> Path:
    folder = tmp_path / "videos"
    folder.mkdir()
    (folder / "VID_001.mp4").write_bytes(sample_video.read_bytes())
    return folder
