import asyncio

import pytest
from fastapi.testclient import TestClient

from app.jobs import queue
from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def work_through_the_list():
    async def run():
        async with queue.open_async():
            await queue.run_worker_async(wait=False, install_signal_handlers=False)

    asyncio.run(run())


def test_add_folder_index_search_play_remove(client, library):
    assert client.post("/api/sources", json={"folder": str(library)}).status_code == 201
    work_through_the_list()

    data = client.get("/api/library").json()
    assert [v["status"] for v in data["videos"]] == ["done"]

    hit = client.get("/api/search", params={"said": "bitcoin"}).json()["results"][0]
    assert hit["match"] >= 80
    assert client.get(f"/api/frames/{hit['frame_id']}").headers["content-type"] == "image/jpeg"

    url = f"/api/videos/{hit['video_id']}/clip?start=5"
    assert client.get(url).content[4:8] == b"ftyp"
    part = client.get(url, headers={"Range": "bytes=0-99"})
    assert (part.status_code, len(part.content)) == (206, 100)

    client.delete(f"/api/sources/{data['sources'][0]['id']}")
    assert client.get("/api/library").json() == {"sources": [], "videos": []}
    assert (library / "VID_001.mp4").is_file()


def test_video_file_gone(client, library):
    client.post("/api/sources", json={"folder": str(library)})
    work_through_the_list()
    (library / "VID_001.mp4").unlink()
    assert client.get("/api/videos/1/clip?start=0").status_code == 410


def test_bad_requests(client, tmp_path):
    assert client.post("/api/sources", json={"folder": str(tmp_path / "no")}).status_code == 400
    assert client.post("/api/sources", json={"folder": "relative"}).status_code == 400
    assert client.get("/api/search").status_code == 400
    assert client.get("/api/frames/999").status_code == 404
    assert client.get("/api/videos/999/clip?start=0").status_code == 404


def test_other_websites_cannot_use_the_api(client):
    assert client.get("/api/library", headers={"Host": "evil.example"}).status_code == 400
