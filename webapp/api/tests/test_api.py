import importlib
import time

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_video


@pytest.fixture(scope="module")
def client(models_present):
    import app.main as main
    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


def wait(client, jid, timeout=300):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.5)
    raise TimeoutError


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["max_seconds"] == 60 and r["summary_budget"] == 0.15


def test_summarise_end_to_end(client, clip20, tmp_path):
    with open(clip20, "rb") as f:
        r = client.post("/api/jobs", files={"file": ("clip.mp4", f, "video/mp4")})
    assert r.status_code == 202
    job = wait(client, r.json()["id"])
    assert job["status"] == "done", job
    res = job["result"]
    assert 0 < res["summary_seconds"] <= 0.15 * res["input_seconds"] + 0.05
    assert len(res["keyframes_final"]) == 10
    v = client.get(f"/api/jobs/{job['id']}/video")
    assert v.status_code == 200 and v.headers["content-type"] == "video/mp4" and len(v.content) > 1000
    out = tmp_path / "s.mp4"
    out.write_bytes(v.content)
    from app.video import probe
    info = probe(out)
    assert abs(info.duration - res["summary_seconds"]) < 0.5 and info.has_audio


def test_video_without_audio(client, tmp_path):
    p = make_video(tmp_path / "silent.mp4", 10, audio=False)
    with open(p, "rb") as f:
        r = client.post("/api/jobs", files={"file": ("silent.mp4", f, "video/mp4")})
    assert r.status_code == 202
    assert wait(client, r.json()["id"])["status"] == "done"


def test_rejects_long_video(client, tmp_path):
    p = make_video(tmp_path / "long.mp4", 75, audio=False)
    with open(p, "rb") as f:
        r = client.post("/api/jobs", files={"file": ("long.mp4", f, "video/mp4")})
    assert r.status_code == 422 and "limit is 60" in r.json()["detail"]


def test_rejects_short_and_non_video(client, tmp_path):
    p = make_video(tmp_path / "short.mp4", 3, audio=False)
    with open(p, "rb") as f:
        assert client.post("/api/jobs", files={"file": ("short.mp4", f, "video/mp4")}).status_code == 422
    junk = tmp_path / "x.mp4"
    junk.write_bytes(b"not a video" * 100)
    with open(junk, "rb") as f:
        assert client.post("/api/jobs", files={"file": ("x.mp4", f, "video/mp4")}).status_code == 422
    with open(junk, "rb") as f:
        assert client.post("/api/jobs", files={"file": ("x.txt", f, "text/plain")}).status_code == 415


def test_unknown_job(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/video").status_code == 404
