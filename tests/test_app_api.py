"""The JSON API the front end uses: validation and shapes."""
import io
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
pytest.importorskip("onnxruntime")
from PIL import Image  # noqa: E402

import app as webapp  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return webapp.app.test_client()


def png(color):
    buf = io.BytesIO()
    Image.new("RGB", (300, 400), color).save(buf, "PNG")
    buf.seek(0)
    return buf


def test_pages_and_health(client):
    r = client.get("/")
    assert r.status_code == 200 and b"makes or breaks your outfit" in r.data
    assert r.headers["Cache-Control"] == "no-cache"
    assert client.get("/static/examples/examples.json").status_code == 200
    h = client.get("/health").get_json()
    assert h["checkpoint_loaded"] and h["temperature"] > 0


def test_not_found_pages(client):
    r = client.get("/no-such-page")
    assert r.status_code == 404 and b"doesn't exist" in r.data
    r = client.get("/api/no-such-endpoint")
    assert r.status_code == 404 and r.get_json()["error"]


def test_embed_then_score(client):
    r = client.post("/api/embed", data={"images": [(png((200, 30, 30)), "a.png"), (png((20, 20, 160)), "b.png"), (png((240, 240, 240)), "c.png")]},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    out = r.get_json()["items"]
    assert len(out) == 3 and all(len(o["embedding"]) == 512 and o["color"].startswith("#") for o in out)
    emb = [o["embedding"] for o in out]
    s = client.post("/api/score", json={"embeddings": emb, "outfits": [[0, 1, 2], [0, 1], [2, 1]]}).get_json()["scores"]
    assert len(s) == 3 and all(0 <= x <= 100 for x in s)


@pytest.mark.parametrize("payload", [
    {"embeddings": [[0.1] * 512], "outfits": [[0, 0]]},                         # too few embeddings
    {"embeddings": [[0.1] * 512, [0.2] * 511], "outfits": [[0, 1]]},             # wrong size
    {"embeddings": [[0.1] * 512, [0.2] * 512], "outfits": [[0, 0]]},             # duplicate item
    {"embeddings": [[0.1] * 512, [0.2] * 512], "outfits": [[0, 5]]},             # index out of range
    {"embeddings": [[0.1] * 512, [0.2] * 512], "outfits": []},                   # nothing to score
    {"embeddings": [[0.1] * 512, ["x"] * 512], "outfits": [[0, 1]]},             # not numbers
])
def test_score_rejects_bad_input(client, payload):
    r = client.post("/api/score", json=payload)
    assert r.status_code == 400 and "error" in r.get_json()


def test_embed_rejects_non_images(client):
    r = client.post("/api/embed", data={"images": [(io.BytesIO(b"not an image"), "x.png")]}, content_type="multipart/form-data")
    assert r.status_code == 400
