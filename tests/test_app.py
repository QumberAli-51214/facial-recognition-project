import io

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import backend.main as api
from backend.recognizer import Recognizer
from src.loss import triplet_loss
from src.mining import STRATEGIES, mine_triplets
from src.model import FaceEmbeddingNet


def png(size=160):
    stream = io.BytesIO()
    Image.new("RGB", (size, size), (90, 100, 110)).save(stream, format="PNG")
    return stream.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    path = tmp_path_factory.mktemp("g") / "gallery.json"
    original = api.Recognizer
    api.Recognizer = lambda: Recognizer(path)     # never touch the real gallery
    with TestClient(api.app) as test_client:
        yield test_client
    api.Recognizer = original


def test_embeddings_loss_and_mining():
    vectors = FaceEmbeddingNet()(torch.randn(8, 3, 80, 80))
    assert vectors.shape == (8, 128)
    assert torch.allclose(vectors.norm(dim=1), torch.ones(8), atol=1e-5)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    for strategy in STRATEGIES:
        a, p, n = mine_triplets(vectors, labels, strategy)
        assert (labels[a] == labels[p]).all() and (labels[a] != labels[n]).all()
    zero = torch.zeros(1, 2)
    value = triplet_loss(zero, torch.tensor([[1.0, 0.0]]), torch.tensor([[0.5, 0.0]]), margin=0.2)
    assert value.item() == pytest.approx(1.0 - 0.25 + 0.2)


def test_pages_and_errors(client):
    for path in ("/", "/static/js/app.js", "/static/css/style.css", "/static/vendor/jquery.min.js", "/gallery", "/settings"):
        assert client.get(path).status_code == 200
    assert client.post("/recognize", files={"file": ("a.png", b"bad")}).status_code == 400
    assert client.post("/recognize", files={"file": ("a.png", png())}).json()["faces_detected"] == 0
    assert client.post("/enroll", data={"name": "A"}, files={"files": ("a.png", png())}).status_code == 400
    assert client.post("/recognize-video", files={"file": ("a.mp4", b"bad")}).status_code == 400
    assert client.post("/settings", json={"frame_stride": 9, "threshold": 1}).status_code == 422


def test_enrol_recognise_video_live(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api.recognizer, "detect", lambda rgb: [(20, 20, 100, 100)])
    files = [("files", ("a.png", png())), ("files", ("b.png", png()))]
    assert client.post("/enroll", data={"name": "Test"}, files=files).json()["samples"] == 2
    face = client.post("/recognize", files={"file": ("a.png", png())}).json()["results"][0]
    assert face["name"] == "Test" and face["distance"] < 0.01

    path = str(tmp_path / "clip.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 160))
    for _ in range(12):
        writer.write(np.full((160, 160, 3), 90, np.uint8))
    writer.release()
    with open(path, "rb") as stream:
        data = client.post("/recognize-video", files={"file": ("clip.mp4", stream.read())}).json()
    assert data["processed_frames"] == 4 and data["frames_read"] == 12

    with client.websocket_connect("/ws/live") as socket:
        processed = []
        for _ in range(4):
            socket.send_bytes(png())
            processed.append(socket.receive_json()["processed"])
    assert processed == [True, False, False, True]
    assert client.delete("/gallery/Test").status_code == 200
    assert client.delete("/gallery/Test").status_code == 404
