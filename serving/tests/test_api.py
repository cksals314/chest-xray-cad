import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # lifespan 실행(모델 로드)
        yield c


def make_img(fmt="PNG"):
    buf = io.BytesIO()
    Image.new("L", (256, 256), 128).save(buf, format=fmt)
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy" and body["model_loaded"] is True


def test_predict_schema(client):
    r = client.post("/predict", files={"file": ("x.png", make_img(), "image/png")})
    assert r.status_code == 200
    b = r.json()
    assert set(b["predictions"]) == set(config.DISEASES)
    assert all(0 <= p <= 1 for p in b["predictions"].values())
    assert b["top1_disease"] in config.DISEASES
    assert b["gradcam_heatmap"].startswith("data:image/png;base64,")
    assert isinstance(b["inference_time_ms"], int)


def test_predict_jpeg(client):
    r = client.post("/predict", files={"file": ("x.jpg", make_img("JPEG"), "image/jpeg")})
    assert r.status_code == 200


def test_invalid_content_type(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_corrupt_image(client):
    r = client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400
