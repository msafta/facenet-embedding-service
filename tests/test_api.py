"""HTTP API tests for /health and /v1/embeddings (MobileFaceNet default)."""

from __future__ import annotations

import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Auth token must be set before app settings are cached.
os.environ["EMBEDDING_AUTH_TOKEN"] = "test-token"
os.environ.setdefault("DEFAULT_ENGINE", "mobilefacenet")

from app.config import get_settings  # noqa: E402
from app.embedder import l2_normalize  # noqa: E402
from app.main import app  # noqa: E402

get_settings.cache_clear()


@pytest.fixture
def client():
    get_settings.cache_clear()
    with TestClient(app) as c:
        yield c


def _auth_headers() -> dict[str, str]:
    return {"Authorization": "Bearer test-token"}


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["modelVersion"] == 1
    assert body["embeddingDim"] == 192
    assert body["modelSha256"].startswith("8005cc62")
    assert body["defaultEngine"] == "mobilefacenet"
    assert "mobilefacenet" in body["engines"]
    assert "insightface" in body["engines"]
    assert body["engines"]["mobilefacenet"]["ok"] is True
    assert body["engines"]["mobilefacenet"]["embeddingDim"] == 192


def test_embeddings_requires_auth(client: TestClient, face_crop_bytes: bytes):
    r = client.post(
        "/v1/embeddings",
        files={"image": ("face.jpg", face_crop_bytes, "image/jpeg")},
        data={"detectFace": "false"},
    )
    assert r.status_code == 401


def test_embeddings_detect_false(client: TestClient, face_crop_bytes: bytes):
    r = client.post(
        "/v1/embeddings",
        headers=_auth_headers(),
        files={"image": ("face.jpg", face_crop_bytes, "image/jpeg")},
        data={"employeeId": "emp-1", "detectFace": "false"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["success"] is True
    data = body["data"]
    assert data["employeeId"] == "emp-1"
    assert data["engine"] == "mobilefacenet"
    assert data["modelVersion"] == 1
    assert data["embeddingDim"] == 192
    assert len(data["vector"]) == 192
    vec = np.array(data["vector"], dtype=np.float32)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3
    assert data["face"] is None


def test_embeddings_self_cosine(client: TestClient, face_crop_bytes: bytes):
    def embed_once():
        r = client.post(
            "/v1/embeddings",
            headers=_auth_headers(),
            files={"image": ("face.jpg", face_crop_bytes, "image/jpeg")},
            data={"detectFace": "false"},
        )
        assert r.status_code == 200
        return np.array(r.json()["data"]["vector"], dtype=np.float32)

    a = l2_normalize(embed_once())
    b = l2_normalize(embed_once())
    assert float(np.dot(a, b)) >= 0.99


def test_invalid_engine(client: TestClient, face_crop_bytes: bytes):
    r = client.post(
        "/v1/embeddings",
        headers=_auth_headers(),
        files={"image": ("face.jpg", face_crop_bytes, "image/jpeg")},
        data={"detectFace": "false", "engine": "arcface"},
    )
    assert r.status_code == 400
    assert r.json()["code"] == "INVALID_ENGINE"


def test_invalid_image(client: TestClient):
    r = client.post(
        "/v1/embeddings",
        headers=_auth_headers(),
        files={"image": ("bad.bin", b"not-an-image", "application/octet-stream")},
        data={"detectFace": "false"},
    )
    assert r.status_code == 400
    assert r.json()["code"] == "INVALID_IMAGE"


def test_no_face(client: TestClient, blank_image_bytes: bytes):
    r = client.post(
        "/v1/embeddings",
        headers=_auth_headers(),
        files={"image": ("blank.jpg", blank_image_bytes, "image/jpeg")},
        data={"detectFace": "true"},
    )
    assert r.status_code == 400
    assert r.json()["code"] == "NO_FACE"


def test_exif_orientation_applied(client: TestClient):
    """Landscape pixels saved with EXIF orientation=6 (rotate 90 CW)."""
    base = Image.new("RGB", (120, 80), color=(200, 100, 50))
    for x in range(20):
        for y in range(10):
            base.putpixel((x, y), (0, 255, 0))

    buf = io.BytesIO()
    exif = base.getexif()
    exif[274] = 6  # Orientation: rotate 90 CW
    base.save(buf, format="JPEG", exif=exif, quality=95)
    raw = buf.getvalue()

    from app.image_io import decode_image

    decoded = decode_image(raw)
    assert decoded.size == (80, 120)

    r = client.post(
        "/v1/embeddings",
        headers=_auth_headers(),
        files={"image": ("oriented.jpg", raw, "image/jpeg")},
        data={"detectFace": "false"},
    )
    assert r.status_code == 200
    assert len(r.json()["data"]["vector"]) == 192
    assert r.json()["data"]["engine"] == "mobilefacenet"
