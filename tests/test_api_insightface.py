"""InsightFace buffalo_s engine tests (skip if pack / deps unavailable)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ["EMBEDDING_AUTH_TOKEN"] = "test-token"
os.environ.setdefault("DEFAULT_ENGINE", "mobilefacenet")

from app.config import Settings, get_settings  # noqa: E402
from app.embedder import l2_normalize  # noqa: E402
from app.insightface_embedder import InsightFaceEmbedder  # noqa: E402
from app.main import app  # noqa: E402

get_settings.cache_clear()

PACK = Path(__file__).resolve().parent.parent / "models" / "buffalo_s"
RECOGNITION = PACK / "w600k_mbf.onnx"


def _pack_ready() -> bool:
    return RECOGNITION.is_file()


@pytest.fixture
def client():
    get_settings.cache_clear()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def insightface_embedder() -> InsightFaceEmbedder:
    if not _pack_ready():
        pytest.skip("models/buffalo_s not present")
    settings = Settings(embedding_auth_token="test-token")
    emb = InsightFaceEmbedder(settings)
    try:
        emb.load()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"InsightFace unavailable: {exc}")
    if not emb.available:
        pytest.skip("InsightFace not available")
    return emb


def _auth_headers() -> dict[str, str]:
    return {"Authorization": "Bearer test-token"}


def test_insightface_self_cosine_crop(insightface_embedder: InsightFaceEmbedder):
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 200, size=(112, 112, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    a, _ = insightface_embedder.embed_from_image(img, detect_face=False)
    b, _ = insightface_embedder.embed_from_image(img, detect_face=False)
    assert a.shape[0] == 512 or a.shape[0] == insightface_embedder.embedding_dim
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-3
    assert float(np.dot(l2_normalize(a), l2_normalize(b))) >= 0.99


def test_api_insightface_detect_false(client: TestClient, face_crop_bytes: bytes):
    if not _pack_ready():
        pytest.skip("models/buffalo_s not present")

    r = client.post(
        "/v1/embeddings",
        headers=_auth_headers(),
        files={"image": ("face.jpg", face_crop_bytes, "image/jpeg")},
        data={"detectFace": "false", "engine": "insightface", "employeeId": "emp-if"},
    )
    if r.status_code == 503:
        pytest.skip(f"InsightFace not loaded in app lifespan: {r.text}")
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["engine"] == "insightface"
    assert data["modelVersion"] == 2
    assert data["embeddingDim"] == len(data["vector"])
    assert data["embeddingDim"] >= 128
    vec = np.array(data["vector"], dtype=np.float32)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3


def test_health_lists_insightface(client: TestClient):
    body = client.get("/health").json()
    assert "insightface" in body["engines"]
    # ok may be false if deps missing; structure must exist
    assert "embeddingDim" in body["engines"]["insightface"]
    assert "modelVersion" in body["engines"]["insightface"]
