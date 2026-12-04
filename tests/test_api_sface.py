from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as service
from app.config import Settings, get_settings
from app.embedder import ModelUnavailableError
from app.sface_embedder import SFACE_SHA256, YUNET_FILENAME, SFaceEmbedder


@pytest.fixture
def sface_client(monkeypatch, tmp_path):
    monkeypatch.setenv("EMBEDDING_AUTH_TOKEN", "test-token")
    monkeypatch.setenv("DEFAULT_ENGINE", "mobilefacenet")
    monkeypatch.setenv("SFACE_ROOT", str(tmp_path / "missing-models"))
    monkeypatch.setenv("EMBEDDING_SAVE_CROPS_DIR", str(tmp_path / "crops"))
    def load_mobilefacenet(embedder):
        embedder._interpreter = object()

    def load_insightface(embedder):
        embedder._app = object()
        embedder._rec_model = object()

    monkeypatch.setattr(service.FaceEmbedder, "load", load_mobilefacenet)
    monkeypatch.setattr(service.InsightFaceEmbedder, "load", load_insightface)
    get_settings.cache_clear()
    try:
        with TestClient(service.app) as client:
            yield client
    finally:
        get_settings.cache_clear()


def request_embedding(client, image_bytes, **fields):
    return client.post(
        "/v1/embeddings",
        headers={"Authorization": "Bearer test-token"},
        files={"image": ("fixture.jpg", image_bytes, "image/jpeg")},
        data={"engine": "sface", **fields},
    )


def test_missing_models_and_request_errors(sface_client, blank_image_bytes):
    health = sface_client.get("/health").json()
    assert health["defaultEngine"] == "mobilefacenet"
    assert health["engines"]["mobilefacenet"]["ok"] is True
    assert health["engines"]["insightface"]["ok"] is True
    assert set(health["engines"]) == {"mobilefacenet", "insightface", "sface"}
    assert health["engines"]["sface"] == {
        "ok": False, "modelVersion": 1, "embeddingDim": 128, "modelSha256": ""
    }

    response = request_embedding(sface_client, blank_image_bytes)
    assert (response.status_code, response.json()["code"]) == (503, "MODEL_UNAVAILABLE")

    response = request_embedding(sface_client, blank_image_bytes, detectFace="false")
    assert (response.status_code, response.json()["code"]) == (400, "INVALID_REQUEST")

    response = request_embedding(sface_client, b"")
    assert (response.status_code, response.json()["code"]) == (400, "INVALID_IMAGE")


@pytest.fixture
def fake_models(sface_client, monkeypatch):
    opencv = pytest.importorskip("cv2")
    face = np.array(
        [50, 80, 120, 160, 80, 110, 150, 110, 115, 145, 85, 180, 145, 180, 0.99],
        dtype=np.float32,
    )
    detector = Mock()
    detector.detect.return_value = (1, np.array([face]))
    recognizer = Mock()
    recognizer.feature.return_value = np.ones((1, 128), dtype=np.float32)
    monkeypatch.setattr(service._sface, "_models", (opencv, detector, recognizer))
    return SimpleNamespace(face=face, detector=detector, recognizer=recognizer)


def test_embedding_and_readiness(sface_client, fake_models, blank_image_bytes, tmp_path):
    response = request_embedding(sface_client, blank_image_bytes)
    assert response.status_code == 200
    data = response.json()["data"]
    assert (data["engine"], data["modelVersion"], data["embeddingDim"]) == ("sface", 1, 128)
    assert len(data["vector"]) == 128
    assert np.isfinite(data["vector"]).all()
    assert np.linalg.norm(data["vector"]) == pytest.approx(1.0)
    assert data["face"] == {
        "detector": "yunet",
        "boundingBox": {"x": 50, "y": 60, "width": 120, "height": 120},
    }

    (detector_input,), _ = fake_models.detector.detect.call_args
    (original, detection), _ = fake_models.recognizer.alignCrop.call_args
    assert detector_input.shape == (320, 320, 3)
    assert original.shape == (240, 320, 3)
    expected = fake_models.face.copy()
    expected[1:14:2] *= 0.75
    np.testing.assert_array_equal(detection, expected)
    assert not (tmp_path / "crops").exists()

    assert sface_client.get("/health").json()["engines"]["sface"] == {
        "ok": True, "modelVersion": 1, "embeddingDim": 128, "modelSha256": SFACE_SHA256
    }


@pytest.mark.parametrize(
    ("case", "status", "code"),
    [
        ("empty", 400, "NO_FACE"),
        ("multiple", 400, "MULTIPLE_FACES"),
        ("small", 422, "FACE_TOO_SMALL"),
    ],
)
def test_face_errors(sface_client, fake_models, blank_image_bytes, case, status, code):
    face = fake_models.face
    detections = {"empty": None, "multiple": np.array([face, face])}
    if case == "small":
        face[2] = 15
        detections["small"] = np.array([face])
    fake_models.detector.detect.return_value = (1, detections[case])

    response = request_embedding(sface_client, blank_image_bytes)
    assert (response.status_code, response.json()["code"]) == (status, code)
    fake_models.recognizer.alignCrop.assert_not_called()


@pytest.mark.parametrize("feature", [np.zeros(128), np.full(128, np.nan), np.ones(127)])
def test_invalid_features(sface_client, fake_models, feature):
    fake_models.recognizer.feature.return_value = feature
    with pytest.raises(ModelUnavailableError, match="invalid embedding"):
        service._sface.embed_from_image(Image.new("RGB", (320, 320)))


def test_packaged_models(settings):
    pytest.importorskip("cv2")
    embedder = SFaceEmbedder(settings)
    embedder.load()
    assert embedder.available



def test_checksum_mismatch(tmp_path):
    (tmp_path / YUNET_FILENAME).write_bytes(b"unexpected artifact")
    embedder = SFaceEmbedder(Settings(sface_root=str(tmp_path)))
    with pytest.raises(ModelUnavailableError, match="Checksum mismatch"):
        embedder.load()
    assert not embedder.available
