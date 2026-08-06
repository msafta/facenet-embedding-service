from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.config import Settings, get_settings
from app.embedder import FaceEmbedder, l2_normalize, preprocess_face


@pytest.fixture(scope="session")
def settings() -> Settings:
    get_settings.cache_clear()
    s = Settings(
        embedding_auth_token="test-token",
        embedding_model_version=1,
    )
    get_settings.cache_clear()
    # Force settings used by app to match via env override in api tests
    return s


@pytest.fixture(scope="session")
def embedder(settings: Settings) -> FaceEmbedder:
    emb = FaceEmbedder(settings)
    try:
        emb.load()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"TFLite model unavailable in this environment: {exc}")
    return emb


@pytest.fixture
def face_crop_bytes() -> bytes:
    """Synthetic RGB crop (no detector required)."""
    rng = np.random.default_rng(42)
    arr = rng.integers(40, 220, size=(160, 160, 3), dtype=np.uint8)
    # Soft center blob so resize is stable
    yy, xx = np.ogrid[:160, :160]
    mask = ((xx - 80) ** 2 + (yy - 70) ** 2) < 45**2
    arr[mask] = [180, 140, 120]
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@pytest.fixture
def blank_image_bytes() -> bytes:
    img = Image.new("RGB", (320, 240), color=(30, 30, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = l2_normalize(a)
    b = l2_normalize(b)
    return float(np.dot(a, b))


def assert_unit_l2(v: np.ndarray, tol: float = 1e-4) -> None:
    assert abs(float(np.linalg.norm(v)) - 1.0) < tol
