"""Same crop embedded twice → cosine ≈ 1; dim and L2 checks."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from app.embedder import FaceEmbedder, preprocess_face
from tests.conftest import assert_unit_l2, cosine


def test_preprocess_shape():
    img = Image.fromarray(
        np.zeros((200, 150, 3), dtype=np.uint8), mode="RGB"
    )
    batch = preprocess_face(img, 112)
    assert batch.shape == (1, 112, 112, 3)
    assert batch.dtype == np.float32
    assert batch.min() >= -1.01
    assert batch.max() <= 1.01


def test_self_embed_cosine(embedder: FaceEmbedder, face_crop_bytes: bytes):
    img = Image.open(io.BytesIO(face_crop_bytes)).convert("RGB")
    v1 = embedder.embed(img)
    v2 = embedder.embed(img)

    assert v1.shape == (192,)
    assert v2.shape == (192,)
    assert_unit_l2(v1)
    assert_unit_l2(v2)
    assert cosine(v1, v2) >= 0.99


def test_model_sha_matches_notice(embedder: FaceEmbedder):
    expected = (
        "8005cc62938e041dc2dc2e766e594ca3ce844fca4f4907bc996ad9177015a143"
    )
    assert embedder.model_sha256 == expected
