from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import Settings, sha256_file
from app.detector import (
    FaceTooSmallError,
    MultipleFacesError,
    NoFaceError,
)
from app.embedder import ModelUnavailableError, l2_normalize

logger = logging.getLogger("asphaltos.embedding.insightface")

RECOGNITION_ONNX = "w600k_mbf.onnx"
EXPECTED_RECOGNITION_SHA256 = (
    "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
)


class InsightFaceEmbedder:
    """Locked buffalo_s pack: SCRFD detect + landmark align + w600k_mbf recognition."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pack_dir = Path(settings.insightface_root)
        self.model_sha256: str = ""
        self.embedding_dim: int = settings.insightface_embedding_dim
        self._app = None
        self._rec_model = None

    @property
    def available(self) -> bool:
        return self._app is not None and self._rec_model is not None

    def load(self) -> None:
        if not self.pack_dir.is_dir():
            raise ModelUnavailableError(
                f"InsightFace pack directory not found: {self.pack_dir}"
            )

        rec_path = self.pack_dir / RECOGNITION_ONNX
        if not rec_path.is_file():
            raise ModelUnavailableError(f"Recognition ONNX missing: {rec_path}")

        self.model_sha256 = sha256_file(rec_path)
        if self.model_sha256.lower() != EXPECTED_RECOGNITION_SHA256:
            logger.warning(
                "w600k_mbf.onnx SHA-256 mismatch: got %s expected %s",
                self.model_sha256,
                EXPECTED_RECOGNITION_SHA256,
            )

        try:
            from insightface.app import FaceAnalysis
            from insightface.model_zoo import get_model
        except ImportError as exc:
            raise ModelUnavailableError(
                f"insightface/onnxruntime not installed: {exc}"
            ) from exc

        # FaceAnalysis resolves models at {root}/models/{name}/
        # Pack lives at .../models/buffalo_s → root must be the parent of "models".
        root, name = self._face_analysis_root_and_name()
        expected_dir = Path(root) / "models" / name
        if expected_dir.resolve() != self.pack_dir.resolve():
            raise ModelUnavailableError(
                f"InsightFace layout mismatch: expected pack at {expected_dir}, "
                f"got {self.pack_dir}. Set INSIGHTFACE_ROOT to .../models/buffalo_s"
            )

        try:
            app = FaceAnalysis(
                name=name,
                root=root,
                allowed_modules=["detection", "recognition"],
            )
            # ctx_id=-1 → CPU
            app.prepare(ctx_id=-1, det_size=(640, 640))
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailableError(
                f"FaceAnalysis failed to load locked pack: {exc}"
            ) from exc

        try:
            rec = get_model(str(rec_path))
            if rec is None:
                raise ModelUnavailableError(f"Failed to load {rec_path}")
            rec.prepare(ctx_id=-1)
        except ModelUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailableError(
                f"Recognition model failed to load: {exc}"
            ) from exc

        self._app = app
        self._rec_model = rec
        self.embedding_dim = self.settings.insightface_embedding_dim
        logger.info(
            "Loaded InsightFace pack=%s root=%s dim=%s sha256=%s…",
            name,
            root,
            self.embedding_dim,
            self.model_sha256[:12],
        )

    def _face_analysis_root_and_name(self) -> tuple[str, str]:
        """
        Map INSIGHTFACE_ROOT (pack directory .../models/buffalo_s) to FaceAnalysis args.

        insightface looks up: {root}/models/{name}/*.onnx
        """
        pack = self.pack_dir.resolve()
        name = self.settings.insightface_pack_name
        if pack.name != name:
            raise ModelUnavailableError(
                f"INSIGHTFACE_ROOT must end with '{name}', got {pack}"
            )
        if pack.parent.name != "models":
            raise ModelUnavailableError(
                f"Expected .../models/{name}, got {pack}"
            )
        root = str(pack.parent.parent)
        return root, name

    def embed_from_image(
        self,
        image: Image.Image,
        *,
        detect_face: bool = True,
    ) -> tuple[np.ndarray, dict | None]:
        """
        Returns (L2 vector, face_meta_or_none).

        detect_face=True: pack detector + landmark align (do not use MediaPipe).
        detect_face=False: treat whole image as an aligned face crop → 112×112 BGR.
        """
        if not self.available:
            raise ModelUnavailableError("InsightFace model is not loaded")

        import cv2

        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if detect_face:
            assert self._app is not None
            faces = self._app.get(bgr)
            if not faces:
                raise NoFaceError("No face detected")
            if len(faces) > 1:
                raise MultipleFacesError(
                    f"Expected one face, found {len(faces)}"
                )
            face = faces[0]
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            if w < self.settings.min_face_size or h < self.settings.min_face_size:
                raise FaceTooSmallError(
                    f"Face too small ({w}x{h}); min={self.settings.min_face_size}"
                )

            # Prefer pack-normalized embedding when present
            if getattr(face, "normed_embedding", None) is not None:
                vector = np.asarray(face.normed_embedding, dtype=np.float32)
            elif getattr(face, "embedding", None) is not None:
                vector = l2_normalize(np.asarray(face.embedding, dtype=np.float32))
            else:
                raise ModelUnavailableError("InsightFace face has no embedding")

            vector = l2_normalize(vector)
            if int(vector.shape[0]) != self.embedding_dim:
                # Some builds report dim from settings; accept model output dim
                self.embedding_dim = int(vector.shape[0])

            face_meta = {
                "x": x1,
                "y": y1,
                "width": w,
                "height": h,
                "detector": "insightface",
            }
            return vector, face_meta

        # Pre-cropped / aligned face: recognition only
        assert self._rec_model is not None
        size = self.settings.input_size
        resized = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
        feat = self._rec_model.get_feat(resized)
        if feat is None:
            raise ModelUnavailableError("InsightFace recognition returned empty feature")
        vector = l2_normalize(np.asarray(feat, dtype=np.float32).reshape(-1))
        if int(vector.shape[0]) != self.settings.insightface_embedding_dim:
            self.embedding_dim = int(vector.shape[0])
        return vector, None

    def close(self) -> None:
        self._app = None
        self._rec_model = None
