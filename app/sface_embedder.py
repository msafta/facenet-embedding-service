from __future__ import annotations

import math
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from app.config import Settings, sha256_file
from app.detector import FaceTooSmallError, MultipleFacesError, NoFaceError
from app.embedder import ModelUnavailableError
from app.schemas import BoundingBox, FaceInfo

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
SFACE_MODEL_VERSION = 1
SFACE_EMBEDDING_DIM = 128
DETECTOR_SIZE = 320


class SFaceEmbedder:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._models = None
        self._lock = Lock()

    @property
    def available(self) -> bool:
        return self._models is not None

    def load(self) -> None:
        root = Path(self._settings.sface_root)
        detector_path = root / YUNET_FILENAME
        recognizer_path = root / SFACE_FILENAME
        try:
            for path, expected in (
                (detector_path, YUNET_SHA256),
                (recognizer_path, SFACE_SHA256),
            ):
                if sha256_file(path) != expected:
                    raise ModelUnavailableError(f"Checksum mismatch: {path.name}")
        except OSError as exc:
            raise ModelUnavailableError(f"Unable to read SFace asset: {path.name}") from exc

        try:
            import cv2
        except (ImportError, OSError) as exc:
            raise ModelUnavailableError("Failed to import OpenCV for SFace") from exc

        try:
            detector = cv2.FaceDetectorYN.create(
                str(detector_path), "", (DETECTOR_SIZE, DETECTOR_SIZE), 0.85, 0.30, 5000
            )
            recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        except (AttributeError, cv2.error) as exc:
            raise ModelUnavailableError("Failed to initialize SFace") from exc
        self._models = cv2, detector, recognizer

    def embed_from_image(self, image: Image.Image) -> tuple[np.ndarray, FaceInfo]:
        models = self._models
        if models is None:
            raise ModelUnavailableError("SFace is not loaded")
        cv2, detector, recognizer = models
        width, height = image.size
        try:
            bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            resized = cv2.resize(
                bgr, (DETECTOR_SIZE, DETECTOR_SIZE), interpolation=cv2.INTER_LINEAR
            )
            with self._lock:
                _, faces = detector.detect(resized)
                if faces is None or len(faces) == 0:
                    raise NoFaceError("No face detected")
                if len(faces) > 1:
                    raise MultipleFacesError(f"Expected one face, found {len(faces)}")

                face = faces[0].copy()
                face[:14:2] *= width / DETECTOR_SIZE
                face[1:14:2] *= height / DETECTOR_SIZE
                box = self._bounding_box(face, width, height)
                if min(box.width, box.height) < self._settings.min_face_size:
                    raise FaceTooSmallError(
                        f"Face too small ({box.width}x{box.height}); "
                        f"min={self._settings.min_face_size}"
                    )
                aligned = recognizer.alignCrop(bgr, face)
                vector = recognizer.feature(aligned).reshape(-1).copy()
        except cv2.error as exc:
            raise ModelUnavailableError("SFace inference failed") from exc

        norm = float(np.linalg.norm(vector.astype(np.float64)))
        if vector.size != SFACE_EMBEDDING_DIM or not math.isfinite(norm) or norm == 0:
            raise ModelUnavailableError("SFace returned an invalid embedding")
        return vector / norm, FaceInfo(boundingBox=box, detector="yunet")

    @staticmethod
    def _bounding_box(face: np.ndarray, width: int, height: int) -> BoundingBox:
        x, y, w, h = map(float, face[:4])
        left = min(width, max(0, math.floor(x)))
        top = min(height, max(0, math.floor(y)))
        right = min(width, max(left, math.ceil(x + w)))
        bottom = min(height, max(top, math.ceil(y + h)))
        return BoundingBox(x=left, y=top, width=right - left, height=bottom - top)

