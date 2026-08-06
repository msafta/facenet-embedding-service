from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.config import Settings


class NoFaceError(Exception):
    pass


class MultipleFacesError(Exception):
    pass


class FaceTooSmallError(Exception):
    pass


@dataclass(frozen=True)
class DetectedFace:
    x: int
    y: int
    width: int
    height: int
    crop: Image.Image
    detector: str = "mediapipe"


def _expand_box(
    x: int,
    y: int,
    w: int,
    h: int,
    image_width: int,
    image_height: int,
    margin_ratio: float,
) -> tuple[int, int, int, int]:
    """Match Android FaceDetector.expandBox (pad by margin_ratio on each side)."""
    pad_x = int(w * margin_ratio)
    pad_y = int(h * margin_ratio)
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(image_width, x + w + pad_x)
    bottom = min(image_height, y + h + pad_y)
    return left, top, right - left, bottom - top


class FaceDetector:
    """Single-face detector with Android-aligned crop margin."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._detector = None
        self._mp = None

    def _ensure_loaded(self) -> None:
        if self._detector is not None:
            return
        import mediapipe as mp

        self._mp = mp
        # model_selection=1: full-range model, better for enrollment stills
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.5,
        )

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def detect_and_crop(self, image: Image.Image) -> DetectedFace:
        self._ensure_loaded()
        assert self._detector is not None

        rgb = np.asarray(image.convert("RGB"))
        result = self._detector.process(rgb)
        detections = result.detections or []

        if len(detections) == 0:
            raise NoFaceError("No face detected")
        if len(detections) > 1:
            raise MultipleFacesError(
                f"Expected one face, found {len(detections)}"
            )

        det = detections[0]
        bbox = det.location_data.relative_bounding_box
        img_w, img_h = image.size
        x = int(bbox.xmin * img_w)
        y = int(bbox.ymin * img_h)
        w = int(bbox.width * img_w)
        h = int(bbox.height * img_h)

        # Clamp raw box to image bounds
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))

        if w < self._settings.min_face_size or h < self._settings.min_face_size:
            raise FaceTooSmallError(
                f"Face too small ({w}x{h}); min={self._settings.min_face_size}"
            )

        px, py, pw, ph = _expand_box(
            x, y, w, h, img_w, img_h, self._settings.face_crop_margin
        )
        crop = image.crop((px, py, px + pw, py + ph))
        return DetectedFace(
            x=px,
            y=py,
            width=pw,
            height=ph,
            crop=crop,
            detector="mediapipe",
        )
