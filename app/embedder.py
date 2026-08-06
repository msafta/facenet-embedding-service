from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from app.config import Settings, sha256_file


class ModelUnavailableError(RuntimeError):
    pass


def _create_interpreter(model_path: str):
    """Load TFLite interpreter (LiteRT / tflite-runtime / TensorFlow)."""
    errors: list[str] = []

    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore

        return Interpreter(model_path=model_path)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ai_edge_litert: {exc}")

    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore

        return Interpreter(model_path=model_path)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"tflite_runtime: {exc}")

    try:
        import tensorflow as tf

        return tf.lite.Interpreter(model_path=model_path)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"tensorflow: {exc}")

    raise ModelUnavailableError(
        "Unable to load TFLite interpreter. Tried: " + "; ".join(errors)
    )


def l2_normalize(vector: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return (vector / max(norm, eps)).astype(np.float32)


def preprocess_face(image: Image.Image, size: int = 112) -> np.ndarray:
    """Match Android FaceEmbedder: RGB 112×112, (x - 127.5) / 128.0, NHWC."""
    rgb = image.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    arr = (arr - 127.5) / 128.0
    return arr[np.newaxis, ...]


class FaceEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_path = Path(settings.embedding_model_path)
        self.model_sha256: str = ""
        self.embedding_dim: int = settings.embedding_dim
        self._interpreter = None
        self._input_index: int = 0
        self._output_index: int = 0

    @property
    def available(self) -> bool:
        return self._interpreter is not None

    def load(self) -> None:
        if not self.model_path.is_file():
            raise ModelUnavailableError(f"Model not found: {self.model_path}")

        self.model_sha256 = sha256_file(self.model_path)
        interpreter = _create_interpreter(str(self.model_path))
        interpreter.allocate_tensors()

        inp = interpreter.get_input_details()[0]
        out = interpreter.get_output_details()[0]
        in_shape = list(inp["shape"])
        expected = [1, self.settings.input_size, self.settings.input_size, 3]
        if in_shape != expected:
            raise ModelUnavailableError(
                f"Unexpected input shape {in_shape}, expected {expected}"
            )

        out_dim = int(out["shape"][-1])
        if out_dim != self.settings.embedding_dim:
            raise ModelUnavailableError(
                f"Unexpected embedding dim {out_dim}, "
                f"expected {self.settings.embedding_dim}"
            )

        self._interpreter = interpreter
        self._input_index = inp["index"]
        self._output_index = out["index"]
        self.embedding_dim = out_dim

    def embed(self, face_image: Image.Image) -> np.ndarray:
        if self._interpreter is None:
            raise ModelUnavailableError("Model is not loaded")

        batch = preprocess_face(face_image, self.settings.input_size)
        self._interpreter.set_tensor(self._input_index, batch)
        self._interpreter.invoke()
        raw = self._interpreter.get_tensor(self._output_index)[0].copy()
        return l2_normalize(raw)

    def close(self) -> None:
        self._interpreter = None
