from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_model_path() -> str:
    root = Path(__file__).resolve().parent.parent
    return str(root / "models" / "mobilefacenet.tflite")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    embedding_model_path: str = _default_model_path()
    embedding_model_version: int = 1
    embedding_auth_token: str = "dev-token-change-me"
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "info"
    face_crop_margin: float = 0.25
    min_face_size: int = 40
    embedding_dim: int = 192
    input_size: int = 112
    # When set (e.g. /app/images), write detected face crops as JPEG for parity debug.
    embedding_save_crops_dir: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
