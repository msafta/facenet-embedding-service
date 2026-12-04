from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ENGINE_MOBILEFACENET = "mobilefacenet"
ENGINE_INSIGHTFACE = "insightface"
ENGINE_SFACE = "sface"
VALID_ENGINES = frozenset({ENGINE_MOBILEFACENET, ENGINE_INSIGHTFACE, ENGINE_SFACE})


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_model_path() -> str:
    return str(_repo_root() / "models" / "mobilefacenet.tflite")


def _default_insightface_root() -> str:
    return str(_repo_root() / "models" / "buffalo_s")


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

    # Engine configuration
    default_engine: str = ENGINE_MOBILEFACENET
    insightface_root: str = _default_insightface_root()
    insightface_model_version: int = 2
    insightface_embedding_dim: int = 512
    insightface_pack_name: str = "buffalo_s"
    sface_root: str = str(_repo_root() / "models" / "sface")


@lru_cache
def get_settings() -> Settings:
    return Settings()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_engine(value: str | None, default: str) -> str:
    raw = (value or default).strip().lower()
    if raw not in VALID_ENGINES:
        raise ValueError(
            f"Invalid engine '{value}'. Expected one of: "
            f"{', '.join(sorted(VALID_ENGINES))}"
        )
    return raw
