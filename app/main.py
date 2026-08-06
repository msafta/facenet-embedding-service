from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Optional

from fastapi import Depends, FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from app.auth import require_auth
from app.config import Settings, get_settings
from app.detector import (
    FaceDetector,
    FaceTooSmallError,
    MultipleFacesError,
    NoFaceError,
)
from app.embedder import FaceEmbedder, ModelUnavailableError
from app.image_io import InvalidImageError, decode_image
from app.schemas import (
    BoundingBox,
    EmbeddingData,
    EmbeddingResponse,
    ErrorBody,
    FaceInfo,
    HealthResponse,
)

logger = logging.getLogger("asphaltos.embedding")

_embedder: FaceEmbedder | None = None
_detector: FaceDetector | None = None


def get_embedder() -> FaceEmbedder:
    if _embedder is None or not _embedder.available:
        raise ModelUnavailableError("Embedding model is not loaded")
    return _embedder


def get_detector() -> FaceDetector:
    if _detector is None:
        raise RuntimeError("Face detector is not initialized")
    return _detector


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _embedder, _detector
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper())

    _embedder = FaceEmbedder(settings)
    _detector = FaceDetector(settings)
    try:
        _embedder.load()
        logger.info(
            "Loaded MobileFaceNet version=%s dim=%s sha256=%s…",
            settings.embedding_model_version,
            _embedder.embedding_dim,
            _embedder.model_sha256[:12],
        )
    except ModelUnavailableError:
        logger.exception("Failed to load embedding model")
        # Stay up so /health can report MODEL_UNAVAILABLE path via dim/sha empty

    yield

    if _detector is not None:
        _detector.close()
    if _embedder is not None:
        _embedder.close()
    _detector = None
    _embedder = None


app = FastAPI(
    title="AsphaltOS Face Embedding Service",
    version="1.0.0",
    description=(
        "Internal enrollment service: image → MobileFaceNet 192-D L2 vector. "
        "Same locked TFLite as the Android Pontaj app."
    ),
    lifespan=lifespan,
)


def _error(status: int, code: str, message: str) -> JSONResponse:
    body = ErrorBody(code=code, message=message)
    return JSONResponse(status_code=status, content=body.model_dump())


def _safe_stem(name: str | None) -> str:
    raw = (name or "face").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = Path(raw).stem or "face"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return cleaned or "face"


def _maybe_save_crop(
    settings: Settings,
    crop: Image.Image,
    upload_name: str | None,
    employee_id: str | None,
) -> str | None:
    """Persist the face crop when EMBEDDING_SAVE_CROPS_DIR is configured."""
    out_dir = settings.embedding_save_crops_dir
    if not out_dir:
        return None
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(upload_name)
    if employee_id:
        emp = re.sub(r"[^A-Za-z0-9._-]+", "_", employee_id).strip("._") or "emp"
        filename = f"{stem}_{emp}_crop.jpg"
    else:
        filename = f"{stem}_crop.jpg"
    path = directory / filename
    crop.convert("RGB").save(path, format="JPEG", quality=95)
    logger.info("Saved face crop to %s", path)
    return str(path)


@app.get("/health", response_model=HealthResponse)
def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    emb = _embedder
    ok = emb is not None and emb.available
    return HealthResponse(
        ok=ok,
        modelVersion=settings.embedding_model_version,
        modelSha256=emb.model_sha256 if emb and emb.model_sha256 else "",
        embeddingDim=emb.embedding_dim if emb and emb.available else settings.embedding_dim,
    )


@app.post(
    "/v1/embeddings",
    response_model=EmbeddingResponse,
    responses={
        400: {"model": ErrorBody},
        401: {"model": ErrorBody},
        422: {"model": ErrorBody},
        503: {"model": ErrorBody},
    },
    dependencies=[Depends(require_auth)],
)
async def create_embedding(
    settings: Annotated[Settings, Depends(get_settings)],
    image: UploadFile = File(..., description="JPEG/PNG enrollment photo"),
    employeeId: Optional[str] = Form(default=None),
    detectFace: bool = Form(default=True),
):
    try:
        embedder = get_embedder()
    except ModelUnavailableError:
        return _error(503, "MODEL_UNAVAILABLE", "TFLite model failed to load")

    raw = await image.read()
    try:
        pil = decode_image(raw)
    except InvalidImageError as exc:
        return _error(400, "INVALID_IMAGE", str(exc))

    face_info: FaceInfo | None = None
    crop = pil

    if detectFace:
        try:
            detected = get_detector().detect_and_crop(pil)
        except NoFaceError as exc:
            return _error(400, "NO_FACE", str(exc))
        except MultipleFacesError as exc:
            return _error(400, "MULTIPLE_FACES", str(exc))
        except FaceTooSmallError as exc:
            return _error(422, "FACE_TOO_SMALL", str(exc))

        crop = detected.crop
        face_info = FaceInfo(
            boundingBox=BoundingBox(
                x=detected.x,
                y=detected.y,
                width=detected.width,
                height=detected.height,
            ),
            detector=detected.detector,
        )
        _maybe_save_crop(settings, crop, image.filename, employeeId)
    # detectFace=false: treat whole image as a tight face crop (caller-supplied)

    try:
        vector = embedder.embed(crop)
    except ModelUnavailableError:
        return _error(503, "MODEL_UNAVAILABLE", "TFLite model failed to load")

    return EmbeddingResponse(
        data=EmbeddingData(
            employeeId=employeeId,
            modelVersion=settings.embedding_model_version,
            embeddingDim=int(vector.shape[0]),
            vector=[float(x) for x in vector.tolist()],
            face=face_info,
        )
    )
