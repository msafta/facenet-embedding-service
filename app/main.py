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
from app.config import (
    ENGINE_INSIGHTFACE,
    ENGINE_MOBILEFACENET,
    Settings,
    get_settings,
    normalize_engine,
)
from app.detector import (
    FaceDetector,
    FaceTooSmallError,
    MultipleFacesError,
    NoFaceError,
)
from app.embedder import FaceEmbedder, ModelUnavailableError
from app.image_io import InvalidImageError, decode_image
from app.insightface_embedder import InsightFaceEmbedder
from app.schemas import (
    BoundingBox,
    EmbeddingData,
    EmbeddingResponse,
    EngineHealth,
    ErrorBody,
    FaceInfo,
    HealthResponse,
)

logger = logging.getLogger("asphaltos.embedding")

_embedder: FaceEmbedder | None = None
_detector: FaceDetector | None = None
_insightface: InsightFaceEmbedder | None = None


def get_embedder() -> FaceEmbedder:
    if _embedder is None or not _embedder.available:
        raise ModelUnavailableError("Embedding model is not loaded")
    return _embedder


def get_detector() -> FaceDetector:
    if _detector is None:
        raise RuntimeError("Face detector is not initialized")
    return _detector


def get_insightface() -> InsightFaceEmbedder:
    if _insightface is None or not _insightface.available:
        raise ModelUnavailableError("InsightFace model is not loaded")
    return _insightface


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _embedder, _detector, _insightface
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper())

    _embedder = FaceEmbedder(settings)
    _detector = FaceDetector(settings)
    _insightface = InsightFaceEmbedder(settings)

    try:
        _embedder.load()
        logger.info(
            "Loaded MobileFaceNet version=%s dim=%s sha256=%s…",
            settings.embedding_model_version,
            _embedder.embedding_dim,
            _embedder.model_sha256[:12],
        )
    except ModelUnavailableError:
        logger.exception("Failed to load MobileFaceNet model")

    try:
        _insightface.load()
    except ModelUnavailableError:
        logger.exception(
            "Failed to load InsightFace buffalo_s (MobileFaceNet enroll still available)"
        )
        # Soft-fail: leave _insightface instance with available=False

    yield

    if _detector is not None:
        _detector.close()
    if _embedder is not None:
        _embedder.close()
    if _insightface is not None:
        _insightface.close()
    _detector = None
    _embedder = None
    _insightface = None


app = FastAPI(
    title="AsphaltOS Face Embedding Service",
    version="1.1.0",
    description=(
        "Internal enrollment service: image → embedding. "
        "Engines: mobilefacenet (192-D TFLite, default) | insightface buffalo_s (512-D). "
        "Same locked models as Android when each engine is selected."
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


def _engine_health(
    settings: Settings,
    *,
    engine: str,
) -> EngineHealth:
    if engine == ENGINE_MOBILEFACENET:
        emb = _embedder
        return EngineHealth(
            ok=emb is not None and emb.available,
            embeddingDim=(
                emb.embedding_dim if emb and emb.available else settings.embedding_dim
            ),
            modelVersion=settings.embedding_model_version,
            modelSha256=emb.model_sha256 if emb and emb.model_sha256 else "",
        )
    ife = _insightface
    return EngineHealth(
        ok=ife is not None and ife.available,
        embeddingDim=(
            ife.embedding_dim
            if ife and ife.available
            else settings.insightface_embedding_dim
        ),
        modelVersion=settings.insightface_model_version,
        modelSha256=ife.model_sha256 if ife and ife.model_sha256 else "",
    )


@app.get("/health", response_model=HealthResponse)
def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    try:
        default = normalize_engine(settings.default_engine, ENGINE_MOBILEFACENET)
    except ValueError:
        default = ENGINE_MOBILEFACENET

    engines = {
        ENGINE_MOBILEFACENET: _engine_health(settings, engine=ENGINE_MOBILEFACENET),
        ENGINE_INSIGHTFACE: _engine_health(settings, engine=ENGINE_INSIGHTFACE),
    }
    default_status = engines[default]
    return HealthResponse(
        ok=default_status.ok,
        modelVersion=default_status.modelVersion,
        modelSha256=default_status.modelSha256,
        embeddingDim=default_status.embeddingDim,
        defaultEngine=default,
        engines=engines,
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
    engine: Optional[str] = Form(default=None),
):
    try:
        selected = normalize_engine(engine, settings.default_engine)
    except ValueError as exc:
        return _error(400, "INVALID_ENGINE", str(exc))

    raw = await image.read()
    try:
        pil = decode_image(raw)
    except InvalidImageError as exc:
        return _error(400, "INVALID_IMAGE", str(exc))

    if selected == ENGINE_INSIGHTFACE:
        return await _embed_insightface(
            settings, pil, image.filename, employeeId, detectFace
        )

    return await _embed_mobilefacenet(
        settings, pil, image.filename, employeeId, detectFace
    )


async def _embed_mobilefacenet(
    settings: Settings,
    pil: Image.Image,
    upload_name: str | None,
    employee_id: str | None,
    detect_face: bool,
) -> EmbeddingResponse | JSONResponse:
    try:
        embedder = get_embedder()
    except ModelUnavailableError:
        return _error(503, "MODEL_UNAVAILABLE", "TFLite model failed to load")

    face_info: FaceInfo | None = None
    crop = pil

    if detect_face:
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
        _maybe_save_crop(settings, crop, upload_name, employee_id)

    try:
        vector = embedder.embed(crop)
    except ModelUnavailableError:
        return _error(503, "MODEL_UNAVAILABLE", "TFLite model failed to load")

    return EmbeddingResponse(
        data=EmbeddingData(
            employeeId=employee_id,
            engine=ENGINE_MOBILEFACENET,
            modelVersion=settings.embedding_model_version,
            embeddingDim=int(vector.shape[0]),
            vector=[float(x) for x in vector.tolist()],
            face=face_info,
        )
    )


async def _embed_insightface(
    settings: Settings,
    pil: Image.Image,
    upload_name: str | None,
    employee_id: str | None,
    detect_face: bool,
) -> EmbeddingResponse | JSONResponse:
    try:
        ife = get_insightface()
    except ModelUnavailableError:
        return _error(503, "MODEL_UNAVAILABLE", "InsightFace model failed to load")

    try:
        vector, face_meta = ife.embed_from_image(pil, detect_face=detect_face)
    except NoFaceError as exc:
        return _error(400, "NO_FACE", str(exc))
    except MultipleFacesError as exc:
        return _error(400, "MULTIPLE_FACES", str(exc))
    except FaceTooSmallError as exc:
        return _error(422, "FACE_TOO_SMALL", str(exc))
    except ModelUnavailableError:
        return _error(503, "MODEL_UNAVAILABLE", "InsightFace model failed to load")

    face_info: FaceInfo | None = None
    if face_meta is not None:
        face_info = FaceInfo(
            boundingBox=BoundingBox(
                x=int(face_meta["x"]),
                y=int(face_meta["y"]),
                width=int(face_meta["width"]),
                height=int(face_meta["height"]),
            ),
            detector=str(face_meta["detector"]),
        )
        # Optional crop dump: approximate bbox crop for debugging
        x, y, w, h = (
            face_info.boundingBox.x,
            face_info.boundingBox.y,
            face_info.boundingBox.width,
            face_info.boundingBox.height,
        )
        crop = pil.crop((x, y, x + w, y + h))
        _maybe_save_crop(settings, crop, upload_name, employee_id)

    return EmbeddingResponse(
        data=EmbeddingData(
            employeeId=employee_id,
            engine=ENGINE_INSIGHTFACE,
            modelVersion=settings.insightface_model_version,
            embeddingDim=int(vector.shape[0]),
            vector=[float(x) for x in vector.tolist()],
            face=face_info,
        )
    )
