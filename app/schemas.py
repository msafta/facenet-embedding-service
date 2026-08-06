from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class FaceInfo(BaseModel):
    boundingBox: BoundingBox
    detector: str


class EmbeddingData(BaseModel):
    employeeId: Optional[str] = None
    modelVersion: int
    embeddingDim: int
    vector: list[float] = Field(..., min_length=1)
    face: Optional[FaceInfo] = None


class EmbeddingResponse(BaseModel):
    success: Literal[True] = True
    data: EmbeddingData


class HealthResponse(BaseModel):
    ok: bool
    modelVersion: int
    modelSha256: str
    embeddingDim: int


class ErrorBody(BaseModel):
    success: Literal[False] = False
    code: str
    message: str
    detail: Optional[Any] = None
