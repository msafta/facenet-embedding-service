from __future__ import annotations

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings


async def require_auth(
    authorization: str | None = Header(default=None),
    x_embedding_token: str | None = Header(default=None, alias="X-Embedding-Token"),
    settings: Settings = Depends(get_settings),
) -> None:
    expected = settings.embedding_auth_token
    provided: str | None = None

    if authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    elif x_embedding_token:
        provided = x_embedding_token.strip()

    if not provided or provided != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "success": False,
                "code": "UNAUTHORIZED",
                "message": "Missing or invalid auth token",
            },
        )
