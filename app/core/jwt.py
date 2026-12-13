from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import jwt

from app.core.config import settings
from app.core.errors import AppError
from app.core.security import generate_refresh_token

ALGORITHM = "HS256"


def _raise_unauthorized(message: str) -> AppError:
    return AppError(code="unauthorized", message=message, status_code=401)


def create_access_token(user_id: UUID, session_id: UUID) -> str:
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "sid": str(session_id),
        "type": "access",
        "iat": now,
        "exp": now + timedelta(minutes=settings.jwt.access_ttl_minutes),
    }
    return jwt.encode(payload, settings.jwt.secret, algorithm=ALGORITHM)


def create_refresh_token() -> str:
    # Opaque token; only its SHA-256 hash is stored in the session row.
    return generate_refresh_token()


def decode_access_token(token: str) -> dict[str, Any]:
    try:
        payload: dict[str, Any] = jwt.decode(
            token, settings.jwt.secret, algorithms=[ALGORITHM]
        )
    except jwt.ExpiredSignatureError as exc:
        raise _raise_unauthorized("Token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise _raise_unauthorized("Invalid token") from exc

    if payload.get("type") != "access":
        raise _raise_unauthorized("Invalid token")
    if not payload.get("sub") or not payload.get("sid"):
        raise _raise_unauthorized("Invalid token")
    try:
        UUID(str(payload["sub"]))
        UUID(str(payload["sid"]))
    except ValueError as exc:
        raise _raise_unauthorized("Invalid token") from exc
    return payload


def token_expiry(token: str) -> datetime:
    """Expiry of a decoded token, for session rotation bookkeeping."""
    payload = decode_access_token(token)
    return datetime.fromtimestamp(payload["exp"], tz=UTC)
