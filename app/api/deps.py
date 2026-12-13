from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError
from app.core.jwt import decode_access_token
from app.core.security import hash_api_key
from app.db.engine import get_session
from app.db.sessions import SessionService
from app.models import ROLE_ADMIN, ROLE_CLIENT, ApiKey, Client, Session, User
from app.repositories import ApiKeyRepository, ClientRepository, SessionRepository, UserRepository

_bearer = HTTPBearer(auto_error=False)
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _unauthorized(message: str = "Authorization required") -> AppError:
    return AppError(code="unauthorized", message=message, status_code=401)


def _forbidden(message: str = "Not enough permissions") -> AppError:
    return AppError(code="forbidden", message=message, status_code=403)


@dataclass(frozen=True)
class AuthenticatedUser:
    user: User
    session: Session
    client: Client | None


@dataclass(frozen=True)
class AuthenticatedApiKey:
    api_key: ApiKey
    client: Client


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)] = None,
    db: AsyncSession = Depends(get_session),
) -> AuthenticatedUser:
    """Resolve the user and session from `Authorization: Bearer <access token>`."""
    if credentials is None or not credentials.credentials:
        raise _unauthorized()
    payload = decode_access_token(credentials.credentials)  # raises 401 AppError

    session_service = SessionService(SessionRepository(db), UserRepository(db))
    user_session = await session_service.get_active_session(UUID(payload["sid"]))
    if user_session is None:
        raise _unauthorized("Session is not active")

    users = UserRepository(db)
    user = await users.get(user_session.user_id)
    if user is None or not user.is_active:
        raise _unauthorized()

    client = None
    if user.client_id is not None:
        client = await ClientRepository(db).get(user.client_id)
        if client is None:
            raise _unauthorized()
        if not client.is_active:
            raise _unauthorized("Client is suspended")
    return AuthenticatedUser(user=user, session=user_session, client=client)


async def require_client_user(
    current: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> AuthenticatedUser:
    if current.user.role != ROLE_CLIENT or current.client is None:
        raise _forbidden("Cabinet access requires a client user")
    return current


async def require_admin(
    current: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> AuthenticatedUser:
    if current.user.role != ROLE_ADMIN:
        raise _forbidden("Admin access required")
    return current


async def get_api_key_client(
    x_api_key: Annotated[str | None, Depends(_api_key_header)] = None,
    db: AsyncSession = Depends(get_session),
) -> AuthenticatedApiKey:
    """Resolve the client from the `X-API-Key` header of an integration request."""
    if not x_api_key:
        raise _unauthorized("API key required")
    api_key = await ApiKeyRepository(db).get_by_hash(hash_api_key(x_api_key))
    if api_key is None or api_key.revoked_at is not None:
        raise _unauthorized("Invalid API key")
    client = await ClientRepository(db).get(api_key.client_id)
    if client is None:
        raise _unauthorized("Invalid API key")
    if not client.is_active:
        raise AppError(
            code="client_suspended",
            message="Client is suspended",
            status_code=403,
        )
    return AuthenticatedApiKey(api_key=api_key, client=client)
