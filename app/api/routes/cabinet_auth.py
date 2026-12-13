from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthenticatedUser, require_client_user
from app.api.schemas import (
    ChangePasswordRequest,
    ClientBrief,
    LoginRequest,
    LogoutRequest,
    RefreshRequest,
    TokenResponse,
    UserInfo,
)
from app.core.config import settings
from app.core.errors import AppError
from app.core.jwt import decode_access_token
from app.core.security import hash_password, verify_password
from app.db.engine import get_session
from app.db.sessions import SessionService
from app.models import Client, User
from app.repositories import ClientRepository, SessionRepository, UserRepository

router = APIRouter()


def _invalid_credentials() -> AppError:
    # Same message for unknown email and wrong password.
    return AppError(
        code="invalid_credentials", message="Invalid email or password", status_code=401
    )


def _user_info(user: User, client: Client | None) -> UserInfo:
    return UserInfo(
        id=user.id,
        email=user.email,
        role=user.role,
        client=ClientBrief(id=client.id, name=client.name) if client else None,
    )


async def _login_checks(
    db: AsyncSession, user: User | None, password: str
) -> tuple[User, Client | None]:
    if user is None or not verify_password(user.password_hash, password):
        raise _invalid_credentials()
    if not user.is_active:
        raise AppError(code="user_blocked", message="User is blocked", status_code=403)

    client = None
    if user.client_id is not None:
        client = await ClientRepository(db).get(user.client_id)
        if client is None:
            raise _invalid_credentials()
        if not client.is_active:
            raise AppError(code="client_suspended", message="Client is suspended", status_code=403)
    return user, client


@router.post("/auth/login", response_model=TokenResponse)
async def login(payload: LoginRequest, db: AsyncSession = Depends(get_session)) -> TokenResponse:
    users = UserRepository(db)
    user = await users.get_by_email(payload.email)
    user, client = await _login_checks(db, user, payload.password)

    session_service = SessionService(SessionRepository(db), users)
    pair = await session_service.create_for_user(user.id)
    await db.commit()
    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        expires_in=settings.jwt.access_ttl_minutes * 60,
        user=_user_info(user, client),
    )


@router.post("/auth/refresh", response_model=TokenResponse)
async def refresh(
    payload: RefreshRequest, db: AsyncSession = Depends(get_session)
) -> TokenResponse:
    session_service = SessionService(SessionRepository(db), UserRepository(db))
    pair = await session_service.rotate(payload.refresh_token)
    if pair is None:
        raise AppError(code="unauthorized", message="Invalid refresh token", status_code=401)
    await db.commit()

    session_id = UUID(decode_access_token(pair.access_token)["sid"])
    user = await session_service.user_for_session(
        await session_service.get_active_session(session_id)
    )
    client = None
    if user is not None and user.client_id is not None:
        client = await ClientRepository(db).get(user.client_id)
    if user is None:
        raise AppError(code="unauthorized", message="Invalid refresh token", status_code=401)

    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        expires_in=settings.jwt.access_ttl_minutes * 60,
        user=_user_info(user, client),
    )


@router.post("/auth/logout", status_code=204)
async def logout(payload: LogoutRequest, db: AsyncSession = Depends(get_session)) -> None:
    session_service = SessionService(SessionRepository(db), UserRepository(db))
    await session_service.revoke_by_refresh_token(payload.refresh_token)
    await db.commit()


@router.get("/me", response_model=UserInfo)
async def me(current: AuthenticatedUser = Depends(require_client_user)) -> UserInfo:
    return _user_info(current.user, current.client)


@router.patch("/me/password", status_code=204)
async def change_password(
    payload: ChangePasswordRequest,
    current: AuthenticatedUser = Depends(require_client_user),
    db: AsyncSession = Depends(get_session),
) -> None:
    if not verify_password(current.user.password_hash, payload.current_password):
        raise AppError(
            code="invalid_current_password",
            message="Current password is incorrect",
            status_code=400,
        )

    current.user.password_hash = hash_password(payload.new_password)
    await db.flush()
    session_service = SessionService(SessionRepository(db), UserRepository(db))
    await session_service.revoke_all_for_user(current.user.id)
    await db.commit()
