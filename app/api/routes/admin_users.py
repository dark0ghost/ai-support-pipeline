import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_admin
from app.api.schemas import StrictModel
from app.core.errors import AppError
from app.core.security import hash_password
from app.db.engine import get_session
from app.models import ROLE_ADMIN, ROLE_CLIENT, User
from app.repositories import ClientRepository, SessionRepository, UserRepository

router = APIRouter()


class UserCreateRequest(StrictModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=8)
    client_id: uuid.UUID | None = None


class UserUpdateRequest(StrictModel):
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=8)


class AdminUserResponse(StrictModel):
    id: uuid.UUID
    email: str
    role: str
    client_id: uuid.UUID | None
    is_active: bool


class UserListResponse(StrictModel):
    items: list[AdminUserResponse]
    total: int


def _user_response(user: User) -> AdminUserResponse:
    return AdminUserResponse(
        id=user.id,
        email=user.email,
        role=user.role,
        client_id=user.client_id,
        is_active=user.is_active,
    )


@router.post("/users", response_model=AdminUserResponse, status_code=201)
async def create_user(
    payload: UserCreateRequest,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> AdminUserResponse:
    users = UserRepository(db)

    if await users.get_by_email(payload.email) is not None:
        raise AppError(code="email_taken", message="Email is already used", status_code=409)

    client_id = None
    if payload.client_id is not None:
        client = await ClientRepository(db).get(payload.client_id)
        if client is None:
            raise AppError(code="not_found", message="Client not found", status_code=404)
        client_id = client.id

    # Without a client the user becomes an administrator.
    role = ROLE_ADMIN if client_id is None else ROLE_CLIENT
    user = await users.create(
        email=payload.email,
        password_hash=hash_password(payload.password),
        role=role,
        client_id=client_id,
    )
    await db.commit()
    return _user_response(user)


@router.get("/users", response_model=UserListResponse)
async def list_users(
    offset: int = 0,
    limit: int = 50,
    client_id: uuid.UUID | None = None,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> UserListResponse:
    items, total = await UserRepository(db).list(offset=offset, limit=limit, client_id=client_id)
    return UserListResponse(items=[_user_response(u) for u in items], total=total)


@router.patch("/users/{user_id}", response_model=AdminUserResponse)
async def update_user(
    user_id: uuid.UUID,
    payload: UserUpdateRequest,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> AdminUserResponse:
    users = UserRepository(db)
    user = await users.get(user_id)
    if user is None:
        raise AppError(code="not_found", message="User not found", status_code=404)

    if payload.password is not None:
        # Password reset revokes sessions like blocking does.
        user.password_hash = hash_password(payload.password)
        await SessionRepository(db).revoke_all_for_user(user.id, datetime.now(UTC))
    if payload.is_active is not None and payload.is_active != user.is_active:
        user.is_active = payload.is_active
        if not user.is_active:
            await SessionRepository(db).revoke_all_for_user(user.id, datetime.now(UTC))

    await db.commit()
    return _user_response(user)
