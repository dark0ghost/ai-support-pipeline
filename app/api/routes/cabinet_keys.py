import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthenticatedUser, require_client_user
from app.api.schemas import StrictModel
from app.core.errors import AppError
from app.core.security import generate_api_key, hash_api_key
from app.db.engine import get_session
from app.models import ApiKey
from app.repositories import ApiKeyRepository

router = APIRouter()


class ApiKeyCreateRequest(StrictModel):
    name: str | None = Field(default=None, max_length=255)


class ApiKeyCreatedResponse(StrictModel):
    id: uuid.UUID
    name: str | None
    key: str
    status: str
    created_at: datetime


class ApiKeyItem(StrictModel):
    id: uuid.UUID
    name: str | None
    status: str
    last_used_at: datetime | None
    created_at: datetime


class ApiKeyListResponse(StrictModel):
    items: list[ApiKeyItem]
    total: int


def _status(api_key: ApiKey) -> str:
    return "revoked" if api_key.revoked_at is not None else "active"


@router.post("/api-keys", response_model=ApiKeyCreatedResponse, status_code=201)
async def create_api_key(
    payload: ApiKeyCreateRequest | None = None,
    current: AuthenticatedUser = Depends(require_client_user),
    db: AsyncSession = Depends(get_session),
) -> ApiKeyCreatedResponse:
    name = payload.name if payload is not None else None
    raw_key = generate_api_key()
    keys = ApiKeyRepository(db)
    api_key = await keys.create(
        client_id=current.client.id,  # type: ignore[union-attr]
        key_hash=hash_api_key(raw_key),
        name=name,
    )
    await db.commit()
    return ApiKeyCreatedResponse(
        id=api_key.id,
        name=api_key.name,
        key=raw_key,  # full value is shown only once, at creation
        status=_status(api_key),
        created_at=api_key.created_at,
    )


@router.get("/api-keys", response_model=ApiKeyListResponse)
async def list_api_keys(
    offset: int = 0,
    limit: int = 50,
    current: AuthenticatedUser = Depends(require_client_user),
    db: AsyncSession = Depends(get_session),
) -> ApiKeyListResponse:
    keys = ApiKeyRepository(db)
    items, total = await keys.list(
        client_id=current.client.id,  # type: ignore[union-attr]
        offset=offset,
        limit=limit,
    )
    return ApiKeyListResponse(
        items=[
            ApiKeyItem(
                id=k.id,
                name=k.name,
                status=_status(k),
                last_used_at=k.last_used_at,
                created_at=k.created_at,
            )
            for k in items
        ],
        total=total,
    )


@router.delete("/api-keys/{key_id}", status_code=204)
async def revoke_api_key(
    key_id: uuid.UUID,
    current: AuthenticatedUser = Depends(require_client_user),
    db: AsyncSession = Depends(get_session),
) -> None:
    keys = ApiKeyRepository(db)
    api_key = await keys.get(key_id)
    # A key of another client must look like it does not exist.
    if api_key is None or api_key.client_id != current.client.id:
        raise AppError(code="not_found", message="API key not found", status_code=404)
    await keys.revoke(key_id, datetime.now(UTC))
    await db.commit()
