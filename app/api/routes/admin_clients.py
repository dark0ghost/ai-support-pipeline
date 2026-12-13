import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_admin
from app.api.schemas import ClientBrief, StrictModel
from app.core.errors import AppError
from app.db.engine import get_session
from app.models import AnswerStyle, Client
from app.repositories import (
    AnswerStyleRepository,
    ClientRepository,
    SessionRepository,
)

router = APIRouter()


class ClientCreateRequest(StrictModel):
    name: str = Field(min_length=1, max_length=255)


class ClientUpdateRequest(StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    is_active: bool | None = None


class ClientCounts(StrictModel):
    users: int
    api_keys: int
    qa_pairs: int


class AdminClientResponse(StrictModel):
    id: uuid.UUID
    name: str
    status: str
    answer_style: ClientBrief | None
    counts: ClientCounts | None = None


class ClientListResponse(StrictModel):
    items: list[AdminClientResponse]
    total: int


def client_status(client: Client) -> str:
    return "active" if client.is_active else "suspended"


async def _selected_style(db: AsyncSession, client: Client) -> AnswerStyle | None:
    if client.answer_style_id is None:
        return None
    return await AnswerStyleRepository(db).get(client.answer_style_id)


def _client_response(
    client: Client,
    style: AnswerStyle | None,
    counts: ClientCounts | None = None,
) -> AdminClientResponse:
    return AdminClientResponse(
        id=client.id,
        name=client.name,
        status=client_status(client),
        answer_style=ClientBrief(id=style.id, name=style.name) if style else None,
        counts=counts,
    )


@router.post("/clients", response_model=AdminClientResponse, status_code=201)
async def create_client(
    payload: ClientCreateRequest,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> AdminClientResponse:
    clients = ClientRepository(db)
    client = await clients.create(name=payload.name)
    await db.commit()
    return _client_response(client, None)


@router.get("/clients", response_model=ClientListResponse)
async def list_clients(
    offset: int = 0,
    limit: int = 50,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> ClientListResponse:
    items, total = await ClientRepository(db).list(offset=offset, limit=limit)
    return ClientListResponse(items=[_client_response(c, None) for c in items], total=total)


@router.get("/clients/{client_id}", response_model=AdminClientResponse)
async def get_client(
    client_id: uuid.UUID,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> AdminClientResponse:
    clients = ClientRepository(db)
    client = await clients.get(client_id)
    if client is None:
        raise AppError(code="not_found", message="Client not found", status_code=404)
    counts = await clients.counts(client_id)
    style = await _selected_style(db, client)
    return _client_response(client, style, ClientCounts(**counts))


@router.patch("/clients/{client_id}", response_model=AdminClientResponse)
async def update_client(
    client_id: uuid.UUID,
    payload: ClientUpdateRequest,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> AdminClientResponse:
    clients = ClientRepository(db)
    client = await clients.get(client_id)
    if client is None:
        raise AppError(code="not_found", message="Client not found", status_code=404)

    if payload.name is not None:
        client.name = payload.name

    if payload.is_active is not None and payload.is_active != client.is_active:
        client.is_active = payload.is_active
        if not client.is_active:
            # Suspension must be immediate: revoke sessions. Keys are not revoked
            # permanently - they are rejected while the client is inactive
            # (403 client_suspended), so "resume" restores them (spec scenario).
            now = datetime.now(UTC)
            await SessionRepository(db).revoke_all_for_client(client.id, now)

    await db.commit()
    style = await _selected_style(db, client)
    return _client_response(client, style)
