import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthenticatedUser, require_client_user
from app.api.routes.admin_clients import client_status
from app.api.schemas import ClientBrief, StrictModel
from app.core.errors import AppError
from app.db.engine import get_session
from app.models import AnswerStyle
from app.repositories import AnswerStyleRepository

router = APIRouter()


class ClientStyleUpdateRequest(StrictModel):
    answer_style_id: uuid.UUID | None = None


class CabinetClientResponse(StrictModel):
    id: uuid.UUID
    name: str
    status: str
    answer_style: ClientBrief | None


class StyleResponse(StrictModel):
    id: uuid.UUID
    name: str
    instruction: str


class StyleListResponse(StrictModel):
    items: list[StyleResponse]
    total: int


def _card(user: AuthenticatedUser, style: AnswerStyle | None) -> CabinetClientResponse:
    client = user.client
    assert client is not None  # guaranteed by require_client_user
    return CabinetClientResponse(
        id=client.id,
        name=client.name,
        status=client_status(client),
        answer_style=ClientBrief(id=style.id, name=style.name) if style else None,
    )


@router.get("/client", response_model=CabinetClientResponse)
async def get_client_card(
    current: AuthenticatedUser = Depends(require_client_user),
    db: AsyncSession = Depends(get_session),
) -> CabinetClientResponse:
    style = None
    if current.client.answer_style_id is not None:
        style = await AnswerStyleRepository(db).get(current.client.answer_style_id)
    return _card(current, style)


@router.patch("/client", response_model=CabinetClientResponse)
async def update_client_card(
    payload: ClientStyleUpdateRequest,
    current: AuthenticatedUser = Depends(require_client_user),
    db: AsyncSession = Depends(get_session),
) -> CabinetClientResponse:
    client = current.client
    styles = AnswerStyleRepository(db)

    if payload.answer_style_id is not None:
        style = await styles.get(payload.answer_style_id)
        if style is None:
            # Unknown style: previous choice is preserved.
            raise AppError(
                code="validation_error",
                message="Unknown answer style",
                status_code=422,
                details={"fields": ["answer_style_id"]},
            )
        client.answer_style_id = payload.answer_style_id
    else:
        client.answer_style_id = None

    await db.commit()
    style = await styles.get(client.answer_style_id) if client.answer_style_id else None
    return _card(current, style)


@router.get("/styles", response_model=StyleListResponse)
async def list_catalog(
    offset: int = 0,
    limit: int = 100,
    db: AsyncSession = Depends(get_session),
    _current: AuthenticatedUser = Depends(require_client_user),
) -> StyleListResponse:
    # The catalog is shared: entries carry only name and instruction, no client data.
    items = await AnswerStyleRepository(db).list(offset=offset, limit=limit)
    return StyleListResponse(
        items=[
            StyleResponse(id=s.id, name=s.name, instruction=s.instruction) for s in items
        ],
        total=len(items),
    )
