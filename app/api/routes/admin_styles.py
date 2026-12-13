import uuid

from fastapi import APIRouter, Depends
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_admin
from app.api.schemas import StrictModel
from app.core.errors import AppError
from app.db.engine import get_session
from app.models import AnswerStyle
from app.repositories import AnswerStyleRepository

router = APIRouter()


class StyleCreateRequest(StrictModel):
    name: str = Field(min_length=1, max_length=255)
    instruction: str = Field(min_length=1)


class StyleUpdateRequest(StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    instruction: str | None = Field(default=None, min_length=1)


class StyleResponse(StrictModel):
    id: uuid.UUID
    name: str
    instruction: str


class StyleListResponse(StrictModel):
    items: list[StyleResponse]
    total: int


def _style_response(style: AnswerStyle) -> StyleResponse:
    return StyleResponse(id=style.id, name=style.name, instruction=style.instruction)


@router.post("/styles", response_model=StyleResponse, status_code=201)
async def create_style(
    payload: StyleCreateRequest,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> StyleResponse:
    styles = AnswerStyleRepository(db)
    style = await styles.create(name=payload.name, instruction=payload.instruction)
    await db.commit()
    return _style_response(style)


@router.get("/styles", response_model=StyleListResponse)
async def list_styles(
    offset: int = 0,
    limit: int = 100,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> StyleListResponse:
    styles = AnswerStyleRepository(db)
    items = await styles.list(offset=offset, limit=limit)
    return StyleListResponse(items=[_style_response(s) for s in items], total=len(items))


@router.patch("/styles/{style_id}", response_model=StyleResponse)
async def update_style(
    style_id: uuid.UUID,
    payload: StyleUpdateRequest,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> StyleResponse:
    styles = AnswerStyleRepository(db)
    style = await styles.get(style_id)
    if style is None:
        raise AppError(code="not_found", message="Style not found", status_code=404)
    if payload.name is not None:
        style.name = payload.name
    if payload.instruction is not None:
        style.instruction = payload.instruction
    await db.commit()
    return _style_response(style)


@router.delete("/styles/{style_id}", status_code=204)
async def delete_style(
    style_id: uuid.UUID,
    db: AsyncSession = Depends(get_session),
    _admin=Depends(require_admin),
) -> None:
    styles = AnswerStyleRepository(db)
    style = await styles.get(style_id)
    if style is None:
        raise AppError(code="not_found", message="Style not found", status_code=404)
    # Clients that chose this style fall back to "no style" in the same transaction.
    await styles.reset_selection(style_id)
    await styles.delete(style_id)
    await db.commit()
