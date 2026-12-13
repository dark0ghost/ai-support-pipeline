import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthenticatedUser, require_client_user
from app.api.schemas import (
    QaPairCreatedResponse,
    QaPairItem,
    QaPairListResponse,
    QaPairUploadRequest,
)
from app.db.engine import get_session
from app.pipelines import Pipelines, get_pipelines
from app.pipelines.services import KnowledgeService

router = APIRouter()


@router.post("/qa-pairs", response_model=QaPairCreatedResponse, status_code=201)
async def upload_qa_pair(
    payload: QaPairUploadRequest,
    current: AuthenticatedUser = Depends(require_client_user),
    db: AsyncSession = Depends(get_session),
    pipelines: Pipelines = Depends(get_pipelines),
) -> QaPairCreatedResponse:
    service = KnowledgeService(db, pipelines.store, pipelines.upload_graph, pipelines.answer_graph)
    result = await service.upload_pair(
        client_id=current.client.id,  # type: ignore[union-attr]
        question=payload.question,
        answer=payload.answer,
        created_by=current.user.id,
    )
    return QaPairCreatedResponse(
        id=result.qa_id,
        question=result.question,
        answer=result.answer,
        adapted_question=result.adapted_question,
    )


@router.get("/qa-pairs", response_model=QaPairListResponse)
async def list_qa_pairs(
    offset: int = 0,
    limit: int = 50,
    current: AuthenticatedUser = Depends(require_client_user),
    db: AsyncSession = Depends(get_session),
    pipelines: Pipelines = Depends(get_pipelines),
) -> QaPairListResponse:
    service = KnowledgeService(db, pipelines.store, pipelines.upload_graph, pipelines.answer_graph)
    items, total = await service.list_pairs(
        client_id=current.client.id,  # type: ignore[union-attr]
        offset=offset,
        limit=limit,
    )
    return QaPairListResponse(
        items=[
            QaPairItem(
                id=p.id,
                question=p.question,
                answer=p.answer,
                adapted_question=p.adapted_question,
                created_at=p.created_at,
            )
            for p in items
        ],
        total=total,
    )


@router.delete("/qa-pairs/{qa_id}", status_code=204)
async def delete_qa_pair(
    qa_id: uuid.UUID,
    current: AuthenticatedUser = Depends(require_client_user),
    db: AsyncSession = Depends(get_session),
    pipelines: Pipelines = Depends(get_pipelines),
) -> None:
    service = KnowledgeService(db, pipelines.store, pipelines.upload_graph, pipelines.answer_graph)
    await service.delete_pair(
        client_id=current.client.id,  # type: ignore[union-attr]
        qa_id=qa_id,
    )
