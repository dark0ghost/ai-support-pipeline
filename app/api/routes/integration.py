import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, BackgroundTasks, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthenticatedApiKey, get_api_key_client
from app.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    AnswerSource,
    AppliedStyle,
    QaPairCreatedResponse,
    QaPairUploadRequest,
)
from app.db.engine import get_session, session_factory
from app.pipelines import Pipelines, get_pipelines
from app.pipelines.services import KnowledgeService
from app.repositories import AnswerStyleRepository, ApiKeyRepository

router = APIRouter()


async def _touch_api_key(api_key_id: uuid.UUID) -> None:
    """Background task: does not delay the response to the client."""
    async with session_factory() as session:
        await ApiKeyRepository(session).touch(api_key_id, datetime.now(UTC))
        await session.commit()


@router.post("/qa-pairs", response_model=QaPairCreatedResponse, status_code=201)
async def upload_qa_pair(
    payload: QaPairUploadRequest,
    background: BackgroundTasks,
    auth: AuthenticatedApiKey = Depends(get_api_key_client),
    db: AsyncSession = Depends(get_session),
    pipelines: Pipelines = Depends(get_pipelines),
) -> QaPairCreatedResponse:
    service = KnowledgeService(db, pipelines.store, pipelines.upload_graph, pipelines.answer_graph)
    result = await service.upload_pair(
        client_id=auth.client.id,
        question=payload.question,
        answer=payload.answer,
    )
    # Successful request with a key: last_used_at is updated after the response.
    background.add_task(_touch_api_key, auth.api_key.id)
    return QaPairCreatedResponse(
        id=result.qa_id,
        question=result.question,
        answer=result.answer,
        adapted_question=result.adapted_question,
    )


@router.post("/answers", response_model=AnswerResponse)
async def generate_answer(
    payload: AnswerRequest,
    background: BackgroundTasks,
    auth: AuthenticatedApiKey = Depends(get_api_key_client),
    db: AsyncSession = Depends(get_session),
    pipelines: Pipelines = Depends(get_pipelines),
) -> AnswerResponse:
    service = KnowledgeService(db, pipelines.store, pipelines.upload_graph, pipelines.answer_graph)
    style = None
    if auth.client.answer_style_id is not None:
        style = await AnswerStyleRepository(db).get(auth.client.answer_style_id)
    result = await service.generate_answer(auth.client.id, payload.question, style)
    background.add_task(_touch_api_key, auth.api_key.id)
    return AnswerResponse(
        status=result.status,
        answer=result.answer,
        sources=[
            AnswerSource(qa_id=source.qa_id, question=source.question, score=source.score)
            for source in result.sources
        ],
        style=AppliedStyle(id=style.id, name=style.name) if result.style else None,
    )
