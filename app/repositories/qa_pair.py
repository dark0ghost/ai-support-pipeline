import uuid

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import QaPair


class QaPairRepository:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        client_id: uuid.UUID,
        question: str,
        adapted_question: str,
        answer: str,
        created_by: uuid.UUID | None = None,
    ) -> QaPair:
        pair = QaPair(
            client_id=client_id,
            question=question,
            adapted_question=adapted_question,
            answer=answer,
            created_by=created_by,
        )
        self._session.add(pair)
        await self._session.flush()
        return pair

    async def get(self, qa_id: uuid.UUID) -> QaPair | None:
        return await self._session.get(QaPair, qa_id)

    async def list(
        self,
        client_id: uuid.UUID,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[QaPair], int]:
        # client_id is mandatory: pairs of other clients are never visible here.
        count_query = select(func.count()).select_from(QaPair).where(QaPair.client_id == client_id)
        total = await self._session.scalar(count_query)
        result = await self._session.execute(
            select(QaPair)
            .where(QaPair.client_id == client_id)
            .order_by(QaPair.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(result.scalars().all()), total or 0

    async def delete(self, qa_id: uuid.UUID) -> None:
        await self._session.execute(delete(QaPair).where(QaPair.id == qa_id))
