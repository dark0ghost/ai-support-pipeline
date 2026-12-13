import uuid

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import AnswerStyle, Client


class AnswerStyleRepository:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(self, name: str, instruction: str) -> AnswerStyle:
        style = AnswerStyle(name=name, instruction=instruction)
        self._session.add(style)
        await self._session.flush()
        return style

    async def get(self, style_id: uuid.UUID) -> AnswerStyle | None:
        return await self._session.get(AnswerStyle, style_id)

    async def list(self, offset: int = 0, limit: int = 100) -> list[AnswerStyle]:
        result = await self._session.execute(
            select(AnswerStyle).order_by(AnswerStyle.name).offset(offset).limit(limit)
        )
        return list(result.scalars().all())

    async def delete(self, style_id: uuid.UUID) -> None:
        await self._session.execute(delete(AnswerStyle).where(AnswerStyle.id == style_id))

    async def reset_selection(self, style_id: uuid.UUID) -> None:
        await self._session.execute(
            update(Client).where(Client.answer_style_id == style_id).values(answer_style_id=None)
        )
