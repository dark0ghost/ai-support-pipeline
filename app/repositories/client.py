import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ApiKey, Client, QaPair, User


class ClientRepository:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(self, name: str, is_active: bool = True) -> Client:
        client = Client(name=name, is_active=is_active)
        self._session.add(client)
        await self._session.flush()
        return client

    async def get(self, client_id: uuid.UUID) -> Client | None:
        return await self._session.get(Client, client_id)

    async def list(self, offset: int = 0, limit: int = 50) -> tuple[list[Client], int]:
        total = await self._session.scalar(select(func.count()).select_from(Client))
        result = await self._session.execute(
            select(Client).order_by(Client.created_at).offset(offset).limit(limit)
        )
        return list(result.scalars().all()), total or 0

    async def counts(self, client_id: uuid.UUID) -> dict[str, int]:
        """Card counters: users, API keys and knowledge pairs of the client."""

        async def count(model) -> int:
            value = await self._session.scalar(
                select(func.count()).select_from(model).where(model.client_id == client_id)
            )
            return value or 0

        return {
            "users": await count(User),
            "api_keys": await count(ApiKey),
            "qa_pairs": await count(QaPair),
        }
