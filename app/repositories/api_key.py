import uuid
from datetime import datetime

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ApiKey


class ApiKeyRepository:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        client_id: uuid.UUID,
        key_hash: str,
        name: str | None = None,
    ) -> ApiKey:
        api_key = ApiKey(client_id=client_id, key_hash=key_hash, name=name)
        self._session.add(api_key)
        await self._session.flush()
        return api_key

    async def get(self, key_id: uuid.UUID) -> ApiKey | None:
        return await self._session.get(ApiKey, key_id)

    async def get_by_hash(self, key_hash: str) -> ApiKey | None:
        result = await self._session.execute(select(ApiKey).where(ApiKey.key_hash == key_hash))
        return result.scalar_one_or_none()

    async def list(
        self, client_id: uuid.UUID, offset: int = 0, limit: int = 50
    ) -> tuple[list[ApiKey], int]:
        # client_id is mandatory: keys of other clients are never visible here.
        count_query = (
            select(func.count()).select_from(ApiKey).where(ApiKey.client_id == client_id)
        )
        total = await self._session.scalar(count_query)
        result = await self._session.execute(
            select(ApiKey)
            .where(ApiKey.client_id == client_id)
            .order_by(ApiKey.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(result.scalars().all()), total or 0

    async def revoke(self, key_id: uuid.UUID, now: datetime) -> int:
        result = await self._session.execute(
            update(ApiKey)
            .where(ApiKey.id == key_id, ApiKey.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        return result.rowcount or 0

    async def revoke_all_for_client(self, client_id: uuid.UUID, now: datetime) -> int:
        result = await self._session.execute(
            update(ApiKey)
            .where(ApiKey.client_id == client_id, ApiKey.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        return result.rowcount or 0

    async def touch(self, key_id: uuid.UUID, now: datetime) -> None:
        await self._session.execute(
            update(ApiKey).where(ApiKey.id == key_id).values(last_used_at=now)
        )
