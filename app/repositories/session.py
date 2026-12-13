import uuid
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Session, User


class SessionRepository:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(self, user_session: Session) -> Session:
        self._session.add(user_session)
        await self._session.flush()
        return user_session

    async def get(self, session_id: uuid.UUID) -> Session | None:
        return await self._session.get(Session, session_id)

    async def get_by_refresh_hash(self, refresh_token_hash: str) -> Session | None:
        result = await self._session.execute(
            select(Session).where(Session.refresh_token_hash == refresh_token_hash)
        )
        return result.scalar_one_or_none()

    async def revoke(self, session_id: uuid.UUID, now: datetime) -> int:
        result = await self._session.execute(
            update(Session)
            .where(Session.id == session_id, Session.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        return result.rowcount or 0

    async def revoke_all_for_user(self, user_id: uuid.UUID, now: datetime) -> int:
        result = await self._session.execute(
            update(Session)
            .where(Session.user_id == user_id, Session.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        return result.rowcount or 0

    async def revoke_all_for_client(self, client_id: uuid.UUID, now: datetime) -> int:
        result = await self._session.execute(
            update(Session)
            .where(Session.user_id.in_(select(User.id).where(User.client_id == client_id)))
            .where(Session.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        return result.rowcount or 0
