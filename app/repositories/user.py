import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ROLE_CLIENT, User


class UserRepository:
    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        email: str,
        password_hash: str,
        role: str = ROLE_CLIENT,
        client_id: uuid.UUID | None = None,
        is_active: bool = True,
    ) -> User:
        user = User(
            email=email,
            password_hash=password_hash,
            role=role,
            client_id=client_id,
            is_active=is_active,
        )
        self._session.add(user)
        await self._session.flush()
        return user

    async def get(self, user_id: uuid.UUID) -> User | None:
        return await self._session.get(User, user_id)

    async def get_by_email(self, email: str) -> User | None:
        result = await self._session.execute(select(User).where(User.email == email))
        return result.scalar_one_or_none()

    async def list(
        self,
        offset: int = 0,
        limit: int = 50,
        client_id: uuid.UUID | None = None,
    ) -> tuple[list[User], int]:
        query = select(User)
        count_query = select(func.count()).select_from(User)
        if client_id is not None:
            query = query.where(User.client_id == client_id)
            count_query = count_query.where(User.client_id == client_id)
        total = await self._session.scalar(count_query)
        query = query.order_by(User.created_at).offset(offset).limit(limit)
        result = await self._session.execute(query)
        return list(result.scalars().all()), total or 0
