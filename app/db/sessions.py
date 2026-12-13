import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.core.config import settings
from app.core.jwt import create_access_token, create_refresh_token
from app.core.security import hash_refresh_token
from app.models import Session, User
from app.repositories import SessionRepository, UserRepository

_session_repo_name = "SessionRepository"


@dataclass(frozen=True)
class TokenPair:
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class SessionService:
    """Issues and revokes JWT sessions backed by the sessions table."""

    def __init__(self, session_repo: SessionRepository, user_repo: UserRepository):
        self._sessions = session_repo
        self._users = user_repo

    async def create_for_user(self, user_id: uuid.UUID) -> TokenPair:
        refresh_token = create_refresh_token()
        user_session = Session(
            user_id=user_id,
            refresh_token_hash=hash_refresh_token(refresh_token),
            expires_at=datetime.now(UTC) + timedelta(days=settings.jwt.refresh_ttl_days),
        )
        await self._sessions.create(user_session)
        access_token = create_access_token(user_id, user_session.id)
        return TokenPair(access_token=access_token, refresh_token=refresh_token)

    async def get_active_session(self, session_id: uuid.UUID) -> Session | None:
        user_session = await self._sessions.get(session_id)
        if user_session is None:
            return None
        now = datetime.now(UTC)
        if user_session.revoked_at is not None:
            return None
        expires_at = user_session.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at <= now:
            return None
        return user_session

    async def rotate(self, refresh_token: str) -> TokenPair | None:
        """Exchange a valid refresh token for a new pair, invalidating the old one."""
        user_session = await self._sessions.get_by_refresh_hash(hash_refresh_token(refresh_token))
        if user_session is None:
            return None
        if user_session.revoked_at is not None:
            return None
        now = datetime.now(UTC)
        expires_at = user_session.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at <= now:
            return None

        await self._sessions.revoke(user_session.id, now)
        return await self.create_for_user(user_session.user_id)

    async def revoke_by_refresh_token(self, refresh_token: str) -> None:
        user_session = await self._sessions.get_by_refresh_hash(hash_refresh_token(refresh_token))
        if user_session is not None:
            await self._sessions.revoke(user_session.id, datetime.now(UTC))

    async def revoke(self, session_id: uuid.UUID) -> None:
        await self._sessions.revoke(session_id, datetime.now(UTC))

    async def revoke_all_for_user(self, user_id: uuid.UUID) -> int:
        return await self._sessions.revoke_all_for_user(user_id, datetime.now(UTC))

    async def revoke_all_for_client(self, client_id: uuid.UUID) -> int:
        return await self._sessions.revoke_all_for_client(client_id, datetime.now(UTC))

    async def user_for_session(self, session: Session) -> User | None:
        return await self._users.get(session.user_id)
