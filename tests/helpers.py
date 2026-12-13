from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import Depends
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_api_key_client
from app.core.jwt import create_access_token
from app.db.engine import get_session
from app.main import create_app
from app.models import ROLE_ADMIN, Session
from app.repositories import UserRepository

"""Shared helpers for integration tests of HTTP endpoints."""


def build_test_app(db_session: AsyncSession):
    """Real application with the DB dependency pointed at the test session."""
    test_app = create_app()

    async def override_session():
        yield db_session

    test_app.dependency_overrides = {**test_app.dependency_overrides, get_session: override_session}
    return test_app


async def call(db_session, method: str, path: str, **kwargs):
    async with AsyncClient(
        transport=ASGITransport(app=build_test_app(db_session)), base_url="http://test"
    ) as client:
        return await client.request(method, path, **kwargs)


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def login(db_session, email: str, password: str) -> dict:
    response = await call(
        db_session, "POST", "/cabinet/v1/auth/login", json={"email": email, "password": password}
    )
    assert response.status_code == 200, response.text
    return response.json()


async def token_for(db_session, user) -> str:
    """Issue a session row for the user and return its access token."""
    session_row = Session(
        user_id=user.id,
        refresh_token_hash=uuid4().hex,
        expires_at=datetime.now(UTC) + timedelta(days=1),
    )
    db_session.add(session_row)
    await db_session.commit()
    return create_access_token(user.id, session_row.id)


async def admin_token(db_session, email: str = "admin-it@example.com") -> str:
    users = UserRepository(db_session)
    admin = await users.create(
        email=email, password_hash="integration-hash", role=ROLE_ADMIN
    )
    await db_session.commit()
    return await token_for(db_session, admin)


def add_api_ping(app) -> None:
    """Stand-in for /api/v1/answers, which arrives with the pipeline tasks."""

    @app.get("/api/v1/ping")
    async def api_ping(api_key=Depends(get_api_key_client)):
        return {"client_id": str(api_key.client.id)}
