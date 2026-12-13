import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.routes import health as health_routes
from app.main import create_app
from app.vector import QdrantVectorStore, get_vector_store

pytestmark = pytest.mark.integration


@pytest.fixture()
def health_factory(db_session, monkeypatch):
    """Point the readiness endpoint at the test engine (same event loop)."""
    factory = async_sessionmaker(db_session.bind)
    monkeypatch.setattr(health_routes, "session_factory", factory)
    return factory


async def call(db_session=None):
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.get("/health/ready")


class BrokenStore(QdrantVectorStore):
    """A store whose storage is always unreachable."""

    def __init__(self):
        # No connection is ever made: check_ready is overridden.
        pass

    async def check_ready(self):
        raise RuntimeError("connection refused")


async def test_ready_200_when_storages_available(health_factory):
    response = await call()
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_ready_503_names_qdrant_when_unreachable(health_factory, monkeypatch):
    app = create_app()
    app.dependency_overrides[get_vector_store] = lambda: BrokenStore()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health/ready")
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "not_ready"
    assert error["details"]["storage"] == "qdrant"


async def test_ready_503_names_postgres_when_unreachable(health_factory, monkeypatch):
    # A factory pointing at a closed port instead of the real PostgreSQL.
    broken_engine = create_async_engine(
        "postgresql+asyncpg://postgres:postgres@localhost:59999/none"
    )
    monkeypatch.setattr(health_routes, "session_factory", async_sessionmaker(broken_engine))

    response = await call()
    await broken_engine.dispose()

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "not_ready"
    assert error["details"]["storage"] == "postgres"
