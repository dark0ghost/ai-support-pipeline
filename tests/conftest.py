import os

import pytest
from sqlalchemy import text as sa_text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings
from app.db.base import Base

# Defaults for unit/API tests. They must be set before app modules are imported,
# because app.core.config validates settings at import time.
os.environ.setdefault("JWT_SECRET", "test-secret-key-0123456789abcdef0123456789")
os.environ.setdefault("JWT_ACCESS_TTL_MINUTES", "15")
os.environ.setdefault("JWT_REFRESH_TTL_DAYS", "30")
os.environ.setdefault("ENVIRONMENT", "test")


@pytest.fixture()
async def db_session():
    """Real PostgreSQL session on a freshly created schema (integration tests)."""
    engine = create_async_engine(settings.db.url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    # Leave the database pristine: without tables and without the alembic
    # version row, so `alembic upgrade head` works from scratch afterwards.
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.execute(sa_text("DROP TABLE IF EXISTS alembic_version"))
    await engine.dispose()


@pytest.fixture()
async def mock_db(tmp_path):
    """Fully offline database: SQLite with the real schema (mock integration tests).

    Yields a setup session; `session.bind` is the engine, so tests can build
    additional session factories from it (mirrors the `db_session` fixture).
    """
    from tests.mock_db import create_mock_db

    engine, factory = await create_mock_db(tmp_path / "mock-integration.db")
    async with factory() as session:
        yield session
    await engine.dispose()
