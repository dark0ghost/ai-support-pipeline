"""Fully offline database for mock integration tests and benchmarks.

SQLite (via aiosqlite) stands in for PostgreSQL and runs the real ORM schema,
so repositories, services and routes are exercised unmodified. Pragmas make
the behaviour reasonably close to PostgreSQL:

- WAL journal: readers do not block behind the writer;
- foreign_keys=ON: FK constraints are enforced like on PostgreSQL;
- busy timeout: concurrent writers wait for the lock instead of failing.
"""

from pathlib import Path

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.db.base import Base


def create_mock_engine(db_path: Path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        # busy_timeout via sqlite3.connect(timeout): concurrent writers queue up.
        connect_args={"timeout": 30},
        # A fresh connection per checkout: request handlers and their background
        # tasks can never deadlock over a pooled connection limit.
        poolclass=NullPool,
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


async def create_mock_db(db_path: Path):
    """Create the schema and return (engine, session_factory)."""
    engine = create_mock_engine(db_path)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )
    return engine, factory
