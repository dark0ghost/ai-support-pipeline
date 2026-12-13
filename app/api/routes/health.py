from fastapi import APIRouter, Depends
from sqlalchemy import text

from app.core.errors import AppError
from app.db.engine import session_factory
from app.vector import QdrantVectorStore, get_vector_store

router = APIRouter()


@router.get("/health/ready")
async def ready(store: QdrantVectorStore = Depends(get_vector_store)) -> dict[str, str]:
    """Readiness: PostgreSQL and Qdrant must both be available."""
    try:
        async with session_factory() as session:
            await session.execute(text("SELECT 1"))
    except Exception as exc:
        raise AppError(
            code="not_ready",
            message="PostgreSQL is unavailable",
            status_code=503,
            details={"storage": "postgres"},
        ) from exc

    try:
        await store.check_ready()
    except Exception as exc:
        raise AppError(
            code="not_ready",
            message="Qdrant is unavailable",
            status_code=503,
            details={"storage": "qdrant"},
        ) from exc
    return {"status": "ok"}
