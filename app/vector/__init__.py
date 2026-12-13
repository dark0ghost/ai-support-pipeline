from app.core.config import settings
from app.vector.store import QdrantVectorStore, ScoredPair

_store: QdrantVectorStore | None = None


def get_vector_store() -> QdrantVectorStore:
    """Process-wide vector store built once from configuration."""
    global _store
    if _store is None:
        _store = QdrantVectorStore(settings.qdrant, settings.embedding, settings.retrieval)
    return _store


def set_vector_store(store: QdrantVectorStore | None) -> None:
    global _store
    _store = store


__all__ = ["QdrantVectorStore", "ScoredPair", "get_vector_store", "set_vector_store"]
