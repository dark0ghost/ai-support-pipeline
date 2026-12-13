from dataclasses import dataclass
from uuid import UUID

from qdrant_client import AsyncQdrantClient, models

from app.core.config import EmbeddingSettings, QdrantSettings, RetrievalSettings
from app.core.errors import upstream_failure


class DimensionMismatch(Exception):
    """The existing collection dimension differs from the configured one."""

    def __init__(self, expected: int, actual: int):
        self.expected = expected
        self.actual = actual
        super().__init__(f"Collection dimension {actual} != configured {expected}")


@dataclass(frozen=True)
class ScoredPair:
    qa_id: UUID
    question: str
    answer: str
    score: float


class QdrantVectorStore:
    """Single shared collection with a mandatory client_id filter (design decision 3).

    Point id equals the pair id: PostgreSQL stays the source of truth.
    """

    STORE_STAGE = "store"
    RETRIEVE_STAGE = "retrieve"

    def __init__(
        self,
        qdrant: QdrantSettings,
        embedding: EmbeddingSettings,
        retrieval: RetrievalSettings,
        client: AsyncQdrantClient | None = None,
    ):
        self._client = client or AsyncQdrantClient(
            host=qdrant.host, port=qdrant.port, timeout=qdrant.timeout
        )
        self._collection = qdrant.collection_name
        self._dimension = embedding.dimension
        self._top_k = retrieval.top_k
        self._threshold = retrieval.score_threshold

    @property
    def collection_name(self) -> str:
        return self._collection

    async def ensure_collection(self) -> None:
        """Create the collection and the client_id index, validate dimension."""
        if await self._client.collection_exists(self._collection):
            info = await self._client.get_collection(self._collection)
            vectors = info.config.params.vectors
            size = vectors.size if hasattr(vectors, "size") else None
            if size is not None and size != self._dimension:
                raise DimensionMismatch(expected=self._dimension, actual=size)
            return
        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=self._dimension, distance=models.Distance.COSINE
            ),
        )
        await self._client.create_payload_index(
            collection_name=self._collection,
            field_name="client_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    async def upsert_pair(
        self,
        client_id: UUID,
        qa_id: UUID,
        question: str,
        answer: str,
        vector: list[float],
    ) -> None:
        try:
            await self._client.upsert(
                collection_name=self._collection,
                points=[
                    models.PointStruct(
                        id=str(qa_id),
                        vector=vector,
                        payload={
                            "client_id": str(client_id),
                            "qa_id": str(qa_id),
                            "question": question,
                            "answer": answer,
                        },
                    )
                ],
            )
        except Exception as exc:
            raise upstream_failure(self.STORE_STAGE, type(exc).__name__) from exc

    async def delete_pair(self, qa_id: UUID) -> None:
        try:
            await self._client.delete(
                collection_name=self._collection,
                points_selector=models.PointIdsList(points=[str(qa_id)]),
            )
        except Exception as exc:
            raise upstream_failure(self.STORE_STAGE, type(exc).__name__) from exc

    async def search(
        self,
        client_id: UUID,
        vector: list[float],
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[ScoredPair]:
        """Search pairs of one client only. `client_id` is mandatory: every
        query to the shared collection must be limited to the caller's data."""
        if not client_id:
            # Spec: without a client the vector store is not queried at all.
            raise ValueError("client_id is required for search")
        threshold = self._threshold if score_threshold is None else score_threshold
        try:
            result = await self._client.query_points(
                collection_name=self._collection,
                query=vector,
                limit=top_k or self._top_k,
                with_payload=True,
                query_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="client_id",
                            match=models.MatchValue(value=str(client_id)),
                        )
                    ]
                ),
            )
        except Exception as exc:
            raise upstream_failure(self.RETRIEVE_STAGE, type(exc).__name__) from exc
        return [
            ScoredPair(
                qa_id=UUID(point.payload["qa_id"]),
                question=point.payload["question"],
                answer=point.payload["answer"],
                score=point.score,
            )
            for point in result.points
            if point.score >= threshold
        ]

    async def check_ready(self) -> None:
        """Readiness: the collection is reachable and its dimension matches."""
        try:
            await self.ensure_collection()
        except DimensionMismatch:
            raise
        except Exception as exc:
            raise upstream_failure("qdrant", type(exc).__name__) from exc

    async def close(self) -> None:
        await self._client.close()
