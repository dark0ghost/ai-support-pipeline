"""Services that run the pipelines against PostgreSQL and the vector store."""

import uuid
from dataclasses import dataclass

from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError, upstream_failure
from app.models import AnswerStyle
from app.repositories import QaPairRepository
from app.vector.store import QdrantVectorStore, ScoredPair

STORE_STAGE = "store"


@dataclass(frozen=True)
class UploadResult:
    qa_id: uuid.UUID
    question: str
    answer: str
    adapted_question: str


@dataclass(frozen=True)
class AnswerResult:
    status: str  # "ok" | "no_match"
    answer: str | None
    sources: list[ScoredPair]
    style: AnswerStyle | None


class KnowledgeService:
    """Upload and answer flows, plus pair listing and deletion."""

    def __init__(
        self,
        session: AsyncSession,
        store: QdrantVectorStore,
        upload_graph: CompiledStateGraph,
        answer_graph: CompiledStateGraph,
    ):
        self._session = session
        self._store = store
        self._upload = upload_graph
        self._answer = answer_graph

    async def upload_pair(
        self,
        client_id: uuid.UUID,
        question: str,
        answer: str,
        created_by: uuid.UUID | None = None,
    ) -> UploadResult:
        state = await self._upload.ainvoke(
            {"question": question, "answer": answer},
            config={
                "configurable": {
                    "session": self._session,
                    "client_id": client_id,
                    "created_by": created_by,
                }
            },
        )
        return UploadResult(
            qa_id=uuid.UUID(state["qa_id"]),
            question=question,
            answer=answer,
            adapted_question=state["adapted_question"],
        )

    async def generate_answer(
        self,
        client_id: uuid.UUID,
        question: str,
        style: AnswerStyle | None = None,
    ) -> AnswerResult:
        state = await self._answer.ainvoke(
            {
                "question": question,
                "style_instruction": style.instruction if style else "",
            },
            config={"configurable": {"client_id": client_id}},
        )
        matches: list[ScoredPair] = state["matches"]
        if not matches:
            return AnswerResult(status="no_match", answer=None, sources=[], style=None)
        return AnswerResult(
            status="ok",
            answer=state["final_answer"],
            sources=matches,
            style=style,
        )

    async def list_pairs(
        self, client_id: uuid.UUID, offset: int = 0, limit: int = 50
    ) -> tuple[list, int]:
        # client_id is mandatory: only the caller's pairs are visible.
        return await QaPairRepository(self._session).list(
            client_id=client_id, offset=offset, limit=limit
        )

    async def delete_pair(self, client_id: uuid.UUID, qa_id: uuid.UUID) -> None:
        """Decision 4 order: the point in Qdrant first, then the row in PostgreSQL.

        - Qdrant failure: pair remains in the list and in search (HTTP 502);
        - PostgreSQL failure: pair remains in the list but is not found by
          search anymore; a repeated delete finishes the operation.
        """
        pair = await QaPairRepository(self._session).get(qa_id)
        if pair is None or pair.client_id != client_id:
            # Another client's pair must look like it does not exist.
            raise AppError(code="not_found", message="Pair not found", status_code=404)

        await self._store.delete_pair(qa_id)
        try:
            await QaPairRepository(self._session).delete(qa_id)
            await self._session.commit()
        except Exception as exc:
            await self._session.rollback()
            raise upstream_failure(STORE_STAGE, type(exc).__name__) from exc
