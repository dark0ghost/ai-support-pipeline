"""Fakes for pipeline tests: no network, deterministic vectors."""

import asyncio
import hashlib
import math
import random
from uuid import UUID

from app.core.errors import upstream_failure
from app.vector.store import ScoredPair


class FakeChatModel:
    """Scripted chat model: records calls, raises when configured.

    `latency` (plus uniform `jitter`) simulates real model response time in
    benchmarks and load tests without touching the network.
    """

    def __init__(
        self,
        replies: list[str] | None = None,
        error: Exception | None = None,
        latency: float = 0.0,
        jitter: float = 0.0,
    ):
        self.replies = list(replies or [])
        self.error = error
        self.latency = latency
        self.jitter = jitter
        self.calls: list[tuple[str, str]] = []
        self.durations: list[float] = []

    async def complete(self, system: str, user: str) -> str:
        started = asyncio.get_event_loop().time()
        if self.latency or self.jitter:
            await asyncio.sleep(self.latency + random.uniform(0, self.jitter))
        self.calls.append((system, user))
        self.durations.append(asyncio.get_event_loop().time() - started)
        if self.error is not None:
            raise self.error
        return self.replies.pop(0) if self.replies else "фейковый ответ"


class FakeEmbedder:
    """Each unique text maps to its own axis: same text -> same vector (score 1),
    different texts are near-orthogonal (score ~0)."""

    def __init__(self, dimension: int = 64, latency: float = 0.0, jitter: float = 0.0):
        self.dimension = dimension
        self.latency = latency
        self.jitter = jitter
        self.calls: list[str] = []
        self.durations: list[float] = []

    def vector_for(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        index = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % self.dimension
        vector[index] = 1.0
        return vector

    async def embed(self, texts: list[str]) -> list[list[float]]:
        started = asyncio.get_event_loop().time()
        if self.latency or self.jitter:
            await asyncio.sleep(self.latency + random.uniform(0, self.jitter))
        self.calls.extend(texts)
        self.durations.append(asyncio.get_event_loop().time() - started)
        return [self.vector_for(text) for text in texts]


class FakeVectorStore:
    """In-memory store with cosine search; mirrors the real error contract."""

    def __init__(
        self,
        score_threshold: float = 0.5,
        top_k: int = 5,
        upsert_error: Exception | None = None,
        delete_error: Exception | None = None,
    ):
        self.points: dict[UUID, dict] = {}
        self.upsert_calls: list[UUID] = []
        self.delete_calls: list[UUID] = []
        self.upsert_error = upsert_error
        self.delete_error = delete_error
        self.score_threshold = score_threshold
        self.top_k = top_k

    async def ensure_collection(self) -> None:
        return None

    async def check_ready(self) -> None:
        """Mirror of the real store's readiness probe."""
        return None

    async def upsert_pair(self, client_id: UUID, qa_id: UUID, question: str, answer: str, vector):
        self.upsert_calls.append(qa_id)
        if self.upsert_error is not None:
            raise self.upsert_error
        self.points[qa_id] = {
            "client_id": client_id,
            "vector": vector,
            "question": question,
            "answer": answer,
        }

    async def delete_pair(self, qa_id: UUID) -> None:
        self.delete_calls.append(qa_id)
        if self.delete_error is not None:
            # Failure happens before the point is removed: pair stays searchable.
            raise self.delete_error
        self.points.pop(qa_id, None)

    async def search(self, client_id: UUID, vector, top_k=None, score_threshold=None):
        if not client_id:
            raise ValueError("client_id is required for search")
        threshold = self.score_threshold if score_threshold is None else score_threshold
        scored = []
        for qa_id, point in self.points.items():
            if point["client_id"] != client_id:
                continue
            score = _cosine(vector, point["vector"])
            if score >= threshold:
                scored.append(
                    ScoredPair(
                        qa_id=qa_id,
                        question=point["question"],
                        answer=point["answer"],
                        score=score,
                    )
                )
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[: top_k or self.top_k]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def stage_failure(stage: str) -> Exception:
    """Error a real adapter would raise for a failed stage."""
    return upstream_failure(stage, "SimulatedFailure")
