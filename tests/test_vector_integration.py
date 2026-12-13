from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient

from app.core.config import EmbeddingSettings, QdrantSettings, RetrievalSettings, settings
from app.vector.store import DimensionMismatch, QdrantVectorStore

pytestmark = pytest.mark.integration

DIMENSION = 4


def make_store(collection: str, dimension: int = DIMENSION, client=None) -> QdrantVectorStore:
    return QdrantVectorStore(
        QdrantSettings(
            host=settings.qdrant.host, port=settings.qdrant.port, collection_name=collection
        ),
        EmbeddingSettings(dimension=dimension, model="test", base_url="http://x", api_key="x"),
        RetrievalSettings(top_k=5, score_threshold=0.5),
        client=client,
    )


@pytest.fixture()
async def collection_name():
    name = f"test-col-{uuid4().hex[:10]}"
    client = AsyncQdrantClient(host=settings.qdrant.host, port=settings.qdrant.port)
    yield name
    await client.delete_collection(name)
    await client.close()


async def test_pair_found_by_owner_not_by_others(collection_name):
    store = make_store(collection_name)
    await store.ensure_collection()

    client_a, client_b = uuid4(), uuid4()
    qa_id = uuid4()
    vector = [0.9, 0.1, 0.1, 0.1]
    await store.upsert_pair(
        client_id=client_a,
        qa_id=qa_id,
        question="как вернуть деньги?",
        answer="Верните товар в течение 14 дней",
        vector=vector,
    )

    # The owner finds the pair.
    found = await store.search(client_id=client_a, vector=vector, score_threshold=0.5, top_k=5)
    assert len(found) == 1
    assert found[0].qa_id == qa_id
    assert found[0].question == "как вернуть деньги?"
    assert found[0].answer == "Верните товар в течение 14 дней"
    assert found[0].score >= 0.5

    # Another client gets nothing, even with the identical vector.
    stranger = await store.search(client_id=client_b, vector=vector, score_threshold=0.5, top_k=5)
    assert stranger == []


async def test_threshold_and_top_k(collection_name):
    store = make_store(collection_name)
    await store.ensure_collection()

    client_id = uuid4()
    # A second pair far away from the query vector.
    await store.upsert_pair(client_id, uuid4(), "близкая пара", "ответ 1", [1.0, 0.0, 0.0, 0.0])
    await store.upsert_pair(client_id, uuid4(), "дальняя пара", "ответ 2", [0.0, 0.0, 0.0, 1.0])

    hits = await store.search(
        client_id=client_id, vector=[1.0, 0.0, 0.0, 0.0], score_threshold=0.99, top_k=5
    )
    assert [h.question for h in hits] == ["близкая пара"]

    everything_below = await store.search(
        client_id=client_id, vector=[0.5, 0.5, 0.0, 0.0], score_threshold=0.999, top_k=5
    )
    assert everything_below == []


async def test_delete_pair_stops_being_found(collection_name):
    store = make_store(collection_name)
    await store.ensure_collection()

    client_id = uuid4()
    qa_id = uuid4()
    vector = [0.5, 0.5, 0.5, 0.5]
    await store.upsert_pair(client_id, qa_id, "вопрос", "ответ", vector)
    await store.delete_pair(qa_id)

    remaining = await store.search(
        client_id=client_id, vector=vector, score_threshold=0.0, top_k=5
    )
    assert remaining == []


async def test_dimension_mismatch_breaks_readiness(collection_name):
    # A store created with dimension 4...
    store = make_store(collection_name, dimension=4)
    await store.ensure_collection()
    await store.close()

    # ...then the same collection is checked with a different dimension:
    # ensure_collection and readiness must both fail.
    wrong = make_store(collection_name, dimension=8)
    with pytest.raises(DimensionMismatch):
        await wrong.ensure_collection()
    with pytest.raises(DimensionMismatch):
        await wrong.check_ready()
    await wrong.close()


async def test_search_requires_client_id(collection_name):
    store = make_store(collection_name)
    await store.ensure_collection()
    with pytest.raises(ValueError):
        await store.search(client_id=None, vector=[0.1] * 4)  # type: ignore[arg-type]
