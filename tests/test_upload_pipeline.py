

import pytest

from app.core.errors import AppError
from app.pipelines.graphs import build_answer_graph, build_upload_graph
from app.pipelines.services import KnowledgeService
from app.repositories import ClientRepository, QaPairRepository
from tests.fakes import FakeChatModel, FakeEmbedder, FakeVectorStore, stage_failure

pytestmark = pytest.mark.integration


@pytest.fixture()
async def client_id(db_session):
    clients = ClientRepository(db_session)
    client = await clients.create(name="Pipeline Client")
    await db_session.commit()
    return client.id


def make_service(db_session, *, adapt_replies=None, draft_replies=None, style_replies=None,
                 adapt_error=None, style_error=None, store=None):
    store = store or FakeVectorStore()
    adapt_model = FakeChatModel(replies=adapt_replies, error=adapt_error)
    draft_model = FakeChatModel(replies=draft_replies)
    style_model = FakeChatModel(replies=style_replies, error=style_error)
    embedder = FakeEmbedder()
    upload_graph = build_upload_graph(adapt_model, embedder, store)
    answer_graph = build_answer_graph(embedder, store, draft_model, style_model)
    service = KnowledgeService(db_session, store, upload_graph, answer_graph)
    return service, store, adapt_model, draft_model, style_model


async def test_upload_pair_saved_with_adapted_question(db_session, client_id):
    service, store, adapt_model, _, _ = make_service(
        db_session, adapt_replies=["Как вернуть деньги?"]
    )

    result = await service.upload_pair(
        client_id, "как вернуть деньги??", "Верните товар в течение 14 дней"
    )

    assert result.adapted_question == "Как вернуть деньги?"
    assert result.question == "как вернуть деньги??"

    # The point is in the vector store.
    assert len(store.upsert_calls) == 1
    point = store.points[result.qa_id]
    assert point["question"] == "как вернуть деньги??"
    assert point["answer"] == "Верните товар в течение 14 дней"
    assert point["client_id"] == client_id

    # The row is committed in PostgreSQL with the adapted question.
    row = await QaPairRepository(db_session).get(result.qa_id)
    assert row is not None
    assert row.adapted_question == "Как вернуть деньги?"
    assert row.client_id == client_id


async def test_qdrant_failure_rolls_back_and_leaves_no_row(db_session, client_id):
    store = FakeVectorStore(upsert_error=stage_failure("store"))
    service, store, _, _, _ = make_service(db_session, store=store)

    with pytest.raises(Exception) as exc_info:
        await service.upload_pair(client_id, "вопрос", "ответ")
    assert exc_info.value.code == "upstream_unavailable"

    await db_session.rollback()
    # No row, no point: the upload left nothing behind.
    pairs, total = await QaPairRepository(db_session).list(client_id=client_id)
    assert pairs == [] and total == 0
    assert store.points == {}


async def test_llm_failure_leaves_nothing(db_session, client_id):
    service, store, adapt_model, _, _ = make_service(
        db_session, adapt_error=stage_failure("adapt")
    )

    with pytest.raises(Exception) as exc_info:
        await service.upload_pair(client_id, "вопрос", "ответ")
    assert exc_info.value.details["stage"] == "adapt"

    await db_session.rollback()
    assert store.upsert_calls == []  # store was never reached
    assert store.points == {}
    pairs, _ = await QaPairRepository(db_session).list(client_id=client_id)
    assert pairs == []


async def test_commit_failure_after_upsert_deletes_orphan_point(db_session, client_id, monkeypatch):
    service, store, _, _, _ = make_service(db_session, adapt_replies=["адаптированный вопрос"])

    from unittest.mock import AsyncMock

    monkeypatch.setattr(
        db_session, "commit", AsyncMock(side_effect=Exception("db down at commit"))
    )

    with pytest.raises(AppError) as exc_info:
        await service.upload_pair(client_id, "вопрос", "ответ")
    assert exc_info.value.details["stage"] == "store"

    # Compensating deletion removed the point upserted before the failed commit.
    assert len(store.upsert_calls) == 1
    assert store.delete_calls == store.upsert_calls
    assert store.points == {}

    await db_session.rollback()
