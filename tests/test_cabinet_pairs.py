import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.jwt import create_access_token
from app.core.security import hash_password
from app.db.engine import get_session
from app.main import create_app
from app.models import Session
from app.pipelines import Pipelines, get_pipelines
from app.pipelines.graphs import build_answer_graph, build_upload_graph
from app.repositories import ClientRepository, QaPairRepository, UserRepository
from tests.fakes import FakeChatModel, FakeEmbedder, FakeVectorStore, stage_failure

pytestmark = pytest.mark.integration


@pytest.fixture()
async def env(db_session, monkeypatch):
    clients = ClientRepository(db_session)
    client_a = await clients.create(name="Client A")
    client_b = await clients.create(name="Client B")
    users = UserRepository(db_session)
    user_a = await users.create(
        email=f"cab-{uuid.uuid4().hex[:6]}@example.com",
        password_hash=hash_password("password-123"),
        client_id=client_a.id,
    )
    await db_session.commit()

    # Session for user A.
    session_row = Session(
        user_id=user_a.id,
        refresh_token_hash=uuid.uuid4().hex,
        expires_at=datetime.now(UTC) + timedelta(days=1),
    )
    db_session.add(session_row)
    await db_session.commit()
    token = create_access_token(user_a.id, session_row.id)

    adapt_model = FakeChatModel(replies=["как вернуть деньги?"])
    store = FakeVectorStore()
    embedder = FakeEmbedder()
    pipelines = Pipelines(
        upload_graph=build_upload_graph(adapt_model, embedder, store),
        answer_graph=build_answer_graph(embedder, store, FakeChatModel(), FakeChatModel()),
        store=store,
    )

    test_app = create_app()

    async def override_session():
        yield db_session

    test_app.dependency_overrides[get_session] = override_session
    test_app.dependency_overrides[get_pipelines] = lambda: pipelines

    return {
        "app": test_app,
        "db_session": db_session,
        "client_a": client_a,
        "client_b": client_b,
        "user_a": user_a,
        "headers": {"Authorization": f"Bearer {token}"},
        "store": store,
    }


async def call(env, method: str, path: str, **kwargs):
    async with AsyncClient(
        transport=ASGITransport(app=env["app"]), base_url="http://test"
    ) as client:
        return await client.request(method, path, headers=env["headers"], **kwargs)


async def test_create_list_pairs(env):
    created = await call(
        env, "POST", "/cabinet/v1/qa-pairs",
        json={"question": "как вернуть деньги??", "answer": "Верните товар в течение 14 дней"},
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["adapted_question"] == "как вернуть деньги?"

    listing = await call(env, "GET", "/cabinet/v1/qa-pairs")
    assert listing.status_code == 200
    data = listing.json()
    assert data["total"] == 1
    assert data["items"][0]["question"] == "как вернуть деньги??"
    assert data["items"][0]["adapted_question"] == "как вернуть деньги?"


async def test_list_only_own_client_pairs(env, db_session):
    pairs = QaPairRepository(db_session)
    await pairs.create(
        client_id=env["client_b"].id,
        question="чужая пара",
        adapted_question="чужая пара",
        answer="чужой ответ",
    )
    await db_session.commit()

    await call(
        env, "POST", "/cabinet/v1/qa-pairs",
        json={"question": "своя пара", "answer": "свой ответ"},
    )

    listing = await call(env, "GET", "/cabinet/v1/qa-pairs")
    assert listing.json()["total"] == 1
    assert listing.json()["items"][0]["question"] == "своя пара"


async def test_delete_pair_removes_from_list_and_search(env):
    created = await call(
        env, "POST", "/cabinet/v1/qa-pairs",
        json={"question": "как вернуть деньги??", "answer": "ответ"},
    )
    qa_id = created.json()["id"]

    deleted = await call(env, "DELETE", f"/cabinet/v1/qa-pairs/{qa_id}")
    assert deleted.status_code == 204

    listing = await call(env, "GET", "/cabinet/v1/qa-pairs")
    assert listing.json()["total"] == 0

    from tests.fakes import FakeEmbedder

    found = await env["store"].search(
        client_id=env["client_a"].id, vector=FakeEmbedder().vector_for("как вернуть деньги?")
    )
    assert found == []


async def test_qdrant_failure_keeps_pair_and_returns_502(env):
    created = await call(
        env, "POST", "/cabinet/v1/qa-pairs",
        json={"question": "как вернуть деньги??", "answer": "ответ"},
    )
    qa_id = created.json()["id"]

    env["store"].delete_error = stage_failure("store")
    failed = await call(env, "DELETE", f"/cabinet/v1/qa-pairs/{qa_id}")
    assert failed.status_code == 502
    assert failed.json()["error"]["details"]["stage"] == "store"

    # The pair remains in the list and in search.
    listing = await call(env, "GET", "/cabinet/v1/qa-pairs")
    assert listing.json()["total"] == 1
    from tests.fakes import FakeEmbedder

    found = await env["store"].search(
        client_id=env["client_a"].id, vector=FakeEmbedder().vector_for("как вернуть деньги?")
    )
    assert len(found) == 1


async def test_retry_after_postgres_failure_completes_deletion(env, db_session, monkeypatch):
    created = await call(
        env, "POST", "/cabinet/v1/qa-pairs",
        json={"question": "как вернуть деньги??", "answer": "ответ"},
    )
    qa_id = created.json()["id"]

    # First attempt: PostgreSQL commit fails after the point was removed.
    monkeypatch.setattr(db_session, "commit", AsyncMock(side_effect=Exception("db down")))
    first = await call(env, "DELETE", f"/cabinet/v1/qa-pairs/{qa_id}")
    assert first.status_code == 502
    monkeypatch.undo()

    await db_session.rollback()

    # The pair is still in the list (row survived), but is not found in search.
    listing = await call(env, "GET", "/cabinet/v1/qa-pairs")
    assert listing.json()["total"] == 1

    from tests.fakes import FakeEmbedder

    found = await env["store"].search(
        client_id=env["client_a"].id, vector=FakeEmbedder().vector_for("как вернуть деньги?")
    )
    assert found == []

    # Repeated delete finishes the operation.
    second = await call(env, "DELETE", f"/cabinet/v1/qa-pairs/{qa_id}")
    assert second.status_code == 204
    listing = await call(env, "GET", "/cabinet/v1/qa-pairs")
    assert listing.json()["total"] == 0


async def test_delete_unknown_or_foreign_pair_404(env, db_session):
    pairs = QaPairRepository(db_session)
    foreign = await pairs.create(
        client_id=env["client_b"].id, question="чужая", adapted_question="чужая", answer="чужой"
    )
    await db_session.commit()

    unknown = await call(env, "DELETE", f"/cabinet/v1/qa-pairs/{uuid.uuid4()}")
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "not_found"

    foreign_delete = await call(env, "DELETE", f"/cabinet/v1/qa-pairs/{foreign.id}")
    assert foreign_delete.status_code == 404
    # The foreign pair is untouched.
    still_there = await pairs.get(foreign.id)
    assert still_there is not None
