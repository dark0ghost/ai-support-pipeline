"""API tests for /api/v1 endpoints (spec knowledge-base + answer-generation)."""

import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.routes import integration as integration_routes
from app.core.security import generate_api_key, hash_api_key, hash_password
from app.db.engine import get_session
from app.main import create_app
from app.pipelines import Pipelines
from app.pipelines.graphs import build_answer_graph, build_upload_graph
from app.repositories import ApiKeyRepository, ClientRepository, UserRepository
from tests.fakes import FakeChatModel, FakeEmbedder, FakeVectorStore, stage_failure

pytestmark = pytest.mark.integration


@pytest.fixture()
async def env(db_session, monkeypatch):
    """Client A with an API key, fakes in place of LLM/embedder/store."""
    clients = ClientRepository(db_session)
    client_a = await clients.create(name="Client A")
    users = UserRepository(db_session)
    await users.create(
        email=f"api-{uuid.uuid4().hex[:6]}@example.com",
        password_hash=hash_password("password-123"),
        client_id=client_a.id,
    )
    await db_session.commit()

    keys = ApiKeyRepository(db_session)
    raw_key = generate_api_key()
    api_key = await keys.create(client_id=client_a.id, key_hash=hash_api_key(raw_key), name="test")
    await db_session.commit()

    adapt_model = FakeChatModel(replies=["как вернуть деньги?"])
    draft_model = FakeChatModel(replies=["Верните товар в течение 14 дней."])
    style_model = FakeChatModel(replies=["Стилизованный ответ 🙂"])
    store = FakeVectorStore()
    embedder = FakeEmbedder()
    pipelines = Pipelines(
        upload_graph=build_upload_graph(adapt_model, embedder, store),
        answer_graph=build_answer_graph(embedder, store, draft_model, style_model),
        store=store,
    )

    # Background last_used_at task uses its own session: point it at the test engine.
    from sqlalchemy.ext.asyncio import async_sessionmaker

    monkeypatch.setattr(integration_routes, "session_factory", async_sessionmaker(db_session.bind))

    test_app = create_app()

    async def override_session():
        yield db_session

    test_app.dependency_overrides[get_session] = override_session
    from app.pipelines import get_pipelines

    test_app.dependency_overrides[get_pipelines] = lambda: pipelines

    return {
        "app": test_app,
        "client_a": client_a,
        "raw_key": raw_key,
        "api_key": api_key,
        "store": store,
        "adapt_model": adapt_model,
        "draft_model": draft_model,
        "style_model": style_model,
        "embedder": embedder,
    }


async def call(env, method: str, path: str, **kwargs):
    async with AsyncClient(
        transport=ASGITransport(app=env["app"]), base_url="http://test"
    ) as client:
        return await client.request(
            method, path, headers={"X-API-Key": env["raw_key"]}, **kwargs
        )


async def test_upload_pair_via_api_key(env, db_session):
    response = await call(
        env,
        "POST",
        "/api/v1/qa-pairs",
        json={"question": "как вернуть деньги??", "answer": "Верните товар в течение 14 дней"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["question"] == "как вернуть деньги??"
    assert body["adapted_question"] == "как вернуть деньги?"
    assert body["answer"] == "Верните товар в течение 14 дней"
    assert body["id"]

    # The pair is searchable by its client.
    found = await env["store"].search(
        client_id=env["client_a"].id, vector=env["embedder"].vector_for("как вернуть деньги?")
    )
    assert len(found) == 1


async def test_answer_close_question_no_style(env):
    await call(
        env,
        "POST",
        "/api/v1/qa-pairs",
        json={"question": "как вернуть деньги??", "answer": "Верните товар в течение 14 дней"},
    )
    response = await call(env, "POST", "/api/v1/answers", json={"question": "как вернуть деньги?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["answer"] == "Верните товар в течение 14 дней."
    assert body["style"] is None
    assert len(body["sources"]) == 1
    assert body["sources"][0]["question"] == "как вернуть деньги??"
    assert body["sources"][0]["score"] >= 0.5


async def test_answer_no_match_empty_base(env):
    response = await call(env, "POST", "/api/v1/answers", json={"question": "когда доставка?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "no_match"
    assert body["answer"] is None
    assert body["sources"] == []


async def test_answer_with_style(env, db_session):
    from app.repositories import AnswerStyleRepository

    styles = AnswerStyleRepository(db_session)
    style = await styles.create(name="дружелюбный", instruction="Отвечай тепло и на «вы»")
    env["client_a"].answer_style_id = style.id
    await db_session.commit()

    await call(
        env,
        "POST",
        "/api/v1/qa-pairs",
        json={"question": "как вернуть деньги??", "answer": "Верните товар в течение 14 дней"},
    )
    response = await call(env, "POST", "/api/v1/answers", json={"question": "как вернуть деньги?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["answer"] == "Стилизованный ответ 🙂"
    assert body["style"]["name"] == "дружелюбный"
    assert body["style"]["id"] == str(style.id)


async def test_client_id_field_rejected(env):
    response = await call(
        env,
        "POST",
        "/api/v1/qa-pairs",
        json={
            "question": "вопрос",
            "answer": "ответ",
            "client_id": str(uuid.uuid4()),
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_length_limits(env):
    too_long_question = "в" * 4001
    response = await call(
        env, "POST", "/api/v1/qa-pairs", json={"question": too_long_question, "answer": "а"}
    )
    assert response.status_code == 422

    too_long_answer = "а" * 8001
    response = await call(
        env, "POST", "/api/v1/qa-pairs", json={"question": "в", "answer": too_long_answer}
    )
    assert response.status_code == 422

    empty = await call(env, "POST", "/api/v1/qa-pairs", json={"question": "в", "answer": ""})
    assert empty.status_code == 422

    empty_answer_request = await call(env, "POST", "/api/v1/answers", json={"question": ""})
    assert empty_answer_request.status_code == 422


async def test_upload_store_failure_502(env, db_session):
    env["store"].upsert_error = stage_failure("store")
    response = await call(
        env, "POST", "/api/v1/qa-pairs", json={"question": "в", "answer": "а"}
    )
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "upstream_unavailable"
    assert error["details"]["stage"] == "store"


async def test_answer_style_llm_failure_502_without_answer(env, db_session):
    from app.repositories import AnswerStyleRepository

    styles = AnswerStyleRepository(db_session)
    style = await styles.create(name="строгий", instruction="Кратко")
    env["client_a"].answer_style_id = style.id
    await db_session.commit()
    env["style_model"].error = stage_failure("style")

    await call(
        env,
        "POST",
        "/api/v1/qa-pairs",
        json={"question": "как вернуть деньги??", "answer": "ответ"},
    )
    response = await call(env, "POST", "/api/v1/answers", json={"question": "как вернуть деньги?"})
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "upstream_unavailable"
    assert error["details"]["stage"] == "style"
    assert "answer" not in error  # no partial text


async def test_api_key_required(env):
    async with AsyncClient(
        transport=ASGITransport(app=env["app"]), base_url="http://test"
    ) as client:
        no_key = await client.post("/api/v1/answers", json={"question": "в"})
        wrong_key = await client.post(
            "/api/v1/answers", json={"question": "в"}, headers={"X-API-Key": "sk_" + "x" * 43}
        )
    assert no_key.status_code == 401
    assert wrong_key.status_code == 401


async def test_last_used_at_updated_by_background_task(env, db_session):
    await call(env, "POST", "/api/v1/answers", json={"question": "любой вопрос"})

    keys = ApiKeyRepository(db_session)
    key = await keys.get(env["api_key"].id)
    await db_session.refresh(key)
    assert key.last_used_at is not None
