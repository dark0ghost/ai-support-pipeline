"""End-to-end scenario on fakes: upload -> answer (with/without style) -> delete -> no_match."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.jwt import create_access_token
from app.core.security import generate_api_key, hash_api_key, hash_password
from app.db.engine import get_session
from app.main import create_app
from app.models import Session
from app.pipelines import Pipelines, get_pipelines
from app.pipelines.graphs import build_answer_graph, build_upload_graph
from app.repositories import ApiKeyRepository, ClientRepository, UserRepository
from tests.fakes import FakeChatModel, FakeEmbedder, FakeVectorStore

pytestmark = pytest.mark.integration


@pytest.fixture()
async def client_a_env(db_session, monkeypatch):
    clients = ClientRepository(db_session)
    client = await clients.create(name="Client A")
    users = UserRepository(db_session)
    user = await users.create(
        email=f"e2e-{uuid.uuid4().hex[:6]}@example.com",
        password_hash=hash_password("password-123"),
        client_id=client.id,
    )
    await db_session.commit()

    keys = ApiKeyRepository(db_session)
    raw_key = generate_api_key()
    await keys.create(client_id=client.id, key_hash=hash_api_key(raw_key))
    await db_session.commit()

    session_row = Session(
        user_id=user.id,
        refresh_token_hash=uuid.uuid4().hex,
        expires_at=datetime.now(UTC) + timedelta(days=1),
    )
    db_session.add(session_row)
    await db_session.commit()
    cabinet_token = create_access_token(user.id, session_row.id)

    # Fakes: the adapter keeps the question unchanged, the draft model echoes,
    # the style model wraps the text.
    adapt_model = FakeChatModel(replies=["как вернуть деньги?"])
    draft_model = FakeChatModel(replies=["Верните товар в течение 14 дней."])
    style_model = FakeChatModel(replies=["Конечно! Верните товар в течение 14 дней 🙂"])
    store = FakeVectorStore()
    embedder = FakeEmbedder()
    pipelines = Pipelines(
        upload_graph=build_upload_graph(adapt_model, embedder, store),
        answer_graph=build_answer_graph(embedder, store, draft_model, style_model),
        store=store,
    )

    # Background last_used_at task: keep its sessions on the test engine/loop.
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from app.api.routes import integration as integration_routes

    monkeypatch.setattr(integration_routes, "session_factory", async_sessionmaker(db_session.bind))

    test_app = create_app()

    async def override_session():
        yield db_session

    test_app.dependency_overrides[get_session] = override_session
    test_app.dependency_overrides[get_pipelines] = lambda: pipelines

    return {
        "app": test_app,
        "client": client,
        "raw_key": raw_key,
        "cabinet_headers": {"Authorization": f"Bearer {cabinet_token}"},
        "store": store,
        "embedder": embedder,
    }


async def api(client_a_env, method: str, path: str, **kwargs):
    async with AsyncClient(
        transport=ASGITransport(app=client_a_env["app"]), base_url="http://test"
    ) as client:
        return await client.request(
            method, path, headers={"X-API-Key": client_a_env["raw_key"]}, **kwargs
        )


async def cabinet(client_a_env, method: str, path: str, **kwargs):
    async with AsyncClient(
        transport=ASGITransport(app=client_a_env["app"]), base_url="http://test"
    ) as client:
        return await client.request(method, path, headers=client_a_env["cabinet_headers"], **kwargs)


async def test_full_cycle_upload_answer_delete_no_match(client_a_env, db_session):
    # 1. Upload a pair with the client's key.
    created = await api(
        client_a_env,
        "POST",
        "/api/v1/qa-pairs",
        json={"question": "как вернуть деньги??", "answer": "Верните товар в течение 14 дней"},
    )
    assert created.status_code == 201
    qa_id = created.json()["id"]

    # 2. Answer on a close question without style.
    answer = await api(
        client_a_env, "POST", "/api/v1/answers", json={"question": "как вернуть деньги?"}
    )
    assert answer.status_code == 200
    body = answer.json()
    assert body["status"] == "ok"
    assert body["answer"] == "Верните товар в течение 14 дней."
    assert body["style"] is None
    assert len(body["sources"]) == 1

    # 3. The client selects a style in the cabinet; now the answer is styled.
    from app.repositories import AnswerStyleRepository

    styles = AnswerStyleRepository(db_session)
    style = await styles.create(name="дружелюбный", instruction="Отвечай тепло и на «вы»")
    client_a_env["client"].answer_style_id = style.id
    await db_session.commit()

    styled = await api(
        client_a_env, "POST", "/api/v1/answers", json={"question": "как вернуть деньги?"}
    )
    assert styled.status_code == 200
    styled_body = styled.json()
    assert styled_body["answer"] == "Конечно! Верните товар в течение 14 дней 🙂"
    assert styled_body["style"]["name"] == "дружелюбный"

    # 4. Delete the pair from the cabinet.
    deleted = await cabinet(client_a_env, "DELETE", f"/cabinet/v1/qa-pairs/{qa_id}")
    assert deleted.status_code == 204

    # 5. The same question now finds nothing.
    no_match = await api(
        client_a_env, "POST", "/api/v1/answers", json={"question": "как вернуть деньги?"}
    )
    assert no_match.status_code == 200
    no_match_body = no_match.json()
    assert no_match_body["status"] == "no_match"
    assert no_match_body["answer"] is None
    assert no_match_body["sources"] == []

    # The pair is also gone from the cabinet list.
    listing = await cabinet(client_a_env, "GET", "/cabinet/v1/qa-pairs")
    assert listing.json()["total"] == 0
