"""Full scenario on real PostgreSQL and Qdrant; models are fakes (tasks 7.2, 7.3)."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import EmbeddingSettings, QdrantSettings, RetrievalSettings, settings
from app.core.jwt import create_access_token
from app.db.bootstrap import ensure_primary_admin
from app.db.engine import get_session
from app.main import create_app
from app.models import Session
from app.pipelines import Pipelines, get_pipelines
from app.pipelines.graphs import build_answer_graph, build_upload_graph
from app.vector.store import QdrantVectorStore
from tests.fakes import FakeChatModel, FakeEmbedder

pytestmark = pytest.mark.integration

ADMIN_EMAIL = "root@example.com"
ADMIN_PASSWORD = "root-secret-123"


@pytest.fixture()
async def env(db_session, monkeypatch):
    """Real Qdrant store on a dedicated collection; fake chat models and embedder."""
    collection = f"test-scenario-{uuid.uuid4().hex[:10]}"
    store = QdrantVectorStore(
        QdrantSettings(
            host=settings.qdrant.host, port=settings.qdrant.port, collection_name=collection
        ),
        EmbeddingSettings(dimension=64, model="fake", base_url="http://x", api_key="x"),
        RetrievalSettings(top_k=5, score_threshold=0.5),
    )
    await store.ensure_collection()

    # The background last_used_at task opens its own session: point the global
    # factory at the test engine so connections stay on this event loop.
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from app.api.routes import integration as integration_routes

    monkeypatch.setattr(integration_routes, "session_factory", async_sessionmaker(db_session.bind))

    # First start on an empty database creates the primary administrator.
    await ensure_primary_admin(db_session, email=ADMIN_EMAIL, password=ADMIN_PASSWORD)

    adapt_model = FakeChatModel(replies=["как вернуть деньги?"])
    draft_model = FakeChatModel(replies=["Верните товар в течение 14 дней."])
    style_model = FakeChatModel(replies=["Конечно! Верните товар в течение 14 дней 🙂"])
    embedder = FakeEmbedder()
    pipelines = Pipelines(
        upload_graph=build_upload_graph(adapt_model, embedder, store),
        answer_graph=build_answer_graph(embedder, store, draft_model, style_model),
        store=store,
    )

    test_app = create_app()

    async def override_session():
        yield db_session

    test_app.dependency_overrides[get_session] = override_session
    test_app.dependency_overrides[get_pipelines] = lambda: pipelines

    qclient = store
    yield {
        "app": test_app,
        "db_session": db_session,
        "store": store,
        "embedder": embedder,
    }
    await qclient._client.delete_collection(collection)
    await qclient._client.close()

async def call(env, method: str, path: str, headers: dict | None = None, **kwargs):
    async with AsyncClient(
        transport=ASGITransport(app=env["app"]), base_url="http://test"
    ) as client:
        return await client.request(method, path, headers=headers or {}, **kwargs)


async def setup_client_with_user_and_key(env, name: str, email: str):
    """admin creates a client and a user; the user logs in and issues a key."""
    admin_login = await call(
        env,
        "POST",
        "/cabinet/v1/auth/login",
        json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
    )
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

    client_response = await call(
        env, "POST", "/admin/v1/clients", headers=admin_headers, json={"name": name}
    )
    assert client_response.status_code == 201, client_response.text
    client_id = client_response.json()["id"]

    user_response = await call(
        env, "POST", "/admin/v1/users",
        headers=admin_headers,
        json={"email": email, "password": "password-123", "client_id": client_id},
    )
    assert user_response.status_code == 201, user_response.text

    user_login = await call(
        env, "POST", "/cabinet/v1/auth/login",
        json={"email": email, "password": "password-123"},
    )
    assert user_login.status_code == 200
    user_headers = {"Authorization": f"Bearer {user_login.json()['access_token']}"}

    key_response = await call(
        env, "POST", "/cabinet/v1/api-keys", headers=user_headers, json={"name": "chat"}
    )
    assert key_response.status_code == 201, key_response.text
    raw_key = key_response.json()["key"]

    return {
        "admin_headers": admin_headers,
        "client_id": client_id,
        "user_headers": user_headers,
        "api_headers": {"X-API-Key": raw_key},
        "email": email,
        "password": "password-123",
    }


async def test_first_run_to_answer_scenario(env):
    """Primary admin -> client -> user -> login -> key -> style -> upload -> answer."""
    # Client A with a user, a key and a selected style.
    a = await setup_client_with_user_and_key(env, "Магазин", "a-user@example.com")

    style_response = await call(
        env, "POST", "/admin/v1/styles",
        headers=a["admin_headers"],
        json={"name": "дружелюбный", "instruction": "Отвечай тепло и на «вы»"},
    )
    assert style_response.status_code == 201
    style_id = style_response.json()["id"]

    selected = await call(
        env, "PATCH", "/cabinet/v1/client",
        headers=a["user_headers"], json={"answer_style_id": style_id},
    )
    assert selected.status_code == 200

    # The client uploads a pair with the API key.
    uploaded = await call(
        env, "POST", "/api/v1/qa-pairs",
        headers=a["api_headers"],
        json={"question": "как вернуть деньги??", "answer": "Верните товар в течение 14 дней"},
    )
    assert uploaded.status_code == 201, uploaded.text
    qa_id = uploaded.json()["id"]

    # The pair is in the real Qdrant collection and is returned by the list.
    found = await env["store"].search(
        client_id=a["client_id"], vector=env["embedder"].vector_for("как вернуть деньги?")
    )
    assert [p.qa_id for p in found] == [uuid.UUID(qa_id)]

    listing = await call(env, "GET", "/cabinet/v1/qa-pairs", headers=a["user_headers"])
    assert listing.json()["total"] == 1

    # Answer to a close question: styled, with sources.
    answer = await call(
        env, "POST", "/api/v1/answers",
        headers=a["api_headers"], json={"question": "как вернуть деньги?"},
    )
    assert answer.status_code == 200
    body = answer.json()
    assert body["status"] == "ok"
    assert body["answer"].startswith("Конечно!")
    assert body["style"]["name"] == "дружелюбный"
    assert body["style"]["id"] == style_id
    assert [source["qa_id"] for source in body["sources"]] == [qa_id]


async def test_isolation_between_clients(env):
    """Pairs of client B never reach client A: neither search nor answers (task 7.3)."""
    a = await setup_client_with_user_and_key(env, "Клиент A", "iso-a@example.com")
    b = await setup_client_with_user_and_key(env, "Клиент B", "iso-b@example.com")

    # B uploads a pair; A has no pairs.
    uploaded = await call(
        env, "POST", "/api/v1/qa-pairs",
        headers=b["api_headers"],
        json={"question": "как вернуть деньги??", "answer": "Ответ клиента B"},
    )
    assert uploaded.status_code == 201

    # A's search does not return B's pair.
    empty = await env["store"].search(
        client_id=a["client_id"], vector=env["embedder"].vector_for("как вернуть деньги?")
    )
    assert empty == []

    # A's answer for the same question: no_match, no B data.
    answer = await call(
        env, "POST", "/api/v1/answers",
        headers=a["api_headers"], json={"question": "как вернуть деньги?"},
    )
    assert answer.status_code == 200
    body = answer.json()
    assert body["status"] == "no_match"
    assert body["answer"] is None
    assert body["sources"] == []

    # A cannot delete B's pair (404, like it does not exist).
    b_pair_id = uploaded.json()["id"]
    foreign = await call(
        env, "DELETE", f"/cabinet/v1/qa-pairs/{b_pair_id}", headers=a["user_headers"]
    )
    assert foreign.status_code == 404
    still_listed = await call(env, "GET", "/cabinet/v1/qa-pairs", headers=b["user_headers"])
    assert still_listed.json()["total"] == 1

    # Suspension of client B: the key gets 403 client_suspended, the old token 401.
    session_row = Session(
        user_id=(await call(env, "GET", "/cabinet/v1/me", headers=b["user_headers"])).json()["id"],
        refresh_token_hash=uuid.uuid4().hex,
        expires_at=datetime.now(UTC) + timedelta(days=1),
    )
    env["db_session"].add(session_row)
    await env["db_session"].commit()
    old_token_headers = {
        "Authorization": f"Bearer {create_access_token(session_row.user_id, session_row.id)}"
    }

    suspended = await call(
        env, "PATCH", f"/admin/v1/clients/{b['client_id']}",
        headers=b["admin_headers"], json={"is_active": False},
    )
    assert suspended.status_code == 200

    key_response = await call(
        env,
        "POST",
        "/api/v1/answers",
        headers=b["api_headers"],
        json={"question": "как вернуть деньги?"},
    )
    assert key_response.status_code == 403
    assert key_response.json()["error"]["code"] == "client_suspended"

    token_response = await call(env, "GET", "/cabinet/v1/me", headers=old_token_headers)
    assert token_response.status_code == 401

    login_response = await call(
        env, "POST", "/cabinet/v1/auth/login",
        json={"email": b["email"], "password": b["password"]},
    )
    assert login_response.status_code == 403
    assert login_response.json()["error"]["code"] == "client_suspended"
