"""End-to-end mock integration tests (marker: ``mock_integration``).

The whole stack runs on mocks, so no external services are required:
- PostgreSQL -> SQLite on disk (aiosqlite) with the real ORM schema,
  real repositories, services and routes;
- LLM, embedder and Qdrant -> scripted fakes from ``tests.fakes``;
- HTTP -> the real FastAPI app over in-process ASGI transport.

Runs as part of the default ``poetry run pytest`` suite, or explicitly with
``poetry run pytest -m mock_integration``.
"""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.jwt import create_access_token
from app.core.security import (
    generate_api_key,
    generate_refresh_token,
    hash_api_key,
    hash_password,
    hash_refresh_token,
)
from app.db.bootstrap import ensure_primary_admin
from app.db.engine import get_session
from app.main import create_app
from app.models import ApiKey, QaPair, Session
from app.pipelines import Pipelines, get_pipelines
from app.pipelines.graphs import build_answer_graph, build_upload_graph
from app.repositories import ApiKeyRepository, ClientRepository, UserRepository
from app.vector import get_vector_store
from tests.fakes import FakeChatModel, FakeEmbedder, FakeVectorStore, stage_failure

pytestmark = pytest.mark.mock_integration

ADMIN_EMAIL = "root@example.com"
ADMIN_PASSWORD = "root-secret-123"

RAW_QUESTION = "Как вернуть деньги за заказ?"
NORMALIZED_QUESTION = "как вернуть деньги?"
ANSWER_TEXT = "Верните товар в течение 14 дней, деньги вернутся на карту."
STYLED_TEXT = "Конечно! Просто верните товар в течение 14 дней 🙂"
STYLE_NAME = "friendly"
STYLE_INSTRUCTION = "Отвечай тепло и на «вы»"

# Enough scripted replies for every call a test makes.
_SCRIPTED_REPLIES = 40


@pytest.fixture()
async def mock_env(mock_db, monkeypatch):
    """App on a fully mocked stack: SQLite DB + fake LLM/embedder/Qdrant."""
    db = mock_db
    factory = async_sessionmaker(db.bind, class_=AsyncSession, expire_on_commit=False)

    await ensure_primary_admin(db, email=ADMIN_EMAIL, password=ADMIN_PASSWORD)

    async def new_client_user(letter: str):
        client = await ClientRepository(db).create(name=f"client-{letter}")
        user = await UserRepository(db).create(
            email=f"{letter}-{uuid.uuid4().hex[:6]}@example.com",
            password_hash=hash_password("password-123"),
            client_id=client.id,
        )
        raw_key = generate_api_key()
        await ApiKeyRepository(db).create(client_id=client.id, key_hash=hash_api_key(raw_key))
        return client, user, raw_key

    client_a, user_a, raw_key_a = await new_client_user("a")
    client_b, user_b, raw_key_b = await new_client_user("b")

    def new_session_row(user):
        refresh_token = generate_refresh_token()
        return Session(
            user_id=user.id,
            refresh_token_hash=hash_refresh_token(refresh_token),
            expires_at=datetime.now(UTC) + timedelta(days=1),
        ), refresh_token

    row_a, refresh_a = new_session_row(user_a)
    row_b, refresh_b = new_session_row(user_b)
    db.add_all([row_a, row_b])
    await db.commit()

    adapt_model = FakeChatModel(replies=[NORMALIZED_QUESTION] * _SCRIPTED_REPLIES)
    draft_model = FakeChatModel(replies=[ANSWER_TEXT] * _SCRIPTED_REPLIES)
    style_model = FakeChatModel(replies=[STYLED_TEXT] * _SCRIPTED_REPLIES)
    # Wide vectors: distinct texts land on distinct axes, so exact matches score 1.0
    # and everything else ~0 — deterministic top-1 retrieval in every test.
    embedder = FakeEmbedder(dimension=4096)
    store = FakeVectorStore(score_threshold=0.5, top_k=5)
    pipelines = Pipelines(
        upload_graph=build_upload_graph(adapt_model, embedder, store),
        answer_graph=build_answer_graph(embedder, store, draft_model, style_model),
        store=store,
    )

    # Background last_used_at task and /health/ready: keep sessions on this engine.
    from app.api.routes import health as health_routes
    from app.api.routes import integration as integration_routes

    monkeypatch.setattr(integration_routes, "session_factory", factory)
    monkeypatch.setattr(health_routes, "session_factory", factory)

    app = create_app()

    async def override_session():
        async with factory() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_pipelines] = lambda: pipelines
    app.dependency_overrides[get_vector_store] = lambda: store

    return {
        "app": app,
        "factory": factory,
        "db": db,
        "client_a_id": client_a.id,
        "client_b_id": client_b.id,
        "raw_key_a": raw_key_a,
        "raw_key_b": raw_key_b,
        "token_a": create_access_token(user_a.id, row_a.id),
        "token_b": create_access_token(user_b.id, row_b.id),
        "refresh_a": refresh_a,
        "adapt_model": adapt_model,
        "draft_model": draft_model,
        "style_model": style_model,
        "embedder": embedder,
        "store": store,
        "pipelines": pipelines,
    }


def _api_key(value: str) -> dict[str, str]:
    return {"X-API-Key": value}


def _bearer(value: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {value}"}


async def request(
    env, method: str, path: str, *, key: str | None = None, token: str | None = None, **kwargs
):
    headers = kwargs.pop("headers", {})
    if key is not None:
        headers.update(_api_key(key))
    if token is not None:
        headers.update(_bearer(token))
    async with AsyncClient(
        transport=ASGITransport(app=env["app"]), base_url="http://test"
    ) as client:
        return await client.request(method, path, headers=headers, **kwargs)


# ---------------------------------------------------------------- lifecycle


async def test_full_lifecycle_admin_style_upload_answer_delete(mock_env):
    env = mock_env

    # 0. Health endpoints on the mocked stack.
    health = await request(env, "GET", "/health")
    assert health.status_code == 200
    ready = await request(env, "GET", "/health/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ok"}

    # 1. Admin logs in via the cabinet auth endpoint.
    login = await request(
        env,
        "POST",
        "/cabinet/v1/auth/login",
        json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
    )
    assert login.status_code == 200
    tokens = login.json()
    assert tokens["user"]["role"] == "admin"

    # 2. Admin creates a catalog style.
    created_style = await request(
        env,
        "POST",
        "/admin/v1/styles",
        token=tokens["access_token"],
        json={"name": STYLE_NAME, "instruction": STYLE_INSTRUCTION},
    )
    assert created_style.status_code == 201
    style_id = created_style.json()["id"]

    # 3. Client A selects the style in the cabinet.
    card = await request(
        env, "PATCH", "/cabinet/v1/client", token=env["token_a"], json={"answer_style_id": style_id}
    )
    assert card.status_code == 200
    assert card.json()["answer_style"]["name"] == STYLE_NAME

    # 4. Upload a pair with the integration API key.
    upload = await request(
        env,
        "POST",
        "/api/v1/qa-pairs",
        key=env["raw_key_a"],
        json={"question": RAW_QUESTION, "answer": ANSWER_TEXT},
    )
    assert upload.status_code == 201, upload.text
    qa_id = upload.json()["id"]
    assert upload.json()["adapted_question"] == NORMALIZED_QUESTION
    assert env["store"].upsert_calls == [uuid.UUID(qa_id)]
    assert list(env["store"].points) == [uuid.UUID(qa_id)]

    # 5. Answer: match found and restyled by the style model.
    styled = await request(
        env, "POST", "/api/v1/answers", key=env["raw_key_a"], json={"question": NORMALIZED_QUESTION}
    )
    assert styled.status_code == 200, styled.text
    body = styled.json()
    assert body["status"] == "ok"
    assert body["answer"] == STYLED_TEXT
    assert body["style"] == {"id": style_id, "name": STYLE_NAME}
    assert [str(s["qa_id"]) for s in body["sources"]] == [qa_id]
    assert body["sources"][0]["question"] == RAW_QUESTION
    assert len(env["draft_model"].calls) == 1
    assert len(env["style_model"].calls) == 1

    # 6. Drop the style: the same question now skips the style stage.
    card = await request(
        env, "PATCH", "/cabinet/v1/client", token=env["token_a"], json={"answer_style_id": None}
    )
    assert card.status_code == 200
    assert card.json()["answer_style"] is None
    plain = await request(
        env, "POST", "/api/v1/answers", key=env["raw_key_a"], json={"question": NORMALIZED_QUESTION}
    )
    assert plain.status_code == 200
    assert plain.json()["answer"] == ANSWER_TEXT
    assert plain.json()["style"] is None
    assert len(env["style_model"].calls) == 1  # style stage skipped

    # 7. The cabinet lists the pair.
    listing = await request(env, "GET", "/cabinet/v1/qa-pairs", token=env["token_a"])
    assert listing.status_code == 200
    assert listing.json()["total"] == 1
    assert listing.json()["items"][0]["question"] == RAW_QUESTION

    # 8. Delete the pair; the vector point goes with it.
    deleted = await request(env, "DELETE", f"/cabinet/v1/qa-pairs/{qa_id}", token=env["token_a"])
    assert deleted.status_code == 204
    assert env["store"].delete_calls == [uuid.UUID(qa_id)]
    assert env["store"].points == {}

    # 9. The pair is gone from the database as well.
    async with env["factory"]() as session:
        assert await session.get(QaPair, uuid.UUID(qa_id)) is None

    # 10. No match after deletion.
    no_match = await request(
        env, "POST", "/api/v1/answers", key=env["raw_key_a"], json={"question": NORMALIZED_QUESTION}
    )
    assert no_match.status_code == 200
    assert no_match.json() == {"status": "no_match", "answer": None, "sources": [], "style": None}

    # 11. Successful key usage was recorded by the background task.
    async with env["factory"]() as session:
        key_row = (
            await session.execute(select(ApiKey).where(ApiKey.client_id == env["client_a_id"]))
        ).scalar_one()
    assert key_row.last_used_at is not None


async def test_refresh_flow_rotates_tokens(mock_env):
    env = mock_env

    # Wrong password is rejected before any token is issued.
    bad_login = await request(
        env, "POST", "/cabinet/v1/auth/login", json={"email": "x@example.com", "password": "nope"}
    )
    assert bad_login.status_code == 401

    refreshed = await request(
        env, "POST", "/cabinet/v1/auth/refresh", json={"refresh_token": env["refresh_a"]}
    )
    assert refreshed.status_code == 200
    new_tokens = refreshed.json()
    assert new_tokens["access_token"]
    assert new_tokens["refresh_token"] != env["refresh_a"]  # rotation

    # The old refresh token is dead: exactly one active session remains.
    reused = await request(
        env, "POST", "/cabinet/v1/auth/refresh", json={"refresh_token": env["refresh_a"]}
    )
    assert reused.status_code == 401


async def test_tenant_isolation(mock_env):
    env = mock_env

    upload_a = await request(
        env,
        "POST",
        "/api/v1/qa-pairs",
        key=env["raw_key_a"],
        json={"question": RAW_QUESTION, "answer": ANSWER_TEXT},
    )
    assert upload_a.status_code == 201
    qa_id_a = upload_a.json()["id"]

    # Client B asks the same question: A's knowledge base must be invisible.
    answer_b = await request(
        env, "POST", "/api/v1/answers", key=env["raw_key_b"], json={"question": NORMALIZED_QUESTION}
    )
    assert answer_b.status_code == 200
    assert answer_b.json()["status"] == "no_match"

    # B's cabinet list is empty; A sees exactly one pair.
    list_b = await request(env, "GET", "/cabinet/v1/qa-pairs", token=env["token_b"])
    assert list_b.json()["total"] == 0
    list_a = await request(env, "GET", "/cabinet/v1/qa-pairs", token=env["token_a"])
    assert list_a.json()["total"] == 1

    # B cannot delete A's pair: it looks like it does not exist.
    delete_b = await request(env, "DELETE", f"/cabinet/v1/qa-pairs/{qa_id_a}", token=env["token_b"])
    assert delete_b.status_code == 404
    assert delete_b.json()["error"]["code"] == "not_found"
    assert qa_id_a in {str(p) for p in env["store"].points}


async def test_error_contract(mock_env):
    env = mock_env

    missing_key = await request(env, "GET", "/cabinet/v1/qa-pairs")
    assert missing_key.status_code == 401
    assert "error" in missing_key.json()

    bad_key = await request(env, "POST", "/api/v1/answers", key="sk_wrong", json={"question": "q"})
    assert bad_key.status_code == 401
    assert bad_key.json()["error"]["code"] == "unauthorized"

    validation = await request(
        env, "POST", "/api/v1/answers", key=env["raw_key_a"], json={"question": ""}
    )
    assert validation.status_code == 422
    assert "error" in validation.json()

    unknown_route = await request(env, "GET", "/no/such/route")
    assert unknown_route.status_code == 404
    assert "error" in unknown_route.json()

    forbidden = await request(env, "GET", "/admin/v1/styles", token=env["token_a"])
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "forbidden"


async def test_upstream_failures(mock_env):
    env = mock_env

    upload = await request(
        env,
        "POST",
        "/api/v1/qa-pairs",
        key=env["raw_key_a"],
        json={"question": RAW_QUESTION, "answer": ANSWER_TEXT},
    )
    assert upload.status_code == 201

    # Draft model fails on the answers pipeline.
    failing_draft = FakeChatModel(error=stage_failure("draft"))
    env["app"].dependency_overrides[get_pipelines] = lambda: Pipelines(
        upload_graph=build_upload_graph(env["adapt_model"], env["embedder"], env["store"]),
        answer_graph=build_answer_graph(
            env["embedder"], env["store"], failing_draft, env["style_model"]
        ),
        store=env["store"],
    )
    failed = await request(
        env, "POST", "/api/v1/answers", key=env["raw_key_a"], json={"question": NORMALIZED_QUESTION}
    )
    assert failed.status_code == 502
    error = failed.json()["error"]
    assert error["code"] == "upstream_unavailable"
    assert error["details"]["stage"] == "draft"

    # Vector store failure during upload: 502 and nothing is committed.
    broken_store = FakeVectorStore(upsert_error=stage_failure("store"))
    env["app"].dependency_overrides[get_pipelines] = lambda: Pipelines(
        upload_graph=build_upload_graph(env["adapt_model"], env["embedder"], broken_store),
        answer_graph=build_answer_graph(
            env["embedder"], broken_store, env["draft_model"], env["style_model"]
        ),
        store=broken_store,
    )
    failed_upload = await request(
        env,
        "POST",
        "/api/v1/qa-pairs",
        key=env["raw_key_a"],
        json={"question": "Вопрос два?", "answer": "Ответ два"},
    )
    assert failed_upload.status_code == 502
    assert failed_upload.json()["error"]["details"]["stage"] == "store"
    assert broken_store.points == {}  # no orphan point

    async with env["factory"]() as session:
        rows = list((await session.execute(select(QaPair))).scalars())
    # The first (successful) upload is intact; the failed one is rolled back.
    assert [str(r.id) for r in rows] == [upload.json()["id"]]

    # Embedder failure mirrors the real adapter's stage error.
    class FailingEmbedder(FakeEmbedder):
        async def embed(self, texts):
            raise stage_failure("embed")

    env["app"].dependency_overrides[get_pipelines] = lambda: Pipelines(
        upload_graph=build_upload_graph(env["adapt_model"], env["embedder"], env["store"]),
        answer_graph=build_answer_graph(
            FailingEmbedder(), env["store"], env["draft_model"], env["style_model"]
        ),
        store=env["store"],
    )
    embed_failed = await request(
        env, "POST", "/api/v1/answers", key=env["raw_key_a"], json={"question": "q?"}
    )
    assert embed_failed.status_code == 502
    assert embed_failed.json()["error"]["details"]["stage"] == "embed"


async def test_mock_interaction_contract(mock_env):
    """The orchestration calls mocks with exactly the right arguments."""
    env = mock_env

    # Select a style so the answer pipeline includes the style stage.
    from app.repositories import AnswerStyleRepository

    style = await AnswerStyleRepository(env["db"]).create(
        name=STYLE_NAME, instruction=STYLE_INSTRUCTION
    )
    await env["db"].commit()
    card = await request(
        env,
        "PATCH",
        "/cabinet/v1/client",
        token=env["token_a"],
        json={"answer_style_id": str(style.id)},
    )
    assert card.status_code == 200

    await request(
        env,
        "POST",
        "/api/v1/qa-pairs",
        key=env["raw_key_a"],
        json={"question": RAW_QUESTION, "answer": ANSWER_TEXT},
    )
    # Upload: the adapt model sees the raw question, the embedder the adapted one.
    assert len(env["adapt_model"].calls) == 1
    assert env["adapt_model"].calls[0][1] == RAW_QUESTION
    assert env["embedder"].calls == [NORMALIZED_QUESTION]

    await request(
        env, "POST", "/api/v1/answers", key=env["raw_key_a"], json={"question": NORMALIZED_QUESTION}
    )
    # Answer: the embedder receives the raw question; the draft prompt carries the match.
    assert env["embedder"].calls[-1] == NORMALIZED_QUESTION
    _, draft_user = env["draft_model"].calls[-1]
    assert RAW_QUESTION in draft_user
    assert ANSWER_TEXT in draft_user
    style_system, style_user = env["style_model"].calls[-1]
    assert ANSWER_TEXT in style_user
    assert STYLE_INSTRUCTION in style_system


async def test_concurrent_answers(mock_env):
    """Parallel requests over the mocked stack: correct and isolated results."""
    env = mock_env
    # Script all three adaptations up front: the fake model pops replies from
    # the front, so upload order must match the scripted order.
    pairs = [(f"Вопрос номер {i}?", f"вопрос номер {i}?") for i in range(3)]
    env["adapt_model"].replies[: len(pairs)] = [normalized for _, normalized in pairs]
    variants = []
    for i, (raw, normalized) in enumerate(pairs):
        created = await request(
            env,
            "POST",
            "/api/v1/qa-pairs",
            key=env["raw_key_a"],
            json={"question": raw, "answer": f"Ответ {i}"},
        )
        assert created.status_code == 201
        variants.append((normalized, created.json()["id"]))

    requests = variants * 8
    async with AsyncClient(
        transport=ASGITransport(app=env["app"]), base_url="http://test"
    ) as client:
        tasks = [
            client.post(
                "/api/v1/answers", headers=_api_key(env["raw_key_a"]), json={"question": question}
            )
            for question, _ in requests
        ]
        responses = await asyncio.gather(*tasks)

    assert len(responses) == 24
    assert all(r.status_code == 200 for r in responses)
    expected = dict(variants)
    for response, (question, _) in zip(responses, requests, strict=True):
        body = response.json()
        assert body["status"] == "ok"
        assert str(body["sources"][0]["qa_id"]) == expected[question]


async def test_concurrent_uploads(mock_env):
    env = mock_env
    env["adapt_model"].replies = [f"загрузка {i}" for i in range(10)] + env["adapt_model"].replies

    async with AsyncClient(
        transport=ASGITransport(app=env["app"]), base_url="http://test"
    ) as client:
        tasks = [
            client.post(
                "/api/v1/qa-pairs",
                headers=_api_key(env["raw_key_a"]),
                json={"question": f"Вопрос {i}?", "answer": f"Ответ {i}"},
            )
            for i in range(10)
        ]
        responses = await asyncio.gather(*tasks)

    assert all(r.status_code == 201 for r in responses)
    ids = [r.json()["id"] for r in responses]
    assert len(set(ids)) == 10
    assert len(env["store"].points) == 10

    listing = await request(env, "GET", "/cabinet/v1/qa-pairs", token=env["token_a"])
    assert listing.json()["total"] == 10
