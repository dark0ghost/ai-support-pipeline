from uuid import uuid4

import pytest

from app.core.security import generate_api_key, hash_api_key, hash_password
from app.models import ROLE_ADMIN
from app.repositories import ApiKeyRepository, ClientRepository, QaPairRepository, UserRepository
from tests.helpers import add_api_ping, auth, build_test_app, call, login, token_for

pytestmark = pytest.mark.integration


async def admin_token(db_session) -> str:
    users = UserRepository(db_session)
    admin = await users.create(
        email=f"adm-{uuid4().hex[:8]}@example.com", password_hash="h", role=ROLE_ADMIN
    )
    await db_session.commit()
    return await token_for(db_session, admin)


@pytest.fixture()
async def seeded(db_session):
    clients = ClientRepository(db_session)
    client = await clients.create(name="Магазин")
    await db_session.commit()

    keys = ApiKeyRepository(db_session)
    raw_key = generate_api_key()
    await keys.create(client_id=client.id, key_hash=hash_api_key(raw_key))
    await db_session.commit()

    return {"client": client, "raw_key": raw_key}


async def test_admin_cannot_access_without_admin_role(seeded, db_session):
    users = UserRepository(db_session)
    user = await users.create(
        email="plain@example.com", password_hash="h", client_id=seeded["client"].id
    )
    await db_session.commit()
    token = await token_for(db_session, user)

    response = await call(db_session, "GET", "/admin/v1/clients", headers=auth(token))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


async def test_create_client_201(seeded, db_session):
    token = await admin_token(db_session)
    response = await call(
        db_session, "POST", "/admin/v1/clients", headers=auth(token), json={"name": "Магазин"}
    )
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "Магазин"
    assert body["status"] == "active"


async def test_client_list_paginated(seeded, db_session):
    token = await admin_token(db_session)
    response = await call(db_session, "GET", "/admin/v1/clients", headers=auth(token))
    assert response.status_code == 200
    body = response.json()
    assert body["total"] >= 1
    assert any(c["name"] == "Магазин" for c in body["items"])


async def test_client_card_with_counts(seeded, db_session):
    token = await admin_token(db_session)
    client = seeded["client"]

    users = UserRepository(db_session)
    await users.create(email="card-user@example.com", password_hash="h", client_id=client.id)
    pairs = QaPairRepository(db_session)
    await pairs.create(client_id=client.id, question="q", adapted_question="q*", answer="a")
    await db_session.commit()

    response = await call(db_session, "GET", f"/admin/v1/clients/{client.id}", headers=auth(token))
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "Магазин"
    assert body["status"] == "active"
    assert body["answer_style"] is None
    assert body["counts"]["users"] == 1
    assert body["counts"]["api_keys"] == 1
    assert body["counts"]["qa_pairs"] == 1


async def test_unknown_client_card_404(seeded, db_session):
    token = await admin_token(db_session)
    response = await call(db_session, "GET", f"/admin/v1/clients/{uuid4()}", headers=auth(token))
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


async def test_rename_client(seeded, db_session):
    token = await admin_token(db_session)
    client = seeded["client"]
    response = await call(
        db_session,
        "PATCH",
        f"/admin/v1/clients/{client.id}",
        headers=auth(token),
        json={"name": "Новое имя"},
    )
    assert response.status_code == 200
    assert response.json()["name"] == "Новое имя"


async def test_empty_name_rejected(seeded, db_session):
    token = await admin_token(db_session)
    client = seeded["client"]
    response = await call(
        db_session,
        "PATCH",
        f"/admin/v1/clients/{client.id}",
        headers=auth(token),
        json={"name": ""},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_suspend_and_resume_client(seeded, db_session):
    admin = await admin_token(db_session)
    client = seeded["client"]

    users = UserRepository(db_session)
    await users.create(
        email="suspend@example.com",
        password_hash=hash_password("password-123"),
        client_id=client.id,
    )
    await db_session.commit()
    tokens = await login(db_session, "suspend@example.com", "password-123")
    access_token = tokens["access_token"]

    async def key_request():
        app = build_test_app(db_session)
        add_api_ping(app)
        from httpx import ASGITransport, AsyncClient

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            return await c.get("/api/v1/ping", headers={"X-API-Key": seeded["raw_key"]})

    assert (await key_request()).status_code == 200

    suspended = await call(
        db_session,
        "PATCH",
        f"/admin/v1/clients/{client.id}",
        headers=auth(admin),
        json={"is_active": False},
    )
    assert suspended.status_code == 200
    assert suspended.json()["status"] == "suspended"

    # Keys are rejected, the old token is revoked, login is impossible.
    key_response = await key_request()
    assert key_response.status_code == 403
    assert key_response.json()["error"]["code"] == "client_suspended"

    token_response = await call(db_session, "GET", "/cabinet/v1/me", headers=auth(access_token))
    assert token_response.status_code == 401

    login_response = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/login",
        json={"email": "suspend@example.com", "password": "password-123"},
    )
    assert login_response.status_code == 403
    assert login_response.json()["error"]["code"] == "client_suspended"

    # Data preserved: the client still exists with its key.
    card = await call(db_session, "GET", f"/admin/v1/clients/{client.id}", headers=auth(admin))
    assert card.status_code == 200
    assert card.json()["counts"]["api_keys"] == 1

    # Resume: the never-revoked key and login work again.
    resumed = await call(
        db_session,
        "PATCH",
        f"/admin/v1/clients/{client.id}",
        headers=auth(admin),
        json={"is_active": True},
    )
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "active"

    assert (await key_request()).status_code == 200
    login_again = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/login",
        json={"email": "suspend@example.com", "password": "password-123"},
    )
    assert login_again.status_code == 200
