from uuid import uuid4

import pytest

from app.core.security import hash_password
from app.models import ROLE_ADMIN, ROLE_CLIENT
from app.repositories import ClientRepository, UserRepository
from tests.helpers import auth, call, login, token_for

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
    client_x = await clients.create(name="Client X")
    client_y = await clients.create(name="Client Y")
    await db_session.commit()
    return {"client_x": client_x, "client_y": client_y}


async def test_create_client_user(seeded, db_session):
    admin = await admin_token(db_session)
    response = await call(
        db_session,
        "POST",
        "/admin/v1/users",
        headers=auth(admin),
        json={
            "email": "new@example.com",
            "password": "password-123",
            "client_id": str(seeded["client_x"].id),
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["role"] == ROLE_CLIENT
    assert body["client_id"] == str(seeded["client_x"].id)

    # The user can log in.
    tokens = await login(db_session, "new@example.com", "password-123")
    assert tokens["user"]["role"] == ROLE_CLIENT


async def test_duplicate_email_409(seeded, db_session):
    admin = await admin_token(db_session)
    payload = {
        "email": "same@example.com",
        "password": "password-123",
        "client_id": str(seeded["client_x"].id),
    }
    first = await call(db_session, "POST", "/admin/v1/users", headers=auth(admin), json=payload)
    assert first.status_code == 201

    second = await call(
        db_session,
        "POST",
        "/admin/v1/users",
        headers=auth(admin),
        json={**payload, "client_id": str(seeded["client_y"].id)},
    )
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "email_taken"


async def test_create_admin_user_without_client(seeded, db_session):
    admin = await admin_token(db_session)
    response = await call(
        db_session,
        "POST",
        "/admin/v1/users",
        headers=auth(admin),
        json={"email": "boss@example.com", "password": "password-123"},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["role"] == ROLE_ADMIN
    assert body["client_id"] is None

    # The new administrator has access to /admin/v1.
    tokens = await login(db_session, "boss@example.com", "password-123")
    clients = await call(
        db_session, "GET", "/admin/v1/clients", headers=auth(tokens["access_token"])
    )
    assert clients.status_code == 200


async def test_unknown_client_in_user_creation_404(seeded, db_session):
    admin = await admin_token(db_session)
    response = await call(
        db_session,
        "POST",
        "/admin/v1/users",
        headers=auth(admin),
        json={"email": "ghost@example.com", "password": "password-123", "client_id": str(uuid4())},
    )
    assert response.status_code == 404


async def test_list_users_with_client_filter(seeded, db_session):
    admin = await admin_token(db_session)
    for email, client in [
        ("x1@example.com", seeded["client_x"]),
        ("x2@example.com", seeded["client_x"]),
        ("y1@example.com", seeded["client_y"]),
    ]:
        created = await call(
            db_session,
            "POST",
            "/admin/v1/users",
            headers=auth(admin),
            json={"email": email, "password": "password-123", "client_id": str(client.id)},
        )
        assert created.status_code == 201

    filtered = await call(
        db_session,
        "GET",
        f"/admin/v1/users?client_id={seeded['client_x'].id}",
        headers=auth(admin),
    )
    assert filtered.status_code == 200
    body = filtered.json()
    assert body["total"] == 2
    assert {u["email"] for u in body["items"]} == {"x1@example.com", "x2@example.com"}

    all_users = await call(db_session, "GET", "/admin/v1/users", headers=auth(admin))
    assert all_users.json()["total"] >= 3


async def test_block_and_unblock_user(seeded, db_session):
    admin = await admin_token(db_session)
    created = await call(
        db_session,
        "POST",
        "/admin/v1/users",
        headers=auth(admin),
        json={
            "email": "blockme@example.com",
            "password": "password-123",
            "client_id": str(seeded["client_x"].id),
        },
    )
    user_id = created.json()["id"]

    tokens = await login(db_session, "blockme@example.com", "password-123")
    access_token = tokens["access_token"]

    blocked = await call(
        db_session,
        "PATCH",
        f"/admin/v1/users/{user_id}",
        headers=auth(admin),
        json={"is_active": False},
    )
    assert blocked.status_code == 200
    assert blocked.json()["is_active"] is False

    # Sessions revoked: old token rejected, login forbidden.
    me = await call(db_session, "GET", "/cabinet/v1/me", headers=auth(access_token))
    assert me.status_code == 401
    login_blocked = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/login",
        json={"email": "blockme@example.com", "password": "password-123"},
    )
    assert login_blocked.status_code == 403
    assert login_blocked.json()["error"]["code"] == "user_blocked"

    # Unblock: login works again (old sessions are not restored).
    unblocked = await call(
        db_session,
        "PATCH",
        f"/admin/v1/users/{user_id}",
        headers=auth(admin),
        json={"is_active": True},
    )
    assert unblocked.status_code == 200
    again = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/login",
        json={"email": "blockme@example.com", "password": "password-123"},
    )
    assert again.status_code == 200
    old_token = await call(db_session, "GET", "/cabinet/v1/me", headers=auth(access_token))
    assert old_token.status_code == 401


async def test_password_reset_by_admin(seeded, db_session):
    admin = await admin_token(db_session)
    created = await call(
        db_session,
        "POST",
        "/admin/v1/users",
        headers=auth(admin),
        json={
            "email": "reset@example.com",
            "password": "old-password-1",
            "client_id": str(seeded["client_x"].id),
        },
    )
    user_id = created.json()["id"]
    tokens = await login(db_session, "reset@example.com", "old-password-1")

    reset = await call(
        db_session,
        "PATCH",
        f"/admin/v1/users/{user_id}",
        headers=auth(admin),
        json={"password": "new-password-2"},
    )
    assert reset.status_code == 200

    old_login = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/login",
        json={"email": "reset@example.com", "password": "old-password-1"},
    )
    assert old_login.status_code == 401

    new_login = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/login",
        json={"email": "reset@example.com", "password": "new-password-2"},
    )
    assert new_login.status_code == 200

    # Sessions revoked by the reset.
    me = await call(db_session, "GET", "/cabinet/v1/me", headers=auth(tokens["access_token"]))
    assert me.status_code == 401


async def test_too_short_password_rejected(seeded, db_session):
    admin = await admin_token(db_session)
    response = await call(
        db_session,
        "POST",
        "/admin/v1/users",
        headers=auth(admin),
        json={"email": "shortpw@example.com", "password": "short"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_admin_endpoints_require_admin(seeded, db_session):
    # No token at all.
    no_token = await call(db_session, "GET", "/admin/v1/users")
    assert no_token.status_code == 401

    # Client-role token.
    users = UserRepository(db_session)
    user = await users.create(
        email="cabinet-role@example.com",
        password_hash=hash_password("password-123"),
        client_id=seeded["client_x"].id,
    )
    await db_session.commit()
    token = await token_for(db_session, user)
    response = await call(db_session, "GET", "/admin/v1/users", headers=auth(token))
    assert response.status_code == 403
