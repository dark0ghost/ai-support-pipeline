import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_password
from app.db.engine import get_session
from app.main import create_app
from app.models import ROLE_ADMIN
from app.repositories import ClientRepository, UserRepository


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


pytestmark = pytest.mark.integration


def make_test_app(db_session: AsyncSession):
    test_app = create_app()

    async def override_session():
        yield db_session

    test_app.dependency_overrides[get_session] = override_session
    return test_app


async def call(db_session, method: str, path: str, **kwargs):
    async with AsyncClient(
        transport=ASGITransport(app=make_test_app(db_session)), base_url="http://test"
    ) as client:
        return await client.request(method, path, **kwargs)


@pytest.fixture()
async def seeded(db_session):
    clients = ClientRepository(db_session)
    client = await clients.create(name="Cabinet Client")
    suspended_client = await clients.create(name="Suspended", is_active=False)
    users = UserRepository(db_session)
    user = await users.create(
        email="user@example.com",
        password_hash=hash_password("old-password-123"),
        client_id=client.id,
    )
    blocked_user = await users.create(
        email="blocked@example.com",
        password_hash=hash_password("password-123"),
        client_id=client.id,
        is_active=False,
    )
    suspended_user = await users.create(
        email="susp@example.com",
        password_hash=hash_password("password-123"),
        client_id=suspended_client.id,
    )
    admin = await users.create(
        email="admin@example.com",
        password_hash=hash_password("password-123"),
        role=ROLE_ADMIN,
    )
    await db_session.commit()
    return {
        "client": client,
        "user": user,
        "blocked_user": blocked_user,
        "suspended_user": suspended_user,
        "admin": admin,
    }


async def test_login_success(seeded, db_session):
    response = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "old-password-123"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["access_token"] and body["refresh_token"]
    assert body["token_type"] == "bearer"
    assert body["expires_in"] > 0
    assert body["user"]["role"] == "client"
    assert body["user"]["client"]["name"] == "Cabinet Client"
    assert body["user"]["id"] == str(seeded["user"].id)


async def test_login_wrong_credentials_same_message(seeded, db_session):
    unknown = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "nobody@example.com", "password": "whatever-123"},
    )
    wrong_password = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "totally-wrong"},
    )
    assert unknown.status_code == 401
    assert wrong_password.status_code == 401
    assert unknown.json()["error"]["code"] == "invalid_credentials"
    assert unknown.json()["error"]["message"] == wrong_password.json()["error"]["message"]


async def test_login_blocked_user_403(seeded, db_session):
    response = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "blocked@example.com", "password": "password-123"},
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "user_blocked"


async def test_login_suspended_client_403(seeded, db_session):
    response = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "susp@example.com", "password": "password-123"},
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "client_suspended"


async def test_me_requires_token(seeded, db_session):
    response = await call(db_session, "GET", "/cabinet/v1/me")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


async def test_me_with_token(seeded, db_session):
    login = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "old-password-123"},
    )
    token = login.json()["access_token"]
    response = await call(db_session, "GET", "/cabinet/v1/me", headers=auth(token))
    assert response.status_code == 200
    body = response.json()
    assert body["email"] == "user@example.com"
    assert body["role"] == "client"
    assert body["client"]["id"] == str(seeded["client"].id)


async def test_refresh_and_reuse_of_used_token(seeded, db_session):
    login = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "old-password-123"},
    )
    old_refresh = login.json()["refresh_token"]

    refreshed = await call(
        db_session, "POST", "/cabinet/v1/auth/refresh", json={"refresh_token": old_refresh}
    )
    assert refreshed.status_code == 200
    new_tokens = refreshed.json()
    assert new_tokens["refresh_token"] != old_refresh

    # Old refresh token is now used: reuse must fail.
    reuse = await call(
        db_session, "POST", "/cabinet/v1/auth/refresh", json={"refresh_token": old_refresh}
    )
    assert reuse.status_code == 401
    assert reuse.json()["error"]["code"] == "unauthorized"

    # New pair keeps working.
    again = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/refresh",
        json={"refresh_token": new_tokens["refresh_token"]},
    )
    assert again.status_code == 200


async def test_logout_revokes_session(seeded, db_session):
    login = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "old-password-123"},
    )
    tokens = login.json()
    logout = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/logout",
        json={"refresh_token": tokens["refresh_token"]},
    )
    assert logout.status_code == 204

    access = await call(db_session, "GET", "/cabinet/v1/me", headers=auth(tokens['access_token']))
    assert access.status_code == 401
    refresh = await call(
        db_session,
        "POST",
        "/cabinet/v1/auth/refresh",
        json={"refresh_token": tokens["refresh_token"]},
    )
    assert refresh.status_code == 401


async def test_logout_unknown_token_still_204(seeded, db_session):
    response = await call(
        db_session, "POST", "/cabinet/v1/auth/logout", json={"refresh_token": "unknown-token"}
    )
    assert response.status_code == 204


async def test_change_password_success(seeded, db_session):
    login = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "old-password-123"},
    )
    tokens = login.json()

    changed = await call(
        db_session, "PATCH", "/cabinet/v1/me/password",
        json={"current_password": "old-password-123", "new_password": "new-password-456"},
        headers=auth(tokens['access_token']),
    )
    assert changed.status_code == 204

    old_login = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "old-password-123"},
    )
    assert old_login.status_code == 401
    new_login = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "new-password-456"},
    )
    assert new_login.status_code == 200

    # All previous sessions (including the one used for the change) are revoked.
    me = await call(db_session, "GET", "/cabinet/v1/me", headers=auth(tokens['access_token']))
    assert me.status_code == 401


async def test_change_password_wrong_current(seeded, db_session):
    login = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "old-password-123"},
    )
    response = await call(
        db_session, "PATCH", "/cabinet/v1/me/password",
        json={"current_password": "wrong-current", "new_password": "new-password-456"},
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_current_password"


async def test_change_password_too_short(seeded, db_session):
    login = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "user@example.com", "password": "old-password-123"},
    )
    response = await call(
        db_session, "PATCH", "/cabinet/v1/me/password",
        json={"current_password": "old-password-123", "new_password": "short"},
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
