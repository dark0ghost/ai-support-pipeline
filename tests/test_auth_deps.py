import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_api_key_client, require_admin, require_client_user
from app.core.errors import setup_error_handlers
from app.core.jwt import decode_access_token
from app.core.security import generate_api_key, hash_api_key, hash_password
from app.db.engine import get_session
from app.db.sessions import SessionService
from app.models import ROLE_ADMIN
from app.repositories import ApiKeyRepository, ClientRepository, SessionRepository, UserRepository


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


pytestmark = pytest.mark.integration


def make_test_app(db_session: AsyncSession) -> FastAPI:
    test_app = FastAPI()
    setup_error_handlers(test_app)

    async def override_session():
        yield db_session

    test_app.dependency_overrides[get_session] = override_session

    @test_app.get("/cabinet/v1/ping")
    async def cabinet_ping(user=Depends(require_client_user)):
        return {"user_id": str(user.user.id), "client_id": str(user.client.id)}

    @test_app.get("/admin/v1/ping")
    async def admin_ping(user=Depends(require_admin)):
        return {"user_id": str(user.user.id)}

    @test_app.get("/api/v1/ping")
    async def api_ping(auth=Depends(get_api_key_client)):
        return {"client_id": str(auth.client.id)}

    return test_app


async def request(path: str, db_session, headers: dict | None = None):
    async with AsyncClient(
        transport=ASGITransport(app=make_test_app(db_session)), base_url="http://test"
    ) as client:
        return await client.get(path, headers=headers or {})


@pytest.fixture()
async def seeded(db_session):
    clients = ClientRepository(db_session)
    client_a = await clients.create(name="Client A")
    client_suspended = await clients.create(name="Suspended", is_active=False)
    users = UserRepository(db_session)
    cabinet_user = await users.create(
        email="cabinet@example.com",
        password_hash=hash_password("password123"),
        client_id=client_a.id,
    )
    admin_user = await users.create(
        email="admin@example.com",
        password_hash=hash_password("password123"),
        role=ROLE_ADMIN,
    )
    suspended_user = await users.create(
        email="susp@example.com",
        password_hash=hash_password("password123"),
        client_id=client_suspended.id,
    )
    await db_session.commit()

    keys = ApiKeyRepository(db_session)
    raw_key = generate_api_key()
    await keys.create(client_id=client_a.id, key_hash=hash_api_key(raw_key), name="integration")
    raw_suspended_key = generate_api_key()
    await keys.create(client_id=client_suspended.id, key_hash=hash_api_key(raw_suspended_key))
    await db_session.commit()

    sessions = SessionService(SessionRepository(db_session), users)
    cabinet_pair = await sessions.create_for_user(cabinet_user.id)
    suspended_pair = await sessions.create_for_user(suspended_user.id)
    admin_pair = await sessions.create_for_user(admin_user.id)
    await db_session.commit()

    return {
        "client_a": client_a,
        "client_suspended": client_suspended,
        "cabinet_user": cabinet_user,
        "admin_user": admin_user,
        "raw_key": raw_key,
        "raw_suspended_key": raw_suspended_key,
        "cabinet_token": cabinet_pair.access_token,
        "suspended_token": suspended_pair.access_token,
        "admin_token": admin_pair.access_token,
        "sessions": sessions,
    }


async def test_no_token_on_cabinet_returns_401(db_session):
    response = await request("/cabinet/v1/ping", db_session)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


async def test_revoked_session_token_returns_401(seeded, db_session):
    sid = decode_access_token(seeded["cabinet_token"])["sid"]
    await seeded["sessions"].revoke(sid)
    await db_session.commit()

    response = await request("/cabinet/v1/ping", db_session, auth(seeded['cabinet_token']))
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


async def test_api_key_instead_of_token_returns_401(seeded, db_session):
    response = await request("/cabinet/v1/ping", db_session, {"X-API-Key": seeded["raw_key"]})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


async def test_token_instead_of_api_key_returns_401(seeded, db_session):
    response = await request("/api/v1/ping", db_session, auth(seeded['cabinet_token']))
    assert response.status_code == 401


async def test_client_role_on_admin_surface_returns_403(seeded, db_session):
    response = await request("/admin/v1/ping", db_session, auth(seeded['cabinet_token']))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


async def test_admin_role_on_cabinet_surface_returns_403(seeded, db_session):
    response = await request("/cabinet/v1/ping", db_session, auth(seeded['admin_token']))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


async def test_client_user_passes_cabinet_and_key_passes_api(seeded, db_session):
    cabinet = await request("/cabinet/v1/ping", db_session, auth(seeded['cabinet_token']))
    assert cabinet.status_code == 200
    assert cabinet.json()["client_id"] == str(seeded["client_a"].id)

    api = await request("/api/v1/ping", db_session, {"X-API-Key": seeded["raw_key"]})
    assert api.status_code == 200
    assert api.json()["client_id"] == str(seeded["client_a"].id)

    admin = await request("/admin/v1/ping", db_session, auth(seeded['admin_token']))
    assert admin.status_code == 200


async def test_suspended_client_key_403_and_token_401(seeded, db_session):
    key_response = await request(
        "/api/v1/ping", db_session, {"X-API-Key": seeded["raw_suspended_key"]}
    )
    assert key_response.status_code == 403
    assert key_response.json()["error"]["code"] == "client_suspended"

    token_response = await request(
        "/cabinet/v1/ping", db_session, auth(seeded['suspended_token'])
    )
    assert token_response.status_code == 401
