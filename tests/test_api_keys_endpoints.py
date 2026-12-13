import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import Depends
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_api_key_client
from app.core.jwt import create_access_token
from app.core.security import generate_api_key, hash_api_key
from app.db.engine import get_session
from app.main import create_app
from app.models import Session
from app.repositories import ApiKeyRepository, ClientRepository, UserRepository


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


pytestmark = pytest.mark.integration


def make_test_app(db_session: AsyncSession):
    test_app = create_app()

    async def override_session():
        yield db_session

    test_app.dependency_overrides[get_session] = override_session

    # A stand-in for /api/v1/answers, which arrives with the pipeline tasks.
    @test_app.get("/api/v1/ping")
    async def api_ping(auth=Depends(get_api_key_client)):
        return {"client_id": str(auth.client.id)}

    return test_app


async def call(db_session, method: str, path: str, **kwargs):
    async with AsyncClient(
        transport=ASGITransport(app=make_test_app(db_session)), base_url="http://test"
    ) as client:
        return await client.request(method, path, **kwargs)


async def token_for(db_session, user) -> str:
    """Issue a session for the user and return its access token."""
    session_row = Session(
        user_id=user.id,
        refresh_token_hash=uuid.uuid4().hex,
        expires_at=datetime.now(UTC) + timedelta(days=1),
    )
    db_session.add(session_row)
    await db_session.commit()
    return create_access_token(user.id, session_row.id)


@pytest.fixture()
async def seeded(db_session):
    clients = ClientRepository(db_session)
    client_a = await clients.create(name="Client A")
    client_b = await clients.create(name="Client B")
    users = UserRepository(db_session)
    user_a = await users.create(
        email="keys-a@example.com", password_hash="hash", client_id=client_a.id
    )
    user_b = await users.create(
        email="keys-b@example.com", password_hash="hash", client_id=client_b.id
    )
    keys = ApiKeyRepository(db_session)
    existing_key = generate_api_key()
    existing_b = generate_api_key()
    await keys.create(client_id=client_a.id, key_hash=hash_api_key(existing_key), name="old")
    await keys.create(client_id=client_b.id, key_hash=hash_api_key(existing_b), name="b-key")
    await db_session.commit()
    return {
        "client_a": client_a,
        "client_b": client_b,
        "user_a": user_a,
        "user_b": user_b,
        "existing_key": existing_key,
        "existing_b": existing_b,
    }


async def test_create_key_returns_full_value_once(seeded, db_session):
    headers = {"Authorization": f"Bearer {await token_for(db_session, seeded['user_a'])}"}

    created = await call(
        db_session, "POST", "/cabinet/v1/api-keys", headers=headers, json={"name": "бот в чате"}
    )
    assert created.status_code == 201
    body = created.json()
    assert body["name"] == "бот в чате"
    assert body["key"].startswith("sk_")
    assert len(body["key"]) == 46  # sk_ + 43 chars
    assert body["status"] == "active"

    # The created key works on the integration surface.
    api = await call(db_session, "GET", "/api/v1/ping", headers={"X-API-Key": body["key"]})
    assert api.status_code == 200
    assert api.json()["client_id"] == str(seeded["client_a"].id)

    # List shows metadata only, never the value.
    listing = await call(db_session, "GET", "/cabinet/v1/api-keys", headers=headers)
    assert listing.status_code == 200
    assert listing.json()["total"] == 2
    items = listing.json()["items"]
    assert all("key" not in item and "key_hash" not in item for item in items)
    assert {item["status"] for item in items} == {"active"}


async def test_revoked_key_stops_working_and_stays_in_list(seeded, db_session):
    headers = {"Authorization": f"Bearer {await token_for(db_session, seeded['user_a'])}"}

    created = await call(
        db_session, "POST", "/cabinet/v1/api-keys", headers=headers, json={"name": "to-revoke"}
    )
    key_value = created.json()["key"]
    key_id = created.json()["id"]

    api_before = await call(db_session, "GET", "/api/v1/ping", headers={"X-API-Key": key_value})
    assert api_before.status_code == 200

    revoked = await call(db_session, "DELETE", f"/cabinet/v1/api-keys/{key_id}", headers=headers)
    assert revoked.status_code == 204

    api_after = await call(db_session, "GET", "/api/v1/ping", headers={"X-API-Key": key_value})
    assert api_after.status_code == 401
    assert api_after.json()["error"]["code"] == "unauthorized"

    listing = await call(db_session, "GET", "/cabinet/v1/api-keys", headers=headers)
    items = {item["id"]: item["status"] for item in listing.json()["items"]}
    assert items[key_id] == "revoked"


async def test_revoking_foreign_key_returns_404_and_key_still_works(seeded, db_session):
    headers_a = {"Authorization": f"Bearer {await token_for(db_session, seeded['user_a'])}"}

    # user_a cannot revoke user_b's key (nor even see it in the list).
    b_listing = await call(db_session, "GET", "/cabinet/v1/api-keys", headers=headers_a)
    assert b_listing.status_code == 200
    b_ids = {item["name"] for item in b_listing.json()["items"]}
    assert "b-key" not in b_ids

    keys_b = ApiKeyRepository(db_session)
    b_key = await keys_b.get_by_hash(hash_api_key(seeded["existing_b"]))
    foreign = await call(
        db_session, "DELETE", f"/cabinet/v1/api-keys/{b_key.id}", headers=headers_a
    )
    assert foreign.status_code == 404
    assert foreign.json()["error"]["code"] == "not_found"

    # The key of client B keeps working.
    api = await call(db_session, "GET", "/api/v1/ping", headers={"X-API-Key": seeded["existing_b"]})
    assert api.status_code == 200
    assert api.json()["client_id"] == str(seeded["client_b"].id)


async def test_cabinet_endpoints_reject_api_key(seeded, db_session):
    response = await call(
        db_session,
        "GET",
        "/cabinet/v1/api-keys",
        headers={"X-API-Key": seeded["existing_key"]},
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
