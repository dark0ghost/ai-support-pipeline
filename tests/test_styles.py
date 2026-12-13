from uuid import uuid4

import pytest

from app.models import ROLE_ADMIN
from app.repositories import ClientRepository, UserRepository
from tests.helpers import auth, call, token_for

pytestmark = pytest.mark.integration


async def admin_token(db_session) -> str:
    users = UserRepository(db_session)
    admin = await users.create(
        email=f"adm-{uuid4().hex[:8]}@example.com", password_hash="h", role=ROLE_ADMIN
    )
    await db_session.commit()
    return await token_for(db_session, admin)


@pytest.fixture()
async def cabinet_context(db_session):
    """A client user with a cabinet session; returns (db_session, headers, client)."""
    clients = ClientRepository(db_session)
    client = await clients.create(name="Клиент со стилем")
    users = UserRepository(db_session)
    user = await users.create(
        email=f"style-{uuid4().hex[:6]}@example.com", password_hash="h", client_id=client.id
    )
    await db_session.commit()
    token = await token_for(db_session, user)
    return {"client": client, "headers": auth(token)}


async def test_create_and_list_styles(db_session, cabinet_context):
    admin = await admin_token(db_session)
    created = await call(
        db_session,
        "POST",
        "/admin/v1/styles",
        headers=auth(admin),
        json={"name": "дружелюбный", "instruction": "Отвечай тепло и на «вы»"},
    )
    assert created.status_code == 201
    style = created.json()
    assert style["name"] == "дружелюбный"
    assert style["instruction"] == "Отвечай тепло и на «вы»"

    listing = await call(db_session, "GET", "/admin/v1/styles", headers=auth(admin))
    assert listing.status_code == 200
    assert any(s["id"] == style["id"] for s in listing.json()["items"])


async def test_update_style(db_session, cabinet_context):
    admin = await admin_token(db_session)
    style = (
        await call(
            db_session,
            "POST",
            "/admin/v1/styles",
            headers=auth(admin),
            json={"name": "строгий", "instruction": "Быть кратким"},
        )
    ).json()

    updated = await call(
        db_session,
        "PATCH",
        f"/admin/v1/styles/{style['id']}",
        headers=auth(admin),
        json={"instruction": "Быть кратким и вежливым"},
    )
    assert updated.status_code == 200
    assert updated.json()["instruction"] == "Быть кратким и вежливым"


async def test_delete_used_style_resets_client_selection(db_session, cabinet_context):
    admin = await admin_token(db_session)
    headers = cabinet_context["headers"]

    style = (
        await call(
            db_session,
            "POST",
            "/admin/v1/styles",
            headers=auth(admin),
            json={"name": "удаляемый", "instruction": "Инструкция"},
        )
    ).json()

    # The client selects the style.
    selected = await call(
        db_session,
        "PATCH",
        "/cabinet/v1/client",
        headers=headers,
        json={"answer_style_id": style["id"]},
    )
    assert selected.status_code == 200
    assert selected.json()["answer_style"]["id"] == style["id"]

    # Admin deletes the style: selection is reset.
    deleted = await call(
        db_session, "DELETE", f"/admin/v1/styles/{style['id']}", headers=auth(admin)
    )
    assert deleted.status_code == 204

    card = await call(db_session, "GET", "/cabinet/v1/client", headers=headers)
    assert card.status_code == 200
    assert card.json()["answer_style"] is None

    # The style is gone from the catalog.
    listing = await call(db_session, "GET", "/admin/v1/styles", headers=auth(admin))
    assert all(s["id"] != style["id"] for s in listing.json()["items"])


async def test_cabinet_style_selection_flow(db_session, cabinet_context):
    admin = await admin_token(db_session)
    headers = cabinet_context["headers"]

    style = (
        await call(
            db_session,
            "POST",
            "/admin/v1/styles",
            headers=auth(admin),
            json={"name": "деловой", "instruction": "Официальный тон"},
        )
    ).json()

    # Select.
    selected = await call(
        db_session,
        "PATCH",
        "/cabinet/v1/client",
        headers=headers,
        json={"answer_style_id": style["id"]},
    )
    assert selected.status_code == 200
    assert selected.json()["answer_style"]["name"] == "деловой"

    # Unknown style: 422 and the previous choice survives.
    unknown = await call(
        db_session,
        "PATCH",
        "/cabinet/v1/client",
        headers=headers,
        json={"answer_style_id": str(uuid4())},
    )
    assert unknown.status_code == 422
    assert unknown.json()["error"]["code"] == "validation_error"
    card = await call(db_session, "GET", "/cabinet/v1/client", headers=headers)
    assert card.json()["answer_style"]["id"] == style["id"]

    # null clears the choice.
    cleared = await call(
        db_session,
        "PATCH",
        "/cabinet/v1/client",
        headers=headers,
        json={"answer_style_id": None},
    )
    assert cleared.status_code == 200
    assert cleared.json()["answer_style"] is None


async def test_cabinet_catalog_has_no_client_data(db_session, cabinet_context):
    admin = await admin_token(db_session)
    await call(
        db_session,
        "POST",
        "/admin/v1/styles",
        headers=auth(admin),
        json={"name": "нейтральный", "instruction": "Без оценок"},
    )

    listing = await call(
        db_session, "GET", "/cabinet/v1/styles", headers=cabinet_context["headers"]
    )
    assert listing.status_code == 200
    body = listing.json()
    assert body["total"] >= 1
    for item in body["items"]:
        assert set(item.keys()) == {"id", "name", "instruction"}

    # No client names/ids anywhere in the payload.
    import json as jsonlib

    payload = jsonlib.dumps(body)
    assert "Клиент со стилем" not in payload
    assert str(cabinet_context["client"].id) not in payload


async def test_cabinet_endpoints_require_client_role(db_session, cabinet_context):
    # Admin cannot use cabinet endpoints.
    admin = await admin_token(db_session)
    forbidden = await call(db_session, "GET", "/cabinet/v1/client", headers=auth(admin))
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "forbidden"

    # No token at all.
    unauthorized = await call(db_session, "GET", "/cabinet/v1/styles")
    assert unauthorized.status_code == 401


async def test_cabinet_card_fields(db_session, cabinet_context):
    headers = cabinet_context["headers"]
    card = await call(db_session, "GET", "/cabinet/v1/client", headers=headers)
    assert card.status_code == 200
    body = card.json()
    assert body["name"] == "Клиент со стилем"
    assert body["status"] == "active"
    assert body["answer_style"] is None
