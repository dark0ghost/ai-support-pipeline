import pytest

from app.core.jwt import decode_access_token
from app.db.sessions import SessionService
from app.repositories import SessionRepository, UserRepository

pytestmark = pytest.mark.integration


def make_service(db_session) -> SessionService:
    return SessionService(SessionRepository(db_session), UserRepository(db_session))


async def test_create_issue_and_active_session(db_session):
    users = UserRepository(db_session)
    user = await users.create(email="sess@example.com", password_hash="hash")
    await db_session.commit()

    service = make_service(db_session)
    pair = await service.create_for_user(user.id)
    await db_session.commit()

    payload = decode_access_token(pair.access_token)
    session_id = payload["sid"]
    active = await service.get_active_session(session_id)
    assert active is not None
    assert str(active.id) == session_id


async def test_rotation_invalidates_old_refresh_token(db_session):
    users = UserRepository(db_session)
    user = await users.create(email="rotate@example.com", password_hash="hash")
    await db_session.commit()

    service = make_service(db_session)
    first = await service.create_for_user(user.id)
    await db_session.commit()

    second = await service.rotate(first.refresh_token)
    assert second is not None
    await db_session.commit()

    # The old refresh token was used and must no longer work.
    assert await service.rotate(first.refresh_token) is None
    # New pair works.
    third = await service.rotate(second.refresh_token)
    assert third is not None
    await db_session.commit()


async def test_revoked_session_rejected(db_session):
    users = UserRepository(db_session)
    user = await users.create(email="revoke@example.com", password_hash="hash")
    await db_session.commit()

    service = make_service(db_session)
    pair = await service.create_for_user(user.id)
    await db_session.commit()

    payload = decode_access_token(pair.access_token)
    await service.revoke(payload["sid"])
    await db_session.commit()

    assert await service.get_active_session(payload["sid"]) is None
    assert await service.rotate(pair.refresh_token) is None


async def test_revoke_all_for_user(db_session):
    users = UserRepository(db_session)
    user = await users.create(email="all@example.com", password_hash="hash")
    await db_session.commit()

    service = make_service(db_session)
    first = await service.create_for_user(user.id)
    second = await service.create_for_user(user.id)
    await db_session.commit()

    revoked = await service.revoke_all_for_user(user.id)
    await db_session.commit()
    assert revoked == 2
    for pair in (first, second):
        sid = decode_access_token(pair.access_token)["sid"]
        assert await service.get_active_session(sid) is None
