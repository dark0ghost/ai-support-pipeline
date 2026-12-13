import pytest

from app.db.bootstrap import ensure_primary_admin
from app.models import ROLE_ADMIN
from app.repositories import UserRepository
from tests.helpers import call, login

pytestmark = pytest.mark.integration


async def test_primary_admin_created_on_empty_db_and_can_login(db_session):
    created = await ensure_primary_admin(
        db_session, email="root@example.com", password="first-secret-123"
    )
    assert created is True

    users = UserRepository(db_session)
    _, total = await users.list(limit=10)
    assert total == 1
    admins, _ = await users.list(limit=10)
    assert admins[0].role == ROLE_ADMIN
    assert admins[0].email == "root@example.com"

    tokens = await login(db_session, "root@example.com", "first-secret-123")
    assert tokens["user"]["role"] == ROLE_ADMIN


async def test_restart_does_not_duplicate_or_change_password(db_session):
    assert await ensure_primary_admin(
        db_session, email="root@example.com", password="first-secret-123"
    )
    await db_session.commit()

    # Second start: nothing to create, even with different credentials offered.
    assert not await ensure_primary_admin(
        db_session, email="root@example.com", password="other-secret-999"
    )
    assert not await ensure_primary_admin(
        db_session, email="second@example.com", password="first-secret-123"
    )

    users = UserRepository(db_session)
    admins, total = await users.list(limit=10)
    assert total == 1
    assert admins[0].email == "root@example.com"

    # Original password still works, the offered one does not exist.
    tokens = await login(db_session, "root@example.com", "first-secret-123")
    assert tokens["user"]["role"] == ROLE_ADMIN
    failed = await call(
        db_session, "POST", "/cabinet/v1/auth/login",
        json={"email": "root@example.com", "password": "other-secret-999"},
    )
    assert failed.status_code == 401


async def test_bootstrap_skipped_without_configuration(db_session):
    created = await ensure_primary_admin(db_session, email="", password="")
    assert created is False
    _, total = await UserRepository(db_session).list(limit=1)
    assert total == 0
