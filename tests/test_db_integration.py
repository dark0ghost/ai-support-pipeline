import uuid

import pytest
from sqlalchemy import select

from app.models import ApiKey, QaPair
from app.repositories import ApiKeyRepository, ClientRepository, QaPairRepository, UserRepository

pytestmark = pytest.mark.integration


async def test_duplicate_email_violates_unique_constraint(db_session):
    from sqlalchemy.exc import IntegrityError

    users = UserRepository(db_session)
    await users.create(email="dup@example.com", password_hash="hash1")
    await db_session.commit()

    # flush inside create raises; the constraint rejects the second insert
    with pytest.raises(IntegrityError):
        await users.create(email="dup@example.com", password_hash="hash2")
        await db_session.commit()


async def test_client_a_does_not_see_client_b_records(db_session):
    clients = ClientRepository(db_session)
    client_a = await clients.create(name="Client A")
    client_b = await clients.create(name="Client B")
    await db_session.commit()

    keys = ApiKeyRepository(db_session)
    key_a = await keys.create(client_id=client_a.id, key_hash="hash-a")
    key_b = await keys.create(client_id=client_b.id, key_hash="hash-b")

    pairs = QaPairRepository(db_session)
    pair_a = await pairs.create(
        client_id=client_a.id, question="q-a", adapted_question="q-a*", answer="a"
    )
    pair_b = await pairs.create(
        client_id=client_b.id, question="q-b", adapted_question="q-b*", answer="b"
    )
    await db_session.commit()

    a_keys, keys_total = await keys.list(client_id=client_a.id)
    assert [k.id for k in a_keys] == [key_a.id]
    assert keys_total == 1
    assert key_b.id not in {k.id for k in a_keys}

    a_pairs, pairs_total = await pairs.list(client_id=client_a.id)
    assert [p.id for p in a_pairs] == [pair_a.id]
    assert pairs_total == 1
    assert pair_b.id not in {p.id for p in a_pairs}

    unknown_keys, unknown_total = await keys.list(client_id=uuid.uuid4())
    assert unknown_keys == [] and unknown_total == 0

    # Direct fetch of a foreign record is possible only by explicit id,
    # list operations above are always scoped to the given client.
    fetched_b = await db_session.execute(select(ApiKey).where(ApiKey.id == key_b.id))
    assert fetched_b.scalar_one().client_id == client_b.id
    fetched_pair = await db_session.execute(select(QaPair).where(QaPair.id == pair_b.id))
    assert fetched_pair.scalar_one().client_id == client_b.id
