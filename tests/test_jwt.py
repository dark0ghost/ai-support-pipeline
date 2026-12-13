from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt as pyjwt
import pytest

from app.core.config import settings
from app.core.errors import AppError
from app.core.jwt import create_access_token, decode_access_token


def test_valid_token_decodes_with_sub_and_sid():
    user_id, session_id = uuid4(), uuid4()
    token = create_access_token(user_id, session_id)
    payload = decode_access_token(token)
    assert payload["sub"] == str(user_id)
    assert payload["sid"] == str(session_id)
    assert payload["type"] == "access"


def test_expired_token_rejected():
    now = datetime.now(UTC)
    payload = {
        "sub": str(uuid4()),
        "sid": str(uuid4()),
        "type": "access",
        "iat": now - timedelta(hours=1),
        "exp": now - timedelta(minutes=30),
    }
    token = pyjwt.encode(payload, settings.jwt.secret, algorithm="HS256")
    with pytest.raises(AppError) as exc_info:
        decode_access_token(token)
    assert exc_info.value.status_code == 401
    assert exc_info.value.code == "unauthorized"


def test_wrong_signature_rejected():
    user_id, session_id = uuid4(), uuid4()
    token = create_access_token(user_id, session_id)
    # Token signed with a different secret.
    forged = pyjwt.encode(
        {
            "sub": str(user_id),
            "sid": str(session_id),
            "type": "access",
            "iat": datetime.now(UTC),
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        "another-secret-not-used-in-config-0123456789",
        algorithm="HS256",
    )
    with pytest.raises(AppError) as exc_info:
        decode_access_token(forged)
    assert exc_info.value.status_code == 401

    # Tampered payload must also fail signature check.
    unsigned_parts = token.split(".")
    fake_payload = "eyJzdWIiOiIxMjM0NTY3ODkwIiwic2lkIjoiYWJjZGVmIiwidHlwZSI6ImFjY2VzcyJ9"
    tampered = unsigned_parts[0] + "." + fake_payload + "." + unsigned_parts[2]
    with pytest.raises(AppError):
        decode_access_token(tampered)


def test_refresh_or_garbage_type_rejected():
    payload = {
        "sub": str(uuid4()),
        "sid": str(uuid4()),
        "type": "refresh",
        "iat": datetime.now(UTC),
        "exp": datetime.now(UTC) + timedelta(minutes=5),
    }
    token = pyjwt.encode(payload, settings.jwt.secret, algorithm="HS256")
    with pytest.raises(AppError):
        decode_access_token(token)
    with pytest.raises(AppError):
        decode_access_token("not-a-token")
