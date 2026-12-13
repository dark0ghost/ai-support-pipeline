import re

from app.core.security import (
    generate_api_key,
    generate_refresh_token,
    hash_api_key,
    hash_password,
    hash_refresh_token,
    verify_password,
)

API_KEY_RE = re.compile(r"^sk_[A-Za-z0-9_-]{43}$")


def test_correct_password_verifies():
    password_hash = hash_password("correct horse battery staple")
    assert verify_password(password_hash, "correct horse battery staple") is True


def test_wrong_password_fails():
    password_hash = hash_password("correct horse battery staple")
    assert verify_password(password_hash, "wrong password") is False


def test_api_key_format():
    api_key = generate_api_key()
    assert API_KEY_RE.match(api_key), api_key


def test_api_key_hash_is_reproducible():
    api_key = generate_api_key()
    first = hash_api_key(api_key)
    second = hash_api_key(api_key)
    assert first == second
    assert len(first) == 64  # SHA-256 hex digest
    assert api_key not in first  # value itself is never recoverable


def test_refresh_token_hash_is_reproducible():
    token = generate_refresh_token()
    assert hash_refresh_token(token) == hash_refresh_token(token)
    assert len(hash_refresh_token(token)) == 64
