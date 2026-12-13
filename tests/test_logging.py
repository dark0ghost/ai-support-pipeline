import json

from httpx import ASGITransport, AsyncClient

from app.core.logging import setup_logging
from app.main import app

API_KEY_VALUE = "sk_live_secret_value_123"
TOKEN_VALUE = "Bearer.jwt.token.secret"
PASSWORD_VALUE = "p@ssw0rd-secret"


def test_request_log_has_request_id_and_no_secrets(capfd):
    setup_logging("INFO")

    import asyncio

    async def send_request():
        headers = {
            "X-Request-ID": "req-abc-123",
            "X-API-Key": API_KEY_VALUE,
            "Authorization": TOKEN_VALUE,
        }
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/health", headers=headers, params={"password": PASSWORD_VALUE})

    response = asyncio.run(send_request())
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-abc-123"

    output = capfd.readouterr().out
    records = [json.loads(line) for line in output.splitlines() if line.strip()]
    request_records = [r for r in records if r.get("message") == "request_completed"]
    assert request_records, f"no request record in output: {output}"

    record = request_records[-1]
    assert record["request_id"] == "req-abc-123"
    assert record["path"] == "/health"

    # Secrets from headers and the body must never appear in logs.
    for secret in (API_KEY_VALUE, TOKEN_VALUE, PASSWORD_VALUE):
        assert secret not in output
