import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, Field

from app.core.errors import AppError, setup_error_handlers
from app.main import app


class EchoRequest(BaseModel):
    question: str = Field(min_length=1)


def make_test_app() -> FastAPI:
    test_app = FastAPI()
    setup_error_handlers(test_app)

    @test_app.post("/echo")
    async def echo(payload: EchoRequest):
        return {"question": payload.question}

    @test_app.get("/app-error")
    async def app_error():
        raise AppError(code="not_found", message="no such thing", status_code=404)

    @test_app.get("/stage-failure")
    async def stage_failure():
        raise AppError(
            code="upstream_unavailable",
            message="Stage failed",
            status_code=502,
            details={"stage": "embed"},
        )

    @test_app.get("/http-401")
    async def http_401():
        raise HTTPException(status_code=401, detail="No auth")

    @test_app.get("/http-403")
    async def http_403():
        raise HTTPException(status_code=403, detail="Forbidden")

    @test_app.get("/boom")
    async def boom():
        raise RuntimeError("secret-value-nobody-should-see")

    return test_app


@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_404_returns_unified_error():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/nonexistent")
        assert response.status_code == 404
        data = response.json()
        assert data["error"]["code"] == "not_found"
        assert "message" in data["error"]


@pytest.mark.asyncio
async def test_validation_error_422_with_fields():
    test_app = make_test_app()
    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        response = await client.post("/echo", json={"question": ""})
        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == "validation_error"
        assert error["details"]["fields"]


@pytest.mark.asyncio
async def test_app_error_uses_own_status_and_code():
    test_app = make_test_app()
    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        response = await client.get("/app-error")
        assert response.status_code == 404
        error = response.json()["error"]
        assert error["code"] == "not_found"
        assert error["message"] == "no such thing"


@pytest.mark.asyncio
async def test_stage_failure_502_with_stage_details():
    test_app = make_test_app()
    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        response = await client.get("/stage-failure")
        assert response.status_code == 502
        error = response.json()["error"]
        assert error["code"] == "upstream_unavailable"
        assert error["details"]["stage"] == "embed"


@pytest.mark.asyncio
async def test_http_exception_uses_own_status_and_code():
    test_app = make_test_app()
    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        for path, expected_status, expected_code in [
            ("/http-401", 401, "unauthorized"),
            ("/http-403", 403, "forbidden"),
        ]:
            response = await client.get(path)
            assert response.status_code == expected_status
            assert response.json()["error"]["code"] == expected_code


@pytest.mark.asyncio
async def test_unhandled_error_500_without_internal_details():
    test_app = make_test_app()
    # ServerErrorMiddleware sends the JSON response and re-raises the exception;
    # ASGITransport re-raises it unless told otherwise.
    transport = ASGITransport(app=test_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/boom")
        assert response.status_code == 500
        error = response.json()["error"]
        assert error["code"] == "internal_error"
        assert error["details"] == {}
        assert "secret-value-nobody-should-see" not in response.text
