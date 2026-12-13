"""Contract tests: OpenAPI publication, versioning, unified errors (task 7.1)."""

from httpx import ASGITransport, AsyncClient

from app.main import create_app


async def call(path: str):
    async with AsyncClient(
        transport=ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        return await client.get(path)


async def test_openapi_published_with_required_paths():
    response = await call("/openapi.json")
    assert response.status_code == 200
    doc = response.json()
    paths = doc["paths"]
    assert "/api/v1/answers" in paths
    assert "/cabinet/v1/auth/login" in paths
    assert "/admin/v1/clients" in paths


async def test_openapi_describes_both_auth_schemes():
    response = await call("/openapi.json")
    doc = response.json()
    schemes = doc["components"]["securitySchemes"]
    # JWT sessions for cabinet/admin, API keys for integrations.
    assert any(s["type"] == "http" and s["scheme"] == "bearer" for s in schemes.values())
    assert any(s["type"] == "apiKey" and s["in"] == "header" for s in schemes.values())
    # The integration endpoints reference the API key scheme.
    answers = doc["paths"]["/api/v1/answers"]["post"]
    assert answers.get("security")


async def test_docs_available():
    response = await call("/docs")
    assert response.status_code == 200


async def test_unknown_version_returns_404_unified_format():
    response = await call("/api/v2/answers")
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert "message" in error
