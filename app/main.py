from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware

from app.api.routes import (
    admin_clients,
    admin_styles,
    admin_users,
    cabinet_auth,
    cabinet_client,
    cabinet_keys,
    cabinet_pairs,
)
from app.api.routes import health as health_routes
from app.api.routes import integration as integration_routes
from app.core.config import settings
from app.core.errors import setup_error_handlers
from app.core.logging import get_logger, set_request_id, setup_logging
from app.db.bootstrap import ensure_primary_admin
from app.db.engine import session_factory
from app.vector import get_vector_store

logger = get_logger(__name__)


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or set_request_id()
        set_request_id(request_id)
        started = perf_counter()
        response = await call_next(request)
        duration_ms = round((perf_counter() - started) * 1000, 2)
        # Only identifiers and timings are logged; headers and bodies never are.
        logger.info(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        response.headers["X-Request-ID"] = request_id
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.app.log_level)
    logger.info("application_startup")
    # First run on an empty database creates the initial administrator.
    async with session_factory() as session:
        await ensure_primary_admin(session)
    # Collection and client_id index are created on start; failures are reported
    # by GET /health/ready instead of crashing the process.
    try:
        await get_vector_store().ensure_collection()
    except Exception as exc:
        logger.warning("vector_collection_setup_failed", error=type(exc).__name__)
    yield
    logger.info("application_shutdown")


def create_app() -> FastAPI:
    app = FastAPI(title="AI Support Pipeline", version="0.1.0", lifespan=lifespan)

    app.add_middleware(RequestIdMiddleware)
    setup_error_handlers(app)

    app.include_router(cabinet_auth.router, prefix="/cabinet/v1", tags=["cabinet"])
    app.include_router(cabinet_keys.router, prefix="/cabinet/v1", tags=["cabinet"])
    app.include_router(cabinet_client.router, prefix="/cabinet/v1", tags=["cabinet"])
    app.include_router(admin_clients.router, prefix="/admin/v1", tags=["admin"])
    app.include_router(admin_users.router, prefix="/admin/v1", tags=["admin"])
    app.include_router(admin_styles.router, prefix="/admin/v1", tags=["admin"])
    app.include_router(health_routes.router, tags=["health"])
    app.include_router(integration_routes.router, prefix="/api/v1", tags=["integration"])
    app.include_router(cabinet_pairs.router, prefix="/cabinet/v1", tags=["cabinet"])

    @app.get("/health")
    async def health_check():
        return {"status": "ok"}

    return app


app = create_app()
