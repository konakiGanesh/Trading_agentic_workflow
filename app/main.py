"""
app/main.py
===========
FastAPI Application Entry Point.

Startup sequence:
1. Load and validate settings
2. Configure structured logging
3. Connect Redis and PostgreSQL
4. Start execution engine background task
5. Mount API routers
6. Expose Prometheus metrics endpoint

Shutdown sequence (lifespan):
1. Stop execution engine
2. Close Redis pool
3. Dispose DB engine
"""
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from app.api.routes import webhook
from app.api.routes import dashboard, strategies
from app.config.settings import get_settings
from app.database.connection import close_db, create_tables
from app.execution.engine import ExecutionEngine
from app.utils.logger import configure_logging, get_logger
from app.utils.redis_client import close_redis, get_redis

settings = get_settings()
configure_logging(log_level=settings.log_level, debug=settings.debug)
log = get_logger(__name__)

# Shared engine instance (accessible via app.state)
_execution_engine: ExecutionEngine | None = None


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _execution_engine

    log.info(
        "AI Trading Agent starting",
        env=settings.app_env,
        paper_trading=settings.enable_paper_trading,
        live_trading=settings.enable_live_trading,
    )

    # ── Startup ───────────────────────────────────────────────────────────
    await get_redis()                  # warm up connection pool
    await create_tables()              # idempotent DDL

    _execution_engine = ExecutionEngine()
    await _execution_engine.start()
    app.state.execution_engine = _execution_engine

    log.info("Startup complete — ready to receive signals")
    yield

    # ── Shutdown ──────────────────────────────────────────────────────────
    log.info("Shutting down...")
    if _execution_engine:
        await _execution_engine.stop()
    await close_redis()
    await close_db()
    log.info("Shutdown complete")


# ── Application ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Trading Agent",
        description=(
            "Production-grade automated trading platform. "
            "Supports TradingView webhooks, Dhan broker, paper and live trading."
        ),
        version="1.0.0",
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000"] if settings.debug else [],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # ── Prometheus instrumentation ────────────────────────────────────────
    Instrumentator(
        should_group_status_codes=True,
        excluded_handlers=["/metrics", "/health"],
    ).instrument(app).expose(app, endpoint="/metrics")

    # ── Routers ───────────────────────────────────────────────────────────
    app.include_router(webhook.router, prefix="/api/v1")
    app.include_router(dashboard.router, prefix="/api/v1")
    app.include_router(strategies.router, prefix="/api/v1")

    # ── Global error handler ──────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def _global_handler(request: Request, exc: Exception) -> JSONResponse:
        log.error("Unhandled exception", path=str(request.url), error=str(exc), exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    # ── Health endpoint ───────────────────────────────────────────────────
    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "healthy", "env": settings.app_env}

    return app


app = create_app()
