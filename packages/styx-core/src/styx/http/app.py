"""FastAPI app factory для Styx core daemon."""

from __future__ import annotations

import time

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from styx import __version__
from styx.config import StyxConfig
from styx.embedding_activity import InferenceActivity
from styx.host_model import HostModelBroker
from styx.http.social_auth import load_social_principals
from styx.http.routes import (
    affect as affect_route,
    agent as agent_route,
    agent_state as agent_state_route,
    analytics as analytics_route,
    confirm_usage as confirm_usage_route,
    cognition as cognition_route,
    world as world_route,
    context as context_route,
    dialogue as dialogue_route,
    explain as explain_route,
    healthz as healthz_route,
    host_model as host_model_route,
    ingest as ingest_route,
    ingest_document as ingest_document_route,
    maintenance as maintenance_route,
    memory_store as memory_store_route,
    pre_llm as pre_llm_route,
    recall as recall_route,
    reinterpret as reinterpret_route,
    relations as relations_route,
    search_archive as search_archive_route,
    social as social_route,
    sync_turn as sync_turn_route,
)


def create_app(config: StyxConfig) -> FastAPI:
    """Build FastAPI app с конфигом и подключёнными route'ами.

    State который handler'ы читают через ``request.app.state``:

    - ``config`` — ``StyxConfig``
    - ``started_at`` — ``time.monotonic()`` при старте
    - ``worker_queue`` — словарь из health_snapshot worker'а (опционально,
      устанавливается в ``server.py`` если worker запущен)
    - ``last_drain_progress_age_s`` — для /readyz (опционально)
    """
    app = FastAPI(
        title="styx-core",
        version=__version__,
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.config = config
    app.state.started_at = time.monotonic()
    app.state.host_model_broker = (
        HostModelBroker(config.host_model_tokens) if config.host_model_tokens else None
    )
    activity = InferenceActivity() if config.embedding_profiles else None
    app.state.embedding_activity = activity
    if activity is not None:
        @app.middleware("http")
        async def track_inference(request: Request, call_next):
            path = request.url.path
            if path in {"/healthz", "/readyz"} or path.startswith("/model/host/"):
                return await call_next(request)
            with activity.foreground():
                return await call_next(request)
    app.state.social_principals = load_social_principals(
        config.social_principals_file
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        # Pydantic normally echoes the rejected input, including private data.
        if request.url.path.startswith("/world/"):
            return JSONResponse(status_code=422, content={"detail": "invalid world request"})
        if request.url.path.startswith("/social/"):
            return JSONResponse(status_code=422, content={"detail": "invalid social request"})
        if request.url.path.startswith("/model/host/"):
            return JSONResponse(status_code=422, content={"detail": "invalid host model request"})
        return await request_validation_exception_handler(request, exc)

    app.include_router(healthz_route.router)
    app.include_router(host_model_route.router)
    app.include_router(agent_route.router)
    app.include_router(sync_turn_route.router)
    app.include_router(recall_route.router)
    app.include_router(context_route.router)
    app.include_router(pre_llm_route.router)
    app.include_router(affect_route.router)
    app.include_router(cognition_route.router)
    app.include_router(world_route.router)
    app.include_router(agent_state_route.router)
    app.include_router(memory_store_route.router)
    app.include_router(relations_route.router)
    app.include_router(search_archive_route.router)
    app.include_router(reinterpret_route.router)
    app.include_router(ingest_route.router)
    app.include_router(ingest_document_route.router)
    app.include_router(dialogue_route.router)
    app.include_router(explain_route.router)
    app.include_router(analytics_route.router)
    app.include_router(confirm_usage_route.router)
    app.include_router(maintenance_route.router)
    app.include_router(social_route.router)
    return app
