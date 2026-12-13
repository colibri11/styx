"""Healthz / Readyz endpoints — без auth, всегда доступны.

Liveness: процесс жив, Postgres ping ok.
Readiness: drain progress and configured inference providers.

Заменяет старый ``observability/healthz.py`` (stdlib HTTP server),
который был удалён в Phase A.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request

import psycopg
from fastapi import APIRouter, Request, Response

from styx import __version__
from styx.config import StyxConfig
from styx.host_model import HostModelBroker
from styx.http.models import HealthzResponse, ReadyzResponse
from styx.openai_compat import ping_models

router = APIRouter()


@router.get("/healthz", response_model=HealthzResponse)
def healthz(request: Request, response: Response) -> HealthzResponse:
    config = request.app.state.config
    started_at: float = request.app.state.started_at
    uptime = time.monotonic() - started_at
    pg_ok = _ping_postgres(config.database_url)
    status = "ok" if pg_ok else "down"
    if not pg_ok:
        response.status_code = 503
    return HealthzResponse(
        status=status,
        uptime_s=round(uptime, 2),
        postgres="ok" if pg_ok else "down",
        version=__version__,
    )


@router.get("/readyz", response_model=ReadyzResponse)
def readyz(request: Request, response: Response) -> ReadyzResponse:
    config = request.app.state.config
    started_at: float = request.app.state.started_at
    uptime = time.monotonic() - started_at
    ollama, embeddings, generation, available = inference_status(
        config, request.app.state.host_model_broker,
    )

    # D15: worker запущен внутри daemon — health_snapshot есть.
    worker = getattr(request.app.state, "worker", None)
    if worker is not None:
        snap = worker.health_snapshot()
        drain_age = round(snap.get("last_drain_progress_age_s", 0.0), 2)
        queue_state = snap.get("queue", {}) or {}
    else:
        # TestClient / standalone-app без worker'а (юнит-тесты HTTP API).
        drain_age = None
        queue_state = {}

    threshold = config.healthz_readiness_threshold_s
    drain_ok = drain_age is None or drain_age < threshold
    status = "ok" if embeddings == generation == "ok" and drain_ok else "down"
    if status == "down":
        response.status_code = 503

    return ReadyzResponse(
        status=status,
        uptime_s=round(uptime, 2),
        last_drain_progress_age_s=drain_age,
        ollama=ollama,
        embeddings=embeddings,
        generation=generation,
        host_executors_ready=available,
        queue=queue_state,
        version=__version__,
    )


def inference_status(config: StyxConfig, broker: HostModelBroker | None = None) -> tuple[str, str, str, int]:
    embedding_url = config.embedding_url or config.ollama_url
    if config.embedding_backend == "local":
        from styx.embedding import EmbeddingError
        from styx.embedding_profiles import EmbeddingMigrationError, embedding_profile
        from styx.local_embedding import check_local

        try:
            profile = embedding_profile(config)
            check_local(profile.model, profile.digest)
            embedding_ok = True
        except (EmbeddingError, EmbeddingMigrationError):
            embedding_ok = False
    elif config.embedding_backend == "openai":
        embedding_ok = ping_models(embedding_url, config.embedding_api_key)
    else:
        embedding_ok = _ping_ollama(embedding_url)

    available = len(broker.available_agents()) if broker is not None else 0
    if config.llm_backend == "host":
        generation_ok = available > 0
    elif config.llm_backend == "openai":
        generation_ok = ping_models(config.llm_url, config.llm_api_key)
    elif config.embedding_backend == "ollama" and config.llm_url == embedding_url:
        generation_ok = embedding_ok
    else:
        generation_ok = _ping_ollama(config.llm_url)

    ollama_checks = []
    if config.embedding_backend == "ollama":
        ollama_checks.append(embedding_ok)
    if config.llm_backend == "ollama":
        ollama_checks.append(generation_ok)
    ollama = ("ok" if all(ollama_checks) else "down") if ollama_checks else "unused"
    return ollama, "ok" if embedding_ok else "down", "ok" if generation_ok else "down", available


def _ping_postgres(dsn: str, *, timeout_s: float = 2.0) -> bool:
    try:
        with psycopg.connect(dsn, connect_timeout=int(timeout_s)) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return True
    except Exception:  # noqa: BLE001
        return False


def _ping_ollama(url: str, *, timeout_s: float = 2.0) -> bool:
    if not url:
        return False
    try:
        req = urllib.request.Request(url.rstrip("/") + "/", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False
    except Exception:  # noqa: BLE001
        return False
