"""Named embedding configurations and a fence for the active database vectors."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import psycopg

if TYPE_CHECKING:
    from styx.config import StyxConfig

VECTOR_DIM = 768
# Shared for the lifetime of services with an active embedder. The admin
# cutover takes the exclusive variant before replacing canonical vectors.
EMBEDDING_RUNTIME_LOCK = 8294362058217015


class EmbeddingMigrationError(RuntimeError):
    """Safe operational error for migration commands and startup."""


@dataclass(frozen=True)
class EmbeddingProfile:
    name: str
    backend: str
    base_url: str
    model: str
    dim: int
    timeout: float
    revision: str = ""
    api_key: str | None = field(default=None, repr=False)
    digest: str = ""

    @property
    def fingerprint(self) -> str:
        key: tuple[object, ...] = (self.backend, self.base_url.rstrip("/"), self.model, self.dim, self.revision)
        if self.backend == "local":
            # Moving identical weights between host and container is harmless.
            key = ("llama.cpp-0.3.38-model-pool-l2-2048-v1", self.digest, self.dim, self.revision)
        return hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()

    def client_options(self) -> dict[str, Any]:
        return {
            "backend": self.backend, "base_url": self.base_url, "model": self.model,
            **({"digest": self.digest} if self.digest else {}),
            "dim": self.dim, "timeout": self.timeout, "api_key": self.api_key,
        }


def _local(name: str, model: str, dim: int, timeout: float, revision: str = "") -> EmbeddingProfile:
    from styx.local_embedding import DEFAULT_MODEL, DEFAULT_SHA256, model_digest
    if not isinstance(model, str) or type(dim) is not int or dim != VECTOR_DIM or not isinstance(revision, str):
        raise EmbeddingMigrationError("Local profiles require a GGUF model and 768 dimensions")
    try:
        digest = DEFAULT_SHA256 if model == DEFAULT_MODEL else model_digest(model)
    except ValueError as exc:
        raise EmbeddingMigrationError(str(exc)) from exc
    return EmbeddingProfile(name, "local", "", model, dim, timeout, revision, digest=digest)


def embedding_profile(config: StyxConfig, name: str = "default") -> EmbeddingProfile:
    if name == "default":
        if config.embedding_backend == "local":
            return _local(name, config.embedding_model, config.embedding_dim, config.embedding_timeout_s)
        return EmbeddingProfile(
            name=name, backend=config.embedding_backend,
            base_url=config.embedding_url or config.ollama_url,
            model=config.embedding_model, dim=config.embedding_dim,
            timeout=config.embedding_timeout_s, api_key=config.embedding_api_key,
        )
    value = config.embedding_profiles.get(name)
    if not isinstance(value, dict):
        raise EmbeddingMigrationError(f"Embedding profile {name!r} is missing from STYX_EMBEDDING_PROFILES")
    backend = value.get("backend")
    url, model = value.get("url"), value.get("model")
    dim = value.get("dim", VECTOR_DIM)
    revision = value.get("revision", "")
    if backend == "local":
        return _local(name, model, dim, config.embedding_timeout_s, revision)
    api_key_env = value.get("api_key_env")
    if (
        backend not in ("ollama", "openai")
        or not isinstance(url, str) or not url
        or not isinstance(model, str) or not model
        or type(dim) is not int or dim != VECTOR_DIM
        or not isinstance(revision, str)
        or (api_key_env is not None and not isinstance(api_key_env, str))
    ):
        raise EmbeddingMigrationError(f"Embedding profile {name!r} has invalid settings (expected dimension {VECTOR_DIM})")
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if api_key_env and not api_key:
        raise EmbeddingMigrationError(f"Embedding profile {name!r} needs its configured API key environment variable")
    return EmbeddingProfile(name, backend, url, model, dim, config.embedding_timeout_s, revision, api_key)


def lock_embedding_runtime(conn: psycopg.Connection) -> None:
    """Acquire a session-level shared lock, released when the connection closes."""
    with conn.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock_shared(%s)", (EMBEDDING_RUNTIME_LOCK,))
        if not cur.fetchone()[0]:
            raise EmbeddingMigrationError("Embedding activation is in progress")


def _bound_profile(config: StyxConfig, profile_name: str, fingerprint: str) -> EmbeddingProfile:
    profile = embedding_profile(config, profile_name)
    if fingerprint != profile.fingerprint:
        raise EmbeddingMigrationError(f"The settings for active embedding profile {profile_name!r} have changed; stage a new profile")
    return profile


def active_profile(
    conn: psycopg.Connection, config: StyxConfig, agent_id: str, *, bind: bool = True,
) -> EmbeddingProfile:
    with conn.cursor() as cur:
        cur.execute("SELECT profile,fingerprint FROM embedding_active_profiles WHERE agent_id=%s", (agent_id,))
        bound = cur.fetchone()
        if bound:
            return _bound_profile(config, *bound)
        profile = embedding_profile(config)
        if bind and profile.backend == "local":
            _bind_local(cur, profile, agent_id)
        return profile


def _bind_local(cur: psycopg.Cursor, profile: EmbeddingProfile, agent_id: str) -> None:
    # Before embedding profiles existed, non-null vectors had no model identity.
    cur.execute(
        "SELECT 1 FROM embedding_migration_sources WHERE agent_id=%s AND embedding IS NOT NULL LIMIT 1",
        (agent_id,),
    )
    if cur.fetchone():
        raise EmbeddingMigrationError(
            "Unbound vectors exist. Restore the previous backend and run embedding-migration first"
        )
    cur.execute(
        "INSERT INTO embedding_active_profiles VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
        (agent_id, profile.name, profile.fingerprint),
    )
    if not cur.rowcount:
        cur.execute("SELECT fingerprint FROM embedding_active_profiles WHERE agent_id=%s", (agent_id,))
        if cur.fetchone() != (profile.fingerprint,):
            raise EmbeddingMigrationError("Concurrent change of embedding profile; retry")


def active_profile_overrides(
    conn: psycopg.Connection, config: StyxConfig, *, bind: bool = True,
) -> dict[str, EmbeddingProfile]:
    """Resolve bindings once while the runtime holds the shared cutover lock."""
    with conn.cursor() as cur:
        cur.execute("SELECT agent_id,profile,fingerprint FROM embedding_active_profiles")
        rows = cur.fetchall()
        if bind and config.embedding_backend == "local":
            profile = embedding_profile(config)
            cur.execute(
                "SELECT DISTINCT s.agent_id FROM embedding_migration_sources s "
                "WHERE NOT EXISTS (SELECT 1 FROM embedding_active_profiles a WHERE a.agent_id=s.agent_id)"
            )
            for (agent,) in cur.fetchall():
                _bind_local(cur, profile, agent)
    profiles = {agent: _bound_profile(config, name, fingerprint) for agent, name, fingerprint in rows}
    return {agent: profile for agent, profile in profiles.items() if profile.name != "default"}
