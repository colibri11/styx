"""Resumable, per-agent cutover without a host, daemon or source inference server."""
import json

import psycopg

from styx.config import StyxConfig
from styx.embedding import EmbeddingError
from styx.embedding_profiles import (
    EMBEDDING_RUNTIME_LOCK,
    EmbeddingMigrationError,
    active_profile,
    embedding_profile,
)
from styx.local_embedding import check_local
from styx.storage import embedding_migrations as migration


def run(config: StyxConfig, target: str, agent_id: str | None) -> None:
    if agent_id is not None and not agent_id.strip():
        raise EmbeddingMigrationError("Provide a non-empty agent ID")
    profile = embedding_profile(config, target)
    if profile.backend != "local" or target == "default":
        raise EmbeddingMigrationError("Use a named local target and keep the previous default until cutover")
    try:
        check_local(profile.model, profile.digest)
    except EmbeddingError as exc:
        raise EmbeddingMigrationError(f"Local model preflight failed: {exc}") from exc

    # Keep the exclusive lock on this session across short queue transactions.
    # Closing it on any exit (including Ctrl-C) releases the lock.
    with psycopg.connect(config.database_url, autocommit=True) as conn:
        if not conn.execute("SELECT pg_try_advisory_lock(%s)", (EMBEDDING_RUNTIME_LOCK,)).fetchone()[0]:
            raise EmbeddingMigrationError("Stop Styx daemon and workers before offline migration")
        agents = [agent_id] if agent_id is not None else [row[0] for row in conn.execute(
            "SELECT agent_id FROM embedding_migration_sources UNION "
            "SELECT agent_id FROM embedding_active_profiles ORDER BY agent_id"
        )]
        if not agents:
            print("No embedding sources")
        for owner in agents:
            state = migration.status(conn, owner)
            if state.get("target_profile") not in (None, target) or state.get("paused"):
                raise EmbeddingMigrationError(f"{owner}: conflicting or paused job, check embedding-migration status")
            if active_profile(conn, config, owner).fingerprint == profile.fingerprint:
                print(json.dumps({"agent_id": owner, "already_active": True}), flush=True)
                continue
            migration.start(conn, config, owner, target)
            count = 0
            while migration.backfill_one(conn, config, agent_id=owner):
                count += 1
                if count % 100 == 0:
                    print(json.dumps({"agent_id": owner, "processed": count}), flush=True)
            state = migration.status(conn, owner)
            if state["pending"]:
                raise EmbeddingMigrationError(
                    f"{owner}: pending={state['pending']}, retrying={state['retrying']}. "
                    "Check the model and retry after cooldown. Active vectors preserved."
                )
            migration.activate(conn, config, owner)
            print(json.dumps({"agent_id": owner, "active_profile": target, "processed": count}), flush=True)
