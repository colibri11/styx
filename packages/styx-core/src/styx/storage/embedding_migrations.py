"""Durable, newest-first embedding backfill with an atomic per-agent cutover."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import psycopg
from psycopg.rows import dict_row

from styx.config import StyxConfig
from styx.embedding import EmbeddingError, EmbeddingUnavailable, make_embedding_client
from styx.embedding_profiles import (
    EMBEDDING_RUNTIME_LOCK,
    VECTOR_DIM,
    EmbeddingMigrationError,
    active_profile,
    embedding_profile,
)
from styx.storage.queries import _vector_literal

log = logging.getLogger(__name__)
BACKFILL_LOCK = 8294362058217016
SOURCE_HASH = "encode(sha256(convert_to(s.content, 'UTF8')), 'hex')"


def _lock(conn: psycopg.Connection, key: int, message: str) -> None:
    if not conn.execute("SELECT pg_try_advisory_xact_lock(%s)", (key,)).fetchone()[0]:
        raise EmbeddingMigrationError(message)


def start(conn: psycopg.Connection, config: StyxConfig, agent_id: str, target_name: str) -> None:
    """Create or refresh the same job. Existing candidate vectors are reusable."""
    target = embedding_profile(config, target_name)
    with conn.transaction():
        _lock(conn, BACKFILL_LOCK, "A backfill request is in progress; retry shortly")
        current = active_profile(conn, config, agent_id)
        if current.dim != VECTOR_DIM or target.dim != VECTOR_DIM:
            raise EmbeddingMigrationError(f"This database requires {VECTOR_DIM}-dimensional embeddings")
        if current.fingerprint == target.fingerprint:
            raise EmbeddingMigrationError("The selected embedding profile is already active")
        conn.execute(
            "INSERT INTO embedding_active_profiles VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
            (agent_id, current.name, current.fingerprint),
        )
        conn.execute(
            "INSERT INTO embedding_migrations (agent_id,target_profile,target_fingerprint) "
            "VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
            (agent_id, target.name, target.fingerprint),
        )
        job = conn.execute(
            "SELECT target_profile,target_fingerprint FROM embedding_migrations WHERE agent_id=%s",
            (agent_id,),
        ).fetchone()
        if job != (target.name, target.fingerprint):
            raise EmbeddingMigrationError("A different target is scheduled; cancel that job first")

        # One metadata pass on creation/refresh. In normal operation source
        # changes enqueue individual rows via triggers, with no repeated scans.
        conn.execute(
            "INSERT INTO embedding_migration_queue (agent_id,kind,source_id,priority,source_created_at) "
            "SELECT agent_id,kind,source_id,priority,created_at FROM embedding_migration_sources s "
            "WHERE s.agent_id=%s AND s.content<>'' AND NOT EXISTS ("
            " SELECT 1 FROM embedding_shadow_vectors v WHERE v.agent_id=s.agent_id "
            " AND v.fingerprint=%s AND v.kind=s.kind AND v.source_id=s.source_id "
            f" AND v.content_hash={SOURCE_HASH}) ON CONFLICT DO NOTHING",
            (agent_id, target.fingerprint),
        )


def set_paused(conn: psycopg.Connection, agent_id: str, paused: bool) -> None:
    with conn.transaction():
        changed = conn.execute(
            "UPDATE embedding_migrations SET paused=%s WHERE agent_id=%s", (paused, agent_id),
        )
        if changed.rowcount == 0:
            raise EmbeddingMigrationError("No backfill is scheduled for this agent")


def cancel(conn: psycopg.Connection, agent_id: str) -> None:
    """Remove scheduled work and keep computed vectors for a future retry."""
    with conn.transaction():
        _lock(conn, BACKFILL_LOCK, "A backfill request is in progress; retry shortly")
        conn.execute("DELETE FROM embedding_migrations WHERE agent_id=%s", (agent_id,))


def status(conn: psycopg.Connection, agent_id: str) -> dict[str, Any]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT a.profile AS active_profile, j.target_profile, j.paused, "
            " j.cooldown_until > clock_timestamp() AS backend_cooldown, "
            " (SELECT count(*) FROM embedding_migration_queue q WHERE q.agent_id=a.agent_id) AS pending, "
            " (SELECT count(*) FROM embedding_migration_queue q WHERE q.agent_id=a.agent_id "
            " AND q.failures>0) AS retrying, "
            " (SELECT count(*) FROM embedding_shadow_vectors v WHERE v.agent_id=a.agent_id "
            " AND v.fingerprint=j.target_fingerprint) AS candidate_vectors "
            "FROM embedding_active_profiles a LEFT JOIN embedding_migrations j USING (agent_id) "
            "WHERE a.agent_id=%s",
            (agent_id,),
        )
        return cur.fetchone() or {"active_profile": "default", "target_profile": None}


def _source(conn: psycopg.Connection, item: dict, *, lock: bool = False) -> str | None:
    if item["kind"] == "memory":
        sql = "SELECT content FROM memories WHERE agent_id=%s AND id=%s"
    else:
        sql = ("SELECT c.content FROM chunks c JOIN documents d ON d.id=c.document_id "
               "WHERE d.agent_id=%s AND c.id=%s")
    if lock:
        sql += " FOR NO KEY UPDATE"
    row = conn.execute(sql, (item["agent_id"], item["source_id"])).fetchone()
    return row[0] if row else None


def _finish_item(conn: psycopg.Connection, item: dict, content: str | None,
                 vector: list[float] | None) -> None:
    key = (item["agent_id"], item["kind"], item["source_id"])
    with conn.transaction():
        # Keep the same source->queue lock order as the source triggers.
        if _source(conn, item, lock=True) != content:
            return  # A live edit queued the new text while inference was running.
        if content:
            if vector is None:
                conn.execute(
                    "UPDATE embedding_migration_queue SET failures=failures+1, "
                    "retry_at=clock_timestamp() + LEAST(300, (1 << LEAST(failures,6))*5)*interval '1 second' "
                    "WHERE agent_id=%s AND kind=%s AND source_id=%s", key,
                )
                return
            conn.execute(
                "INSERT INTO embedding_shadow_vectors VALUES (%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT (agent_id,fingerprint,kind,source_id) DO UPDATE "
                "SET content_hash=EXCLUDED.content_hash,embedding=EXCLUDED.embedding",
                (key[0], item["target_fingerprint"], *key[1:],
                 hashlib.sha256(content.encode()).hexdigest(), _vector_literal(vector)),
            )
        conn.execute("DELETE FROM embedding_migration_queue WHERE agent_id=%s AND kind=%s AND source_id=%s", key)


def backfill_one(conn: psycopg.Connection, config: StyxConfig, *, agent_id: str | None = None) -> bool:
    """Process at most one eligible item, holding no database transaction during inference."""
    with conn.transaction():
        got_lock = conn.execute("SELECT pg_try_advisory_lock(%s)", (BACKFILL_LOCK,)).fetchone()[0]
    if not got_lock:
        return False
    try:
        with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT q.agent_id,q.kind,q.source_id,j.target_profile,j.target_fingerprint "
                "FROM embedding_migration_queue q JOIN embedding_migrations j USING (agent_id) "
                "WHERE NOT j.paused AND j.cooldown_until<=clock_timestamp() AND q.retry_at<=clock_timestamp() "
                "AND (%s::text IS NULL OR q.agent_id=%s) "
                "ORDER BY q.priority DESC,q.source_created_at DESC,q.kind,q.source_id LIMIT 1",
                (agent_id, agent_id),
            )
            item = cur.fetchone()
            if item is None:
                return False
            content = _source(conn, item)

        vector = None
        if content:
            try:
                profile = embedding_profile(config, item["target_profile"])
                if profile.fingerprint != item["target_fingerprint"]:
                    raise EmbeddingMigrationError("The scheduled target embedding configuration has changed")
                vector = make_embedding_client(**profile.client_options()).embed(content)
            except (EmbeddingUnavailable, EmbeddingMigrationError, ValueError):
                with conn.transaction():
                    conn.execute(
                        "UPDATE embedding_migrations SET cooldown_until=clock_timestamp()+interval '15 seconds' "
                        "WHERE target_fingerprint=%s", (item["target_fingerprint"],),
                    )
                log.warning("Embedding backfill paused briefly because the target backend is unavailable")
            except EmbeddingError:
                log.warning("Embedding backfill deferred for %s %s", item["kind"], item["source_id"])
        _finish_item(conn, item, content, vector)
        return True
    finally:
        with conn.transaction():
            conn.execute("SELECT pg_advisory_unlock(%s)", (BACKFILL_LOCK,))


def activate(conn: psycopg.Connection, config: StyxConfig, agent_id: str) -> None:
    """Publish one complete embedding space and retain the old vectors for rollback."""
    with conn.transaction():
        _lock(conn, EMBEDDING_RUNTIME_LOCK, "Stop Styx daemon and embedding workers before activation")
        _lock(conn, BACKFILL_LOCK, "A backfill request is in progress; retry shortly")
        job = conn.execute(
            "SELECT target_profile,target_fingerprint FROM embedding_migrations WHERE agent_id=%s",
            (agent_id,),
        ).fetchone()
        if job is None:
            raise EmbeddingMigrationError("No backfill is scheduled for this agent")
        target = embedding_profile(config, job[0])
        if target.fingerprint != job[1]:
            raise EmbeddingMigrationError("The scheduled target embedding configuration has changed")
        current = active_profile(conn, config, agent_id)
        conn.execute("LOCK TABLE memories, documents, chunks IN SHARE ROW EXCLUSIVE MODE")
        missing = conn.execute(
            "SELECT count(*) FROM embedding_migration_sources s WHERE s.agent_id=%s AND s.content<>'' "
            "AND NOT EXISTS (SELECT 1 FROM embedding_shadow_vectors v WHERE v.agent_id=s.agent_id "
            "AND v.kind=s.kind AND v.source_id=s.source_id AND v.fingerprint=%s "
            f"AND v.content_hash={SOURCE_HASH})", (agent_id, target.fingerprint),
        ).fetchone()[0]
        if missing:
            raise EmbeddingMigrationError(f"Backfill incomplete: {missing} vectors missing or outdated; run start again to refresh the queue")

        conn.execute(
            "INSERT INTO embedding_shadow_vectors (agent_id,fingerprint,kind,source_id,content_hash,embedding) "
            f"SELECT s.agent_id,%s,s.kind,s.source_id,{SOURCE_HASH},s.embedding "
            "FROM embedding_migration_sources s WHERE s.agent_id=%s AND s.embedding IS NOT NULL "
            "ON CONFLICT (agent_id,fingerprint,kind,source_id) DO UPDATE "
            "SET content_hash=EXCLUDED.content_hash,embedding=EXCLUDED.embedding",
            (current.fingerprint, agent_id),
        )
        for table, kind, ownership in (
            ("memories", "memory", "target.agent_id=%s"),
            ("chunks", "chunk", "EXISTS (SELECT 1 FROM documents d WHERE d.id=target.document_id AND d.agent_id=%s)"),
        ):
            conn.execute(
                f"UPDATE {table} target SET embedding=v.embedding FROM embedding_shadow_vectors v "
                "WHERE v.agent_id=%s AND v.fingerprint=%s AND v.kind=%s AND v.source_id=target.id "
                "AND v.content_hash=encode(sha256(convert_to(target.content, 'UTF8')), 'hex') "
                f"AND target.embedding IS DISTINCT FROM v.embedding AND {ownership}",
                (agent_id, target.fingerprint, kind, agent_id),
            )
            conn.execute(
                f"UPDATE {table} target SET embedding=NULL "
                f"WHERE target.content='' AND target.embedding IS NOT NULL AND {ownership}",
                (agent_id,),
            )
        conn.execute(
            "UPDATE embedding_active_profiles SET profile=%s,fingerprint=%s WHERE agent_id=%s",
            (target.name, target.fingerprint, agent_id),
        )
        # Do not restore focus/salient or hot-tier embeddings from the previous space.
        conn.execute("UPDATE working_set SET payload=jsonb_set(payload,'{version}','0') WHERE agent_id=%s", (agent_id,))
        conn.execute("UPDATE line_state SET dirty=true WHERE agent_id=%s", (agent_id,))
        # These results carry vectors and may wait for a later sleep sweep.
        for table in ("reinterpret_applications", "memory_consolidation_applications"):
            conn.execute(
                f"UPDATE llm_tasks t SET status='pending',result=NULL,started_at=NULL,completed_at=NULL "
                f"FROM {table} a WHERE a.task_id=t.id AND a.agent_id=%s "
                "AND a.status='pending_sleep' AND t.status='done'",
                (agent_id,),
            )
        conn.execute("DELETE FROM embedding_migrations WHERE agent_id=%s", (agent_id,))
