from datetime import datetime, timedelta, timezone

import psycopg
import pytest
from psycopg.pq import TransactionStatus

from styx.config import StyxConfig
from styx.commands.rename_agent import run_rename_agent
from styx.embedding import EmbeddingError, EmbeddingUnavailable
from styx.embedding_activity import InferenceActivity
from styx.embedding_profiles import EmbeddingMigrationError, active_profile, lock_embedding_runtime
from styx.providers import memory as memory_provider
from styx.storage import embedding_migrations as migration
from styx.storage.queries import AgentScopedQueries, _vector_literal


DEFAULT_VECTOR = [1.0] + [0.0] * 767
NEW_VECTOR = [0.0, 1.0] + [0.0] * 766


def _config(dsn):
    return StyxConfig(database_url=dsn, embedding_profiles={
        "next": {"backend": "openai", "url": "http://vectors.test/v1", "model": "new"},
    })


def _memory(conn, agent, text, timestamp):
    return conn.execute(
        "INSERT INTO memories (agent_id,role,content,embedding,created_at) VALUES (%s,'user',%s,%s,%s) RETURNING id",
        (agent, text, _vector_literal(DEFAULT_VECTOR), timestamp),
    ).fetchone()[0]


def test_fresh_first_migration_keeps_active_vectors_until_cutover(migrated_db, monkeypatch):
    config = _config(migrated_db)
    now = datetime.now(timezone.utc)
    calls = []
    with psycopg.connect(migrated_db, autocommit=True) as conn:
        older = _memory(conn, "agent-a", "older memory", now - timedelta(days=5))
        latest = _memory(conn, "agent-a", "latest memory", now)
        neighbor = _memory(conn, "agent-b", "another agent", now)
        archive = AgentScopedQueries(conn, "agent-a")
        document_id = archive.insert_document(source="test", char_count=12)
        archive.insert_chunks_batch(document_id, [(0, "recent chunk", DEFAULT_VECTOR, 0, 12)])
        conn.execute("UPDATE chunks SET created_at=%s WHERE document_id=%s", (now - timedelta(days=1), document_id))

        class FakeEmbedder:
            def embed(self, text):
                assert conn.info.transaction_status == TransactionStatus.IDLE
                calls.append(text)
                if text == "latest memory":
                    with psycopg.connect(migrated_db) as editor:
                        editor.execute("UPDATE memories SET content='edited latest' WHERE id=%s", (latest,))
                return NEW_VECTOR

        monkeypatch.setattr(migration, "make_embedding_client", lambda **_: FakeEmbedder())
        migration.start(conn, config, "agent-a", "next")
        assert migration.status(conn, "agent-a")["pending"] == 3
        with pytest.raises(EmbeddingMigrationError, match="incomplete"):
            migration.activate(conn, config, "agent-a")
        migration.set_paused(conn, "agent-a", True)
        assert not migration.backfill_one(conn, config)
        migration.set_paused(conn, "agent-a", False)
        assert migration.backfill_one(conn, config)
        assert calls == ["latest memory"]

        # The edit during inference invalidates the result and queues the new text.
        assert migration.status(conn, "agent-a")["candidate_vectors"] == 0
        while migration.backfill_one(conn, config):
            pass
        assert calls == ["latest memory", "edited latest", "recent chunk", "older memory"]
        assert migration.status(conn, "agent-a")["pending"] == 0
        assert active_profile(conn, config, "agent-a").name == "default"
        assert conn.execute(
            "SELECT embedding::text::jsonb FROM memories WHERE id=%s", (latest,),
        ).fetchone()[0] == DEFAULT_VECTOR

        with psycopg.connect(migrated_db, autocommit=True) as live:
            lock_embedding_runtime(live)
            with pytest.raises(EmbeddingMigrationError, match="Stop Styx daemon"):
                migration.activate(conn, config, "agent-a")
        migration.activate(conn, config, "agent-a")
        assert active_profile(conn, config, "agent-a").name == "next"
        assert active_profile(conn, config, "agent-b").name == "default"
        assert conn.execute(
            "SELECT embedding::text::jsonb FROM memories WHERE id=%s", (older,),
        ).fetchone()[0] == NEW_VECTOR
        assert conn.execute(
            "SELECT embedding::text::jsonb FROM memories WHERE id=%s", (neighbor,),
        ).fetchone()[0] == DEFAULT_VECTOR
        assert conn.execute(
            "SELECT embedding::text::jsonb FROM chunks WHERE document_id=%s", (document_id,),
        ).fetchone()[0] == NEW_VECTOR

        clients = []
        monkeypatch.setattr(memory_provider, "load_config", lambda _: config)
        def make_serving_client(**options):
            clients.append(options["model"])
            return FakeEmbedder()
        monkeypatch.setattr(memory_provider, "make_embedding_client", make_serving_client)
        core = memory_provider.StyxMemoryCore("agent-a")
        core.initialize(session_id="")
        try:
            assert clients == ["new"]
        finally:
            core.shutdown()

        migration.start(conn, config, "agent-a", "default")
        assert migration.status(conn, "agent-a")["pending"] == 0
        migration.activate(conn, config, "agent-a")
        assert active_profile(conn, config, "agent-a").name == "default"
        assert conn.execute(
            "SELECT embedding::text::jsonb FROM memories WHERE id=%s", (latest,),
        ).fetchone()[0] == DEFAULT_VECTOR


def test_failed_newest_item_backs_off_and_other_items_progress(migrated_db, monkeypatch):
    config = _config(migrated_db)
    now = datetime.now(timezone.utc)
    with psycopg.connect(migrated_db, autocommit=True) as conn:
        _memory(conn, "agent", "older", now - timedelta(days=1))
        broken = _memory(conn, "agent", "retry me", now)

        class FakeEmbedder:
            def embed(self, text):
                if text == "retry me":
                    raise EmbeddingError("temporary failure")
                return NEW_VECTOR

        monkeypatch.setattr(migration, "make_embedding_client", lambda **_: FakeEmbedder())
        migration.start(conn, config, "agent", "next")
        assert migration.backfill_one(conn, config)
        assert migration.status(conn, "agent")["retrying"] == 1
        assert migration.backfill_one(conn, config)
        assert migration.status(conn, "agent")["pending"] == 1
        conn.execute("UPDATE memories SET content='fixed' WHERE id=%s", (broken,))
        assert migration.backfill_one(conn, config)
        assert migration.status(conn, "agent")["pending"] == 0


def test_temporary_capacity_error_pauses_target_backend(migrated_db, monkeypatch):
    config = _config(migrated_db)
    calls = []
    with psycopg.connect(migrated_db, autocommit=True) as conn:
        now = datetime.now(timezone.utc)
        _memory(conn, "agent", "older", now - timedelta(days=1))
        _memory(conn, "agent", "newer", now)

        class BusyEmbedder:
            def embed(self, text):
                calls.append(text)
                raise EmbeddingUnavailable("HTTP 429")

        monkeypatch.setattr(migration, "make_embedding_client", lambda **_: BusyEmbedder())
        migration.start(conn, config, "agent", "next")
        assert migration.backfill_one(conn, config)
        assert migration.status(conn, "agent")["backend_cooldown"] is True
        assert not migration.backfill_one(conn, config)
        assert calls == ["newer"]


def test_backfill_yields_to_foreground_and_host_load(monkeypatch):
    from styx import embedding_activity

    now = [0.0]
    host_load = [1.0]
    monkeypatch.setattr(embedding_activity, "monotonic", lambda: now[0])
    monkeypatch.setattr(embedding_activity.os, "getloadavg", lambda: (host_load[0], 0, 0))
    monkeypatch.setattr(embedding_activity.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    activity = InferenceActivity()
    assert not activity.allows_backfill(0.65)
    now[0] = 3.0
    assert activity.allows_backfill(0.65)
    with activity.foreground():
        assert not activity.allows_backfill(0.65)
    assert not activity.allows_backfill(0.65)
    now[0] = 6.0
    host_load[0] = 2.0
    assert not activity.allows_backfill(0.65)


def test_agent_rename_keeps_pending_backfill_in_its_scope(migrated_db):
    config = _config(migrated_db)
    with psycopg.connect(migrated_db, autocommit=True) as conn:
        _memory(conn, "before", "text", datetime.now(timezone.utc))
        migration.start(conn, config, "before", "next")
        with conn.transaction():
            run_rename_agent(conn=conn, old="before", new="after")
        assert migration.status(conn, "before")["target_profile"] is None
        assert migration.status(conn, "after")["target_profile"] == "next"
        assert migration.status(conn, "after")["pending"] == 1
