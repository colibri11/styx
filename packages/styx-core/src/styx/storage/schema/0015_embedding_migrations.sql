-- Existing readers use the active vectors in memories and chunks. A backfill
-- never writes those columns until its entire agent corpus is ready to switch.
CREATE TABLE embedding_active_profiles (
    agent_id text PRIMARY KEY,
    profile text NOT NULL,
    fingerprint text NOT NULL
);

CREATE TABLE embedding_migrations (
    agent_id text PRIMARY KEY,
    target_profile text NOT NULL,
    target_fingerprint text NOT NULL,
    paused boolean NOT NULL DEFAULT false,
    cooldown_until timestamptz NOT NULL DEFAULT '-infinity',
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE embedding_migration_queue (
    agent_id text NOT NULL REFERENCES embedding_migrations(agent_id)
        ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED,
    kind text NOT NULL CHECK (kind IN ('memory', 'chunk')),
    source_id uuid NOT NULL,
    priority integer NOT NULL,
    source_created_at timestamptz NOT NULL,
    failures integer NOT NULL DEFAULT 0,
    retry_at timestamptz NOT NULL DEFAULT '-infinity',
    PRIMARY KEY (agent_id, kind, source_id)
);
CREATE INDEX embedding_migration_queue_priority
    ON embedding_migration_queue (priority DESC, source_created_at DESC, kind, source_id);
CREATE INDEX embedding_migration_queue_source ON embedding_migration_queue (kind, source_id);

CREATE TABLE embedding_shadow_vectors (
    agent_id text NOT NULL,
    fingerprint text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('memory', 'chunk')),
    source_id uuid NOT NULL,
    content_hash text NOT NULL,
    embedding vector(768) NOT NULL,
    PRIMARY KEY (agent_id, fingerprint, kind, source_id)
);
CREATE INDEX embedding_shadow_vectors_source ON embedding_shadow_vectors (kind, source_id);

CREATE VIEW embedding_migration_sources AS
SELECT m.agent_id, 'memory'::text AS kind, m.id AS source_id, m.content,
       m.embedding, m.created_at,
       CASE WHEN m.line_eligible AND m.line_status='active' AND m.superseded_by IS NULL
            THEN 1 ELSE 0 END AS priority
FROM memories m
UNION ALL
SELECT d.agent_id, 'chunk'::text, c.id, c.content, c.embedding, c.created_at, 0
FROM chunks c JOIN documents d ON d.id=c.document_id;

CREATE FUNCTION styx_queue_embedding_source(
    source_agent text, source_kind text, source uuid, source_content text,
    priority_value integer, created timestamptz
) RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF source_content = '' THEN
        DELETE FROM embedding_migration_queue WHERE kind=source_kind AND source_id=source;
        RETURN;
    END IF;
    INSERT INTO embedding_migration_queue (agent_id, kind, source_id, priority, source_created_at)
    SELECT agent_id, source_kind, source, priority_value, created
    FROM embedding_migrations WHERE agent_id=source_agent
    ON CONFLICT (agent_id, kind, source_id) DO UPDATE
    SET priority=EXCLUDED.priority, source_created_at=EXCLUDED.source_created_at,
        failures=0, retry_at='-infinity';
END;
$$;

CREATE FUNCTION styx_track_embedding_source() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    source_kind text := TG_ARGV[0];
    owner_id text;
    priority_value integer := 0;
BEGIN
    IF TG_OP = 'DELETE' THEN
        DELETE FROM embedding_migration_queue WHERE kind=source_kind AND source_id=OLD.id;
        DELETE FROM embedding_shadow_vectors WHERE kind=source_kind AND source_id=OLD.id;
        RETURN OLD;
    END IF;
    IF source_kind = 'memory' THEN
        owner_id := NEW.agent_id;
        priority_value := CASE WHEN NEW.line_eligible AND NEW.line_status='active' AND NEW.superseded_by IS NULL
                               THEN 1 ELSE 0 END;
    ELSE
        SELECT agent_id INTO owner_id FROM documents WHERE id=NEW.document_id;
    END IF;
    IF TG_OP = 'UPDATE' THEN
        IF OLD.content IS DISTINCT FROM NEW.content THEN
            DELETE FROM embedding_shadow_vectors WHERE kind=source_kind AND source_id=NEW.id;
        ELSE
            UPDATE embedding_migration_queue SET priority=priority_value
                WHERE agent_id=owner_id AND kind=source_kind AND source_id=NEW.id;
            RETURN NEW;
        END IF;
    END IF;
    PERFORM styx_queue_embedding_source(owner_id, source_kind, NEW.id, NEW.content,
                                        priority_value, NEW.created_at);
    RETURN NEW;
END;
$$;

CREATE TRIGGER memories_track_embedding_migration
AFTER INSERT OR DELETE OR UPDATE OF content, line_eligible, line_status, superseded_by ON memories
FOR EACH ROW EXECUTE FUNCTION styx_track_embedding_source('memory');

CREATE TRIGGER chunks_track_embedding_migration
AFTER INSERT OR DELETE OR UPDATE OF content ON chunks
FOR EACH ROW EXECUTE FUNCTION styx_track_embedding_source('chunk');
