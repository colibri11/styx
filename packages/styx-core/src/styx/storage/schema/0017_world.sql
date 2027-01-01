-- A world object is local to one observer. Names are lookup hints, never
-- global identities. Evidence stays in the existing causal ledger.
CREATE TABLE world_objects (
    agent_id text NOT NULL,
    id uuid NOT NULL DEFAULT gen_random_uuid(),
    label text NOT NULL CHECK (length(label) BETWEEN 1 AND 96),
    kind text NOT NULL CHECK (kind IN ('person','agent','organization','system','project',
                                       'place','group','idea','other','self','user','notes')),
    names text[] NOT NULL,
    merged_into uuid,
    PRIMARY KEY (agent_id,id),
    CHECK (merged_into IS DISTINCT FROM id),
    FOREIGN KEY (agent_id,merged_into) REFERENCES world_objects(agent_id,id)
);
CREATE INDEX world_names_idx ON world_objects USING gin(names) WHERE merged_into IS NULL;
CREATE UNIQUE INDEX world_singletons ON world_objects(agent_id,kind)
    WHERE kind IN ('self','user','notes');

CREATE TABLE world_evidence (
    agent_id text NOT NULL,
    object_id uuid NOT NULL,
    memory_id uuid NOT NULL,
    aspect text NOT NULL CHECK (aspect IN ('fact','experience','attitude','expectation','intention',
                                           'obligation','conflict','affect','ability','limitation','change')),
    origin text NOT NULL CHECK (origin IN ('observed','reported','inferred','unknown')),
    PRIMARY KEY (agent_id,object_id,memory_id),
    FOREIGN KEY (agent_id,object_id) REFERENCES world_objects(agent_id,id),
    FOREIGN KEY (memory_id,agent_id) REFERENCES memories(id,agent_id) ON DELETE CASCADE
);
CREATE INDEX world_source_idx ON world_evidence(agent_id,memory_id);

-- Mark even a trace without recognizable names as visited. A sequence cursor
-- alone could skip a concurrently committed trace with an earlier sequence.
CREATE TABLE world_indexed (
    agent_id text NOT NULL,
    memory_id uuid NOT NULL,
    PRIMARY KEY (agent_id,memory_id),
    FOREIGN KEY (memory_id,agent_id) REFERENCES memories(id,agent_id) ON DELETE CASCADE
);
CREATE TABLE world_revisions (
    revision bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    agent_id text NOT NULL,
    operation text NOT NULL CHECK (operation IN ('merge','split')),
    source_id uuid NOT NULL,
    target_id uuid NOT NULL,
    moved uuid[] NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (agent_id,source_id) REFERENCES world_objects(agent_id,id),
    FOREIGN KEY (agent_id,target_id) REFERENCES world_objects(agent_id,id)
);
-- A profile is imported explicitly by its owner. Imported text never enters
-- the validated subjective line and cannot serve as a reducer trace.
CREATE TABLE world_profile (
    agent_id text NOT NULL,
    filename text NOT NULL CHECK (filename IN ('SOUL.md','MEMORY.md','USER.md')),
    content text NOT NULL,
    imported_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (agent_id,filename)
);
CREATE TABLE world_profile_notes (
    agent_id text NOT NULL,
    filename text NOT NULL,
    ordinal integer NOT NULL,
    object_id uuid NOT NULL,
    content text NOT NULL,
    PRIMARY KEY (agent_id,filename,ordinal,object_id),
    FOREIGN KEY (agent_id,object_id) REFERENCES world_objects(agent_id,id),
    FOREIGN KEY (agent_id,filename) REFERENCES world_profile(agent_id,filename) ON DELETE CASCADE
);
CREATE INDEX world_profile_object_idx ON world_profile_notes(agent_id,object_id);
ALTER TABLE cognitive_snapshots ADD COLUMN world_focus uuid[];
