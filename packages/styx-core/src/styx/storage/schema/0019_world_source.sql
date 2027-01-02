-- Explicit speaker of a report, distinct from an object mentioned in it.
-- Old evidence retains its original meaning. No inference from names.
ALTER TABLE world_evidence DROP CONSTRAINT world_evidence_aspect_check;
ALTER TABLE world_evidence ADD CONSTRAINT world_evidence_aspect_check CHECK (
    aspect IN ('fact','experience','attitude','expectation','intention','obligation',
               'conflict','affect','ability','limitation','change','source')
);
