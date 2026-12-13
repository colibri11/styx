-- A predecessor frontier spans the retained DAG, not one reducer result.
-- Match line_state and memories bounds introduced in 0012 without changing
-- stored coordinates or the four-residue limit for an individual act.
ALTER TABLE cognitive_act_reductions
    DROP CONSTRAINT cognitive_act_reductions_counts_check;
ALTER TABLE cognitive_act_reductions
    ADD CONSTRAINT cognitive_act_reductions_counts_check CHECK (
        attempt_count >= 0 AND residue_count BETWEEN 0 AND 4
        AND (output_line_version IS NULL OR output_line_version >= 0)
        AND jsonb_typeof(predecessor_frontier) = 'array'
        AND jsonb_array_length(predecessor_frontier) BETWEEN 0 AND 64
    );
