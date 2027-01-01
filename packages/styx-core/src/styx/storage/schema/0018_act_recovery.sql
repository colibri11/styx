-- Only the explicit operator command writes this ledger. Do not copy prompts,
-- session identifiers, task payloads or generated content into the audit.
CREATE TABLE IF NOT EXISTS act_recovery_audit (
    agent_id text NOT NULL,
    plan_hash text NOT NULL CHECK (plan_hash ~ '^[a-f0-9]{64}$'),
    act_id uuid NOT NULL,
    reduction_id uuid NOT NULL,
    prior_outcome_version integer NOT NULL,
    prior_outcome jsonb NOT NULL CHECK (prior_outcome->>'status' = 'terminal_failure'),
    new_task_id uuid NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (agent_id, plan_hash),
    UNIQUE (reduction_id, prior_outcome_version)
);

CREATE INDEX IF NOT EXISTS cognitive_acts_agent_session_idx ON cognitive_acts(agent_id,session_id);
CREATE INDEX IF NOT EXISTS cognitive_acts_parent_act_idx ON cognitive_acts(agent_id,parent_act_id);
CREATE INDEX IF NOT EXISTS cognitive_consequences_ack_act_idx
    ON cognitive_consequences(agent_id,acknowledged_by_act_id);
CREATE INDEX IF NOT EXISTS cognitive_consequences_action_act_idx
    ON cognitive_consequences(agent_id,action_act_id);
CREATE INDEX IF NOT EXISTS memories_recovery_act_idx
    ON memories(agent_id,cognitive_act_id) WHERE cognitive_act_id IS NOT NULL;
