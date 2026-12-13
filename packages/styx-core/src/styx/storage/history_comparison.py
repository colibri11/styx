"""Read-only comparison of two copies. No identity, recognition or merge semantics."""

from dataclasses import dataclass

import psycopg


@dataclass(frozen=True)
class History:
    agent_id: str
    events: frozenset[tuple[str, str, str]]
    graph_root: str | None


def read_history(conn: psycopg.Connection, agent_id: str) -> History:
    """One MVCC snapshot. Include even acts that produced no change in graph root."""
    with conn.cursor(row_factory=psycopg.rows.tuple_row) as cur:
        cur.execute(
            "WITH events AS ("
            "SELECT 'act' AS kind, a.id::text AS event_id, "
            "jsonb_build_array(a.host_key,a.status,a.declared_parent_key,a.execution_provenance_hash,"
            "a.channel_input,a.channel_output,a.metadata->>'_styx_commit_request_sha256')::text AS payload "
            "FROM cognitive_acts a WHERE a.agent_id=%s "
            "UNION ALL SELECT 'outcome',act_id::text,"
            "jsonb_build_array(reducer_version,input_hash,status,result_hash)::text "
            "FROM cognitive_act_reductions WHERE agent_id=%s "
            "AND status IN ('applied','no_residue','terminal_failure') "
            "UNION ALL SELECT 'operation',id::text,request_hash FROM causal_operations WHERE agent_id=%s"
            ") SELECT kind,event_id,encode(sha256(convert_to(payload,'UTF8')),'hex'),causal_root_hash "
            "FROM (SELECT (SELECT causal_root_hash FROM line_state WHERE agent_id=%s) AS causal_root_hash) l "
            "LEFT JOIN events ON true",
            (agent_id, agent_id, agent_id, agent_id),
        )
        rows = cur.fetchall()
    return History(agent_id, frozenset((k, i, h) for k, i, h, _ in rows if i), rows[0][3])


def compare_histories(left: History, right: History) -> str:
    if left.agent_id != right.agent_id or not left.events.intersection(right.events):
        return "no_common_evidence"
    if left.events == right.events:
        return "same_recorded_history" if left.graph_root == right.graph_root else "graph_mismatch"
    if left.events < right.events or right.events < left.events:
        return "one_sided_extension"
    return "diverged"
