"""Conservative classification and explicit, single-act recovery of failed reductions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from styx.storage import act_reduction as ledger
from styx.storage.cognition import lock_agent_line


def failures(conn: psycopg.Connection, agent_id: str, act_id: UUID | None = None) -> list[dict]:
    """No dates or success cutoffs. Require proof of an isolated, empty-root session.

    A new child (including one arriving by key before parent resolution) or
    an observation can change this verdict without changing line_version.
    """
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT r.id, r.act_id, r.input_hash, r.reducer_version, r.attempt_count,
                   r.outcome_version, r.task_id, r.updated_at, a.status AS act_status,
                   a.declared_parent_key, a.parent_act_id, a.input_snapshot_token,
                   a.metadata->>'platform' AS platform,
                   a.metadata#>>'{extra,projection_scope}' AS scope,
                   a.metadata#>>'{continuity_resolution,parent_source}' AS parent_source,
                   a.metadata#>>'{continuity_resolution,snapshot_source}' AS snapshot_source,
                   s.response_payload#>'{will_projection,causal_frontier}' AS snapshot_frontier,
                   a.session_id IS NOT NULL AND NOT EXISTS (
                       SELECT 1 FROM cognitive_acts x WHERE x.agent_id=r.agent_id
                       AND x.session_id=a.session_id AND x.id<>a.id
                   ) AS isolated_session,
                   (SELECT count(*) FROM cognitive_acts x WHERE x.agent_id=r.agent_id
                     AND (x.parent_act_id=a.id OR x.declared_parent_key=a.host_key)) AS children,
                   EXISTS (SELECT 1 FROM cognitive_consequences c WHERE c.agent_id=r.agent_id
                     AND (c.act_id=a.id OR c.acknowledged_by_act_id=a.id OR c.action_act_id=a.id
                          OR c.declared_action_host_key=a.host_key)) AS observations,
                   (r.output_line_version IS NOT NULL OR r.result_hash IS NOT NULL OR
                    r.causal_root_hash IS NOT NULL OR r.predecessor_frontier <> '[]'::jsonb OR
                    EXISTS (SELECT 1 FROM memories m WHERE m.agent_id=r.agent_id
                        AND m.cognitive_act_id=a.id AND (m.line_eligible OR m.memory_domain='subjective_trace'
                        OR m.line_provenance IN ('validated_act_residue','validated_transform'))) OR
                    EXISTS (SELECT 1 FROM cognitive_act_reductions z WHERE z.agent_id=r.agent_id
                        AND z.act_id=a.id AND z.id<>r.id)) AS partial,
                   t.status AS task_status,
                   t.task_type=%(kind)s AND t.payload->>'agent_id'=r.agent_id
                     AND t.payload->>'act_id'=a.id::text
                     AND t.payload->>'input_hash'=r.input_hash
                     AND t.payload->>'reducer_version'=r.reducer_version AS task_matches,
                   EXISTS (SELECT 1 FROM llm_tasks q WHERE q.task_type=%(kind)s
                     AND q.payload->>'agent_id'=r.agent_id AND q.payload->>'act_id'=a.id::text
                     AND q.status IN ('pending','running')) AS in_flight
            FROM cognitive_act_reductions r
            JOIN cognitive_acts a ON a.agent_id=r.agent_id AND a.id=r.act_id
            LEFT JOIN cognitive_snapshots s ON s.agent_id=a.agent_id
                 AND s.token=a.input_snapshot_token AND s.used_by_act_id=a.id
            LEFT JOIN llm_tasks t ON t.id=r.task_id
            WHERE r.agent_id=%(agent)s AND r.status='terminal_failure'
              AND (%(act)s::uuid IS NULL OR r.act_id=%(act)s)
            ORDER BY r.created_at, r.id
            """,
            {"agent": agent_id, "act": act_id, "kind": ledger.ACT_RESIDUE_TASK_TYPE},
        )
        return cur.fetchall()


def _unsafe(row: dict) -> str | None:
    if row["reducer_version"] != ledger.DEFAULT_REDUCER_VERSION or row["partial"]:
        return "unverified_outcome"
    if (
        row["act_status"] != "completed"
        or not row["task_matches"]
        or row["in_flight"]
        or row["task_status"] not in {"done", "failed"}
    ):
        return "unverified_task"
    if row["snapshot_source"] not in {"explicit", "session_inferred", "unknown"}:
        return "unverified_snapshot"
    if bool(row["input_snapshot_token"]) != (row["snapshot_source"] != "unknown"):
        return "unverified_snapshot"
    if row["parent_source"] not in {
        "explicit",
        "session_inferred",
        "transcript",
        "unknown",
        "transcript_root",
    }:
        return "unresolved_parent"
    if row["declared_parent_key"] is not None and row["parent_source"] in {
        "unknown",
        "transcript_root",
    }:
        return "unresolved_parent"
    if row["declared_parent_key"] is None:
        if row["parent_act_id"] or row["parent_source"] not in {"unknown", "transcript_root"}:
            return "unresolved_parent"
        if row["input_snapshot_token"] is not None:
            if not isinstance(row["snapshot_frontier"], list):
                return "missing_frontier"
        elif (
            row["parent_source"] != "transcript_root"
            and row["platform"] not in {"hermes", "openclaw"}
            and row["scope"] != "finalized_channel_output"
        ):
            # Replaying a legacy append today would silently change its parents.
            return "live_frontier"
    return None


def failure_scope(row: dict) -> str:
    if row["children"]:
        return "required"
    if (
        not _unsafe(row)
        and row["isolated_session"]
        and not row["observations"]
        and row["declared_parent_key"] is None
        and not row["snapshot_frontier"]
    ):
        return "historical"
    return "unresolved"


def failure_counts(conn, agent_id: str, total: int) -> dict[str, int]:
    counts = {
        "historical_failure_count": 0,
        "required_failure_count": 0,
        "unresolved_failure_count": 0,
    }
    if total:
        for row in failures(conn, agent_id):
            counts[f"{failure_scope(row)}_failure_count"] += 1
        # A missing act or an inconsistent read must never unblock a line.
        counts["unresolved_failure_count"] += abs(total - sum(counts.values()))
    return counts


def _preview(conn, agent_id, row, line):
    item = {
        "act_id": str(row["act_id"]),
        "scope": failure_scope(row),
        "dependent_acts": row["children"],
        "declared_parent": row["declared_parent_key"] is not None,
        "previous_attempts": row["attempt_count"],
        "model_tasks": 0,
    }
    blocked = _unsafe(row)
    if blocked:
        return {**item, "blocked": blocked}
    try:
        parents = ledger._declared_parent_frontier(
            conn,
            agent_id=agent_id,
            act_id=row["act_id"],
            reducer_version=row["reducer_version"],
            preview=True,
        )
        if parents is None:
            return {**item, "blocked": "live_frontier"}
        retained = ledger._retained_frontier(conn, agent_id, parents)
        evidence = ledger.load_act_reduction_input(conn, agent_id, row["act_id"])
        if not evidence or ledger.reduction_input_hash(evidence) != row["input_hash"]:
            return {**item, "blocked": "changed_input"}
    except ledger.ActReductionDependencyPending as exc:
        return {
            **item,
            "blocked": "parent_" + exc.reduction_status,
            "parent_act_id": str(exc.parent_act_id) if exc.parent_act_id else None,
        }
    except (ValueError, TypeError):
        return {**item, "blocked": "unverified_evidence"}

    # Bind the operator's approval to this exact failure, its dependents,
    # queue coordinate, retained parents and line. No user data in the report.
    encoded = json.dumps([agent_id, row, asdict(line), retained], default=str, sort_keys=True)
    return {
        **item,
        "model_tasks": 1,
        "retained_parents": len(retained),
        "plan": hashlib.sha256(encoded.encode()).hexdigest(),
    }


def preview(conn, agent_id: str, act_id: UUID | None = None) -> dict:
    line = ledger.load_causal_line_state(conn, agent_id)
    items = [_preview(conn, agent_id, row, line) for row in failures(conn, agent_id, act_id)]
    tasks = sum(x["model_tasks"] for x in items)
    return {
        "status": "preview",
        "acts": items,
        "model_tasks": tasks,
        "estimated_model_calls_before_retries": tasks,
        "worker_retries_possible": bool(tasks),
    }


def apply_plan(conn, agent_id: str, act_id: UUID, plan: str) -> dict:
    """One operator approval authorizes one requeue. Caller owns the transaction."""
    lock_agent_line(conn, agent_id)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT new_task_id FROM act_recovery_audit WHERE agent_id=%s AND act_id=%s AND plan_hash=%s",
            (agent_id, act_id, plan),
        )
        prior = cur.fetchone()
        if prior:
            return {
                "status": "already_applied",
                "task_id": str(prior["new_task_id"]),
                "model_tasks": 0,
            }
        cur.execute(
            "SELECT to_jsonb(r) AS prior FROM cognitive_act_reductions r "
            "WHERE agent_id=%s AND act_id=%s AND reducer_version=%s AND status='terminal_failure' FOR UPDATE",
            (agent_id, act_id, ledger.DEFAULT_REDUCER_VERSION),
        )
        locked = cur.fetchone()
        items = preview(conn, agent_id, act_id)["acts"]
        if not locked or len(items) != 1 or not plan or items[0].get("plan") != plan:
            raise ledger.ActReductionConflict("stale or blocked recovery")
        previous = locked["prior"]
        cur.execute(
            "UPDATE cognitive_act_reductions SET status='retryable', completed_at=NULL, "
            " outcome_version=outcome_version+1 WHERE id=%s AND agent_id=%s",
            (previous["id"], agent_id),
        )
        scheduled = ledger.schedule_act_reduction(conn, agent_id, act_id, retry=True)
        if (
            scheduled.duplicate
            or scheduled.status != "pending"
            or scheduled.input_hash != previous["input_hash"]
        ):
            raise ledger.ActReductionConflict("recovery schedule conflict")
        cur.execute(
            "INSERT INTO act_recovery_audit(agent_id,plan_hash,act_id,reduction_id,"
            "prior_outcome_version,prior_outcome,new_task_id) VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (
                agent_id,
                plan,
                act_id,
                previous["id"],
                previous["outcome_version"],
                Jsonb(previous),
                scheduled.task_id,
            ),
        )
        return {"status": "queued", "task_id": str(scheduled.task_id), "model_tasks": 1}
