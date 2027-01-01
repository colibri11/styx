"""One optional recovery per sleep cycle, only for the latest rejected score."""

from __future__ import annotations

import uuid
from datetime import datetime

from psycopg.types.json import Jsonb

from styx import importance_contract as contract

_CLAIM_WINDOW_S = 15

# Content changes enqueue a new normal job. Never resurrect an older rejection
# over that job, even if it resulted in an intentional skip (also a NULL score).
_ELIGIBLE = """
    FROM llm_tasks t JOIN memories m ON m.id=t.memory_id
    WHERE m.agent_id=%s AND m.importance_final IS NULL AND m.superseded_by IS NULL
      AND m.line_status IN ('active','quarantined')
      AND t.task_type=%s AND t.status='failed' AND starts_with(t.error, 'schema_mismatch:')
      AND NOT EXISTS (
          SELECT FROM llm_tasks newer
          WHERE newer.memory_id=m.id AND newer.task_type=t.task_type AND newer.id<>t.id
            AND (newer.created_at>=t.created_at OR newer.status IN ('pending','running'))
      )
"""


def await_retry(conn, agent, cycle, now, timeout_s):
    """Called under the per-agent sleep lock, after all mandatory work."""
    if "importance_retry" in cycle:
        row = conn.execute(
            "SELECT status FROM llm_tasks WHERE id=%s AND task_type=%s",
            (cycle["importance_retry"], contract.RETRY),
        ).fetchone()
        elapsed = (now - datetime.fromisoformat(cycle["importance_queued_at"])).total_seconds()
        # A disconnected executor must not turn an optional recovery into sleep failure.
        if not row:
            return False
        if row[0] == "pending":
            return elapsed < _CLAIM_WINDOW_S
        return row[0] == "running" and elapsed < _CLAIM_WINDOW_S + timeout_s

    row = conn.execute(
        "SELECT t.id, m.id "
        + _ELIGIBLE
        + """
          AND NOT EXISTS (
              SELECT FROM llm_tasks r WHERE r.memory_id=m.id AND r.task_type=%s
                AND r.payload->>'retry_of'=t.id::text
          )
          ORDER BY t.created_at DESC, t.id LIMIT 1
        """,
        (agent, contract.TASK, contract.RETRY),
    ).fetchone()
    if not row:
        return False
    source, memory = row
    retry = uuid.uuid5(uuid.NAMESPACE_URL, f"styx:importance-retry:{source}")
    inserted = conn.execute(
        "INSERT INTO llm_tasks(id,memory_id,task_type,payload) VALUES (%s,%s,%s,%s) "
        "ON CONFLICT (id) DO NOTHING",
        (retry, memory, contract.RETRY, Jsonb({"agent_id": agent, "retry_of": str(source)})),
    )
    if not inserted.rowcount:
        return False
    cycle["importance_retry"] = str(retry)
    cycle["importance_queued_at"] = cycle["progress_at"] = now.isoformat()
    return True


def cancel_pending(conn, cycle):
    if "importance_retry" in cycle:
        # Only unclaimed work is free to try another night. Never erase an attempt.
        conn.execute(
            "DELETE FROM llm_tasks WHERE id=%s AND task_type=%s AND status='pending'",
            (cycle["importance_retry"], contract.RETRY),
        )


def can_recover(conn, task, content, *, lock=False):
    """Recheck eligibility before paying and under a row lock before publishing."""
    sql = (
        "SELECT 1 "
        + _ELIGIBLE
        + """
          AND m.id=%s AND m.content=%s
          AND EXISTS (
              SELECT FROM llm_tasks r WHERE r.id=%s AND r.memory_id=m.id
                AND r.task_type=%s AND r.status='running' AND r.payload->>'retry_of'=t.id::text
          )
        """
    )
    if lock:
        sql += " FOR UPDATE OF m"
    args = (task.agent_id, contract.TASK, task.memory_id, content, task.id, contract.RETRY)
    return conn.execute(sql, args).fetchone() is not None
