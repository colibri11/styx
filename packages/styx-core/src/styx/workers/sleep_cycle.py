"""Nightly work. Each agent has an independent civil night and durable cursor."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from styx import sleep
from styx.config import StyxConfig
from styx.storage.queries import list_subject_agents
from styx.workers.sweep.batch_consolidation import BatchSchedulerConfig, maybe_schedule
from styx.workers.sweep.causal_forgetting import run_causal_forgetting_sweep
from styx.workers.sweep.memory_consolidation import (
    _maybe_run_for_agent,
    run_memory_consolidation_apply_sweep,
)
from styx.workers.sweep.reinterpret_apply import run_reinterpret_apply_sweep
from styx.workers.sweep.relation_decay import run_relation_decay

log = logging.getLogger(__name__)


def _unfinished(conn, agent, config):
    return conn.execute(
        "SELECT EXISTS(SELECT FROM llm_tasks WHERE payload->>'agent_id'=%s "
        "AND task_type IN ('dialogue_batch_consolidation','act_residue_reduction',"
        "'reinterpret_merge','memory_daily_consolidation') AND status IN ('pending','running')) "
        "OR (%s AND EXISTS(SELECT FROM reinterpret_applications WHERE agent_id=%s AND status='pending_sleep')) "
        "OR (%s AND EXISTS(SELECT FROM memory_consolidation_applications "
        "WHERE agent_id=%s AND status='pending_sleep'))",
        (agent, config.reinterpret_enabled, agent, config.memory_consolidation_enabled, agent),
    ).fetchone()[0]


def _admit(conn, config, agent, now):
    # Commit admission separately. The foreground never waits on the state
    # row while the scheduler scans memories or applies proposals.
    state = sleep.read_state(conn, agent, lock=True)
    night = config.sleep.night(now)
    if not night or state.get("interrupted") == night or state.get("completed") == night:
        return False
    if sleep.phase(conn, agent, config.sleep, now, state=state) == "awake":
        return False
    if state.get("night") != night:
        state["night"] = night
        if not state.get("through"):
            start = now - timedelta(days=config.memory_consolidation_config().window_days)
            if state.get("coverage_start"):
                start = min(start, datetime.fromisoformat(state["coverage_start"]))
            state["coverage_start"] = start.isoformat()
        sleep.save_state(conn, agent, state)
    return True


def _advance(conn, config, agent, now, state):
    night = state["night"]
    # An interrupted night may have completed proposals awaiting publication.
    if config.reinterpret_enabled:
        run_reinterpret_apply_sweep(conn, only_agent=agent, now=now)
    if config.memory_consolidation_enabled:
        run_memory_consolidation_apply_sweep(conn, only_agent=agent, now=now)
    if _unfinished(conn, agent, config):
        return
    # If a normal batch was already queued, flush its tail only once it has
    # committed. Do not requeue a terminally failed flush every 15 seconds.
    if config.batch_consolidation_enabled and state.get("flushed") != night:
        state["flushed"] = night
        if maybe_schedule(
            conn,
            agent,
            at=now,
            config=BatchSchedulerConfig(period_gap_s=config.batch_period_gap_s),
            flush=True,
        ):
            return
    if state.get("planned_until"):
        state["through"] = state.pop("planned_until")
        state.pop("coverage_start", None)
    if state.get("planned_night") != night:
        through = state.get("through")
        count = 0
        if config.memory_consolidation_enabled:
            count = _maybe_run_for_agent(
                conn,
                agent,
                at=now,
                config=config.memory_consolidation_config(),
                sleep_plan=True,
                through=datetime.fromisoformat(through) if through else None,
                coverage_start=None if through else datetime.fromisoformat(state["coverage_start"]),
            )
        state["planned_night"] = night
        if count:
            state["planned_until"] = now.isoformat()
            return
        state["through"] = now.isoformat()
        state.pop("coverage_start", None)
    if config.causal_forgetting_enabled:
        result = run_causal_forgetting_sweep(
            conn,
            config=config.causal_forgetting_config(),
            now=now,
            only_agent=agent,
        )
        if result.errors:
            raise RuntimeError("nightly forgetting failed")
    if config.relation_decay_enabled:
        run_relation_decay(
            conn,
            only_agent=agent,
            decay_rate=config.relation_decay_rate,
            idle_threshold_days=config.relation_decay_idle_days,
        )
    state["completed"] = night


class _Interrupted(Exception):
    """Wake-up wins over an uncommitted plan."""


def sleep_tick(conn, config: StyxConfig, *, now: datetime | None = None):
    if not config.sleep or not config.sleep.night(now or sleep.utcnow()):
        return
    agents = list_subject_agents(conn)
    conn.commit()
    for agent in agents:
        moment = now or sleep.utcnow()
        if not config.sleep.night(moment):
            break
        try:
            with conn.transaction():
                if not _admit(conn, config, agent, moment):
                    continue
            with conn.transaction():
                if not conn.execute(
                    "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))", ("styx-sleep:" + agent,)
                ).fetchone()[0]:
                    continue
                before = sleep.read_state(conn, agent)
                night = config.sleep.night(moment)
                if (
                    before.get("completed") == night
                    or before.get("night") != night
                    or sleep.phase(conn, agent, config.sleep, moment, state=before) != "sleep"
                ):
                    continue
                state = before.copy()
                _advance(conn, config, agent, moment, state)
                current = sleep.read_state(conn, agent, lock=True)
                if (
                    current != before
                    or sleep.phase(conn, agent, config.sleep, now or sleep.utcnow(), state=current)
                    != "sleep"
                ):
                    raise _Interrupted()
                if state != current:
                    sleep.save_state(conn, agent, state)
        except _Interrupted:
            continue
        except Exception as exc:  # noqa: BLE001 - isolate each agent and redact database errors
            log.warning("sleep cycle deferred: %s", type(exc).__name__)
