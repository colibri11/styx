"""Scheduled and voluntary consolidation with an interruptible, durable cursor."""

from __future__ import annotations

import logging
from copy import deepcopy
from datetime import datetime, timedelta

from styx import sleep
from styx.config import StyxConfig
from styx.storage.importance_retry import await_retry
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
    if state.get("cycle"):
        cycle = state["cycle"]
        # Bound stalls (including a lost host) independently of window length.
        last = cycle["progress_at"]
        if sleep.stalled(conn, agent, cycle, now, config.llm_timeout_s):
            sleep.finish(conn, agent, state, now, "sleep_failed")
            sleep.save_state(conn, agent, state)
            return False
        if last != cycle["progress_at"]:
            sleep.save_state(conn, agent, state)
        return sleep.phase(conn, agent, config.sleep, now, state=state) == "sleep"
    night = config.sleep.night(now)
    if not night or state.get("interrupted") == night or state.get("completed") == night:
        return False
    if any(sleep.is_pending(state, k, now) for k in ("request", "notify")):
        return False
    if sleep.phase(conn, agent, config.sleep, now, state=state) == "awake":
        return False
    state["night"] = night
    sleep.begin(state, night, now)
    sleep.save_state(conn, agent, state)
    return True


def _advance(conn, config, agent, now, state):
    cycle = state["cycle"]
    night = cycle["id"]
    if not state.get("through"):
        start = now - timedelta(days=config.memory_consolidation_config().window_days)
        state["coverage_start"] = min(start, datetime.fromisoformat(state["coverage_start"])).isoformat()
    if sleep.record_progress(conn, agent, cycle, now):
        # A failed plan must be rebuilt from the last *completed* cursor.
        state.pop("planned_until", None)
        sleep.finish(conn, agent, state, now, "sleep_failed")
        return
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
    if await_retry(conn, agent, cycle, now, config.llm_timeout_s):
        return
    # Keep time-based maintenance once per scheduled night, never per nap.
    if "ticket" not in cycle and config.causal_forgetting_enabled:
        result = run_causal_forgetting_sweep(
            conn,
            config=config.causal_forgetting_config(),
            now=now,
            only_agent=agent,
        )
        if result.errors:
            raise RuntimeError("nightly forgetting failed")
    if "ticket" not in cycle and config.relation_decay_enabled:
        run_relation_decay(
            conn,
            only_agent=agent,
            decay_rate=config.relation_decay_rate,
            idle_threshold_days=config.relation_decay_idle_days,
        )
    from styx.storage.world import backfill

    backfill(conn, agent)
    sleep.finish(conn, agent, state, now, "sleep_completed")


class _Interrupted(Exception):
    """Wake-up wins over an uncommitted plan."""


def sleep_tick(conn, config: StyxConfig, *, now: datetime | None = None, admit: bool = True):
    if not config.sleep:
        return
    moment = now or sleep.utcnow()
    # Frequent checks outside the admission window only scan the small state table.
    agents = {
        r[0]
        for r in conn.execute(
            "SELECT substr(key,7) FROM consolidation_state WHERE key LIKE 'sleep:%%' AND value ? 'cycle'"
        )
    }
    if admit and config.sleep.night(moment):
        agents.update(list_subject_agents(conn))
    conn.commit()
    for agent in sorted(agents):
        moment = now or sleep.utcnow()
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
                if sleep.phase(conn, agent, config.sleep, moment, state=before) != "sleep":
                    continue
                state = deepcopy(before)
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
