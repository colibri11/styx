"""Per-agent admission, voluntary requests and scoped wake notifications."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import psycopg
from psycopg.types.json import Jsonb

from styx import importance_contract, sleep_need, turn_state
from styx.storage.cognition import redact_journal_text
from styx.storage.importance_retry import cancel_pending

TOOL = {
    "name": "styx_request_sleep",
    "description": (
        "Voluntarily consolidate memory after this turn, even outside the nightly window. "
        "Finish your turn after acceptance. The host will request a new turn in this same session. "
        "Use only for real unfinished work. Do not repeat on waking without new work."
    ),
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "resume_intent": {
                "type": "string",
                "minLength": 1,
                "maxLength": 500,
                "description": "Briefly identify the next unfinished step. No credentials.",
            },
            "reason": {"type": "string", "maxLength": 300},
        },
        "required": ["resume_intent"],
    },
}

REST = ("dialogue_batch_consolidation", "usage_classification")
CONSOLIDATION = ("reinterpret_merge", "memory_daily_consolidation")
NIGHT = (*CONSOLIDATION, importance_contract.RETRY)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class SleepSchedule:
    timezone: str = "UTC"
    start: str = "03:00"
    end: str = "05:00"
    idle_before_sleep_minutes: int = 15

    def __post_init__(self):
        try:
            ZoneInfo(self.timezone)
        except (ValueError, TypeError, ZoneInfoNotFoundError) as exc:
            raise ValueError("sleep.timezone must be an IANA time zone") from exc
        for value in (self.start, self.end):
            if not isinstance(value, str) or not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
                raise ValueError("sleep.start and sleep.end require HH:MM")
        if self.start == self.end:
            raise ValueError("empty sleep window")
        minutes = self.idle_before_sleep_minutes
        if type(minutes) is not int or not 1 <= minutes <= 1440:
            raise ValueError("sleep.idle_before_sleep_minutes must be in 1..1440")

    @classmethod
    def parse(cls, value) -> SleepSchedule | None:
        if isinstance(value, str):
            value = json.loads(value)
        if value is None:
            return None
        if not isinstance(value, dict) or type(value.get("enabled", True)) is not bool:
            raise ValueError("STYX_SLEEP must be a JSON object with optional boolean enabled")
        options = dict(value)
        enabled = options.pop("enabled", True)
        try:
            schedule = cls(**options)
        except TypeError as exc:
            raise ValueError("unknown sleep setting") from exc
        return schedule if enabled else None

    def night(self, now: datetime) -> str | None:
        """Civil date of window start, including across midnight and DST folds."""
        local = now.astimezone(ZoneInfo(self.timezone))
        hm = local.strftime("%H:%M")
        day = local.date()
        if self.start > self.end:
            if hm < self.end:
                day -= timedelta(days=1)
            elif hm < self.start:
                return None
        elif not self.start <= hm < self.end:
            return None
        return day.isoformat()


def read_state(conn: psycopg.Connection, agent: str, *, lock=False, create=True) -> dict:
    key = "sleep:" + agent
    if lock and create:
        conn.execute(
            "INSERT INTO consolidation_state(key,value) VALUES (%s,'{}') ON CONFLICT DO NOTHING", (key,)
        )
    row = conn.execute(
        "SELECT value FROM consolidation_state WHERE key=%s" + (" FOR UPDATE" if lock else ""), (key,)
    ).fetchone()
    return row[0] if row else {}


def save_state(conn, agent: str, state: dict) -> None:
    conn.execute(
        "UPDATE consolidation_state SET value=%s,updated_at=clock_timestamp() WHERE key=%s",
        (Jsonb(state), "sleep:" + agent),
    )


# A ticket is private to the adapter. The model supplies no route or session key.
def request_sleep(conn, agent, session, resume_intent, now=None, *, tool_event_id=None):
    now = now or utcnow()
    state = read_state(conn, agent, lock=True)
    if not session or state.get("cycle") or is_pending(state, "notify", now):
        raise ValueError("sleep unavailable")
    row = conn.execute(
        "SELECT token, used_by_act_id, lease_expires_at > clock_timestamp(), host_key "
        "FROM cognitive_snapshots WHERE agent_id=%s AND session_id=%s AND response_payload IS NOT NULL "
        "ORDER BY created_at DESC LIMIT 1",
        (agent, session),
    ).fetchone()
    # OpenClaw can confirm the exact tool call on long turns even after expiry.
    if not row or row[1] is not None or (not row[2] and not row[3] and not tool_event_id):
        raise ValueError("sleep requires a current turn")
    if str(row[0]) == state.get("wake_snapshot"):
        raise ValueError("resume the unfinished task before requesting more sleep")
    if is_pending(state, "request", now):
        raise ValueError("sleep already requested")
    ticket = uuid.uuid4().hex
    state["request"] = {
        "session": str(session),
        "snapshot": str(row[0]),
        "ticket": ticket,
        "resume_intent": redact_journal_text(resume_intent, limit=500)[:500],
        "tool_event_id": tool_event_id,
        "until": (now + timedelta(minutes=10)).isoformat(),
    }
    save_state(conn, agent, state)
    return ticket


def is_pending(state, key, now):
    item = state.get(key)
    return bool(item and now < datetime.fromisoformat(item["until"]))


def begin(state, cycle, now, request=None):
    state["cycle"] = {
        "id": cycle,
        "started": now.isoformat(),
        "progress_at": now.isoformat(),
        **(request or {}),
    }
    state.setdefault("coverage_start", now.isoformat())


def on_commit(conn, agent, session, act_id, status, characters, actions, platform):
    """Inside the new act transaction. A tool call alone never suspends a live turn."""
    now = utcnow()
    mark_activity(conn, agent, now)
    state = read_state(conn, agent, lock=True)
    sleep_need.record_act(state, now, characters, sum(a.get("kind") == "call" for a in actions))
    request = state.pop("request", None)
    if request and request["session"] == str(session):
        bound = conn.execute(
            "SELECT 1 FROM cognitive_snapshots WHERE agent_id=%s AND session_id=%s "
            "AND token=%s AND used_by_act_id=%s",
            (agent, session, request["snapshot"], act_id),
        ).fetchone()
        # Only authorize sleep here. Never consume an expired or ambiguous
        # observation lease on the strength of tool metadata.
        same_call = (
            platform == "openclaw"
            and request.get("tool_event_id")
            and any(
                a.get("kind") == "call"
                and a.get("name") == TOOL["name"]
                and a.get("tool_event_id") == request["tool_event_id"]
                for a in actions
            )
        )
        if (
            (bound or same_call)
            and status == "completed"
            and now < datetime.fromisoformat(request["until"])
        ):
            begin(state, "manual:" + request["ticket"], now, request)
    save_state(conn, agent, state)
    return "cycle" in state


def finish(conn, agent, state, now, outcome):
    cycle = state.pop("cycle")
    cancel_pending(conn, cycle)
    done = outcome == "sleep_completed"
    if done:
        if "ticket" not in cycle:
            state["completed"] = state["night"]
        state["interrupted_cycles"] = 0
        state["last_completed_sleep"] = now.isoformat()
    else:
        state["interrupted_cycles"] = state.get("interrupted_cycles", 0) + 1
        if "ticket" not in cycle:
            state["interrupted"] = state["night"]
    sleep_need.recover(conn, agent, state, now, 1.0 if done else cycle.get("partial", 0.0))
    event = {
        "event": outcome,
        "recovery": state["recovery"],
        "duration_seconds": max(0, int((now - datetime.fromisoformat(cycle["started"])).total_seconds())),
    }
    if "ticket" in cycle and outcome != "sleep_interrupted":
        event.update(
            session=cycle["session"],
            resume_intent=cycle["resume_intent"],
            resume_until=(now + timedelta(minutes=10)).isoformat(),
        )
        state["notify"] = {
            "ticket": cycle["ticket"],
            "session": cycle["session"],
            "until": event["resume_until"],
        }
    state["last_wake"] = event


def record_progress(conn, agent, cycle, now):
    """Track actual completions and saved chunks, ignoring claim/retry churn."""
    pending, done, failed, chunks = conn.execute(
        "SELECT count(*) FILTER(WHERE status IN ('pending','running')), "
        "count(*) FILTER(WHERE status='done' AND completed_at >= %s), "
        "count(*) FILTER(WHERE status='failed' AND completed_at >= %s), "
        "coalesce(sum(CASE WHEN status IN ('running','pending') AND "
        "jsonb_typeof(result->'chunks')='array' THEN jsonb_array_length(result->'chunks') ELSE 0 END),0) "
        "FROM llm_tasks "
        "WHERE payload->>'agent_id'=%s AND task_type=ANY(%s) "
        "AND (status IN ('pending','running') OR completed_at >= %s)",
        (
            cycle["started"],
            cycle["started"],
            agent,
            ["dialogue_batch_consolidation", "act_residue_reduction", *CONSOLIDATION],
            cycle["started"],
        ),
    ).fetchone()
    if done:
        cycle["partial"] = min(0.8, done / (done + pending + failed + 1))
    marker = [pending, done, chunks]
    if marker != cycle.get("marker"):
        if cycle.get("marker") is not None or done or chunks:
            cycle["progress_at"] = now.isoformat()
        cycle["marker"] = marker
    return failed


def stalled(conn, agent, cycle, now, llm_timeout_s):
    limit = max(600, 3 * llm_timeout_s)
    if (now - datetime.fromisoformat(cycle["progress_at"])).total_seconds() <= limit:
        return False
    # During a long batch the scheduler can be busy with the very same
    # job. Check durable progress before declaring a stall.
    record_progress(conn, agent, cycle, now)
    return (now - datetime.fromisoformat(cycle["progress_at"])).total_seconds() > limit


def claim_wake(conn, agent, session, ticket, now=None, *, llm_timeout_s=60):
    """Atomic one-shot handoff; never return user text or a routing key."""
    now = now or utcnow()
    state = read_state(conn, agent, lock=True, create=False)
    for key in ("request", "cycle", "notify"):
        item = state.get(key, {})
        if item.get("ticket") != ticket or item.get("session") != str(session):
            continue
        if key == "cycle":
            last = item["progress_at"]
            if not stalled(conn, agent, item, now, llm_timeout_s):
                if last != item["progress_at"]:
                    save_state(conn, agent, state)
                return "waiting"
            # Allow the adapter to wake the agent even if the scheduler stopped.
            finish(conn, agent, state, now, "sleep_failed")
            continue
        if now >= datetime.fromisoformat(item["until"]):
            state.pop(key)
            save_state(conn, agent, state)
            break
        if key == "request":
            return "waiting"
        state.pop("notify")
        # A long nap may cross the nightly admission time. Give the host
        # its normal idle interval to start the continuation.
        state["last_activity"] = now.isoformat()
        save_state(conn, agent, state)
        return state["last_wake"]["event"]
    return "cancelled"


def mark_activity(conn, agent: str, now=None, *, entering=False) -> None:
    state = read_state(conn, agent, lock=True)
    now = now or utcnow()
    state["last_activity"] = now.isoformat()
    if not state.get("through"):
        state.setdefault("coverage_start", state["last_activity"])
    if state.pop("notify", None):
        # A foreground turn got here before the adapter claimed the wake.
        state["last_wake"].pop("resume_intent", None)
    if entering:
        state.pop("request", None)
    if state.get("cycle"):
        record_progress(conn, agent, state["cycle"], now)
        finish(conn, agent, state, now, "sleep_interrupted")
    save_state(conn, agent, state)


def phase(conn, agent: str, schedule: SleepSchedule, now=None, *, state=None) -> str:
    now = now or utcnow()
    if state is None:
        state = read_state(conn, agent)
    last = state.get("last_activity")
    if (
        not state.get("cycle")
        and last
        and now - datetime.fromisoformat(last) < timedelta(minutes=schedule.idle_before_sleep_minutes)
    ):
        return "awake"
    if (
        turn_state.is_active(agent, now=now)
        or conn.execute(
            "SELECT 1 FROM cognitive_snapshots WHERE agent_id=%s AND used_by_act_id IS NULL "
            "AND lease_expires_at>%s LIMIT 1",
            (agent, now),
        ).fetchone()
    ):
        return "awake"
    if state.get("cycle"):
        return "sleep"
    return "rest"


def allowed(task_type: str, current: str) -> bool:
    if task_type in NIGHT:
        return current == "sleep"
    return task_type not in REST or current != "awake"
