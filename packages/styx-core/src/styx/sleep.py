"""Per-agent sleep admission and durable interruption. No model-visible sleep state."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import psycopg
from psycopg.types.json import Jsonb

from styx import turn_state

REST = ("dialogue_batch_consolidation", "usage_classification")
NIGHT = ("reinterpret_merge", "memory_daily_consolidation")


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


def read_state(conn: psycopg.Connection, agent: str, *, lock=False) -> dict:
    key = "sleep:" + agent
    if lock:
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


def mark_activity(conn, agent: str, now=None) -> None:
    state = read_state(conn, agent, lock=True)
    state["last_activity"] = (now or utcnow()).isoformat()
    if not state.get("through"):
        state.setdefault("coverage_start", state["last_activity"])
    if state.get("night"):
        state["interrupted"] = state["night"]
    save_state(conn, agent, state)


def phase(conn, agent: str, schedule: SleepSchedule, now=None, *, state=None) -> str:
    now = now or utcnow()
    if state is None:
        state = read_state(conn, agent)
    last = state.get("last_activity")
    if last and now - datetime.fromisoformat(last) < timedelta(minutes=schedule.idle_before_sleep_minutes):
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
    night = schedule.night(now)
    if night and state.get("night") == night and state.get("interrupted") != night:
        return "sleep"
    return "rest"


def allowed(task_type: str, current: str) -> bool:
    if task_type in NIGHT:
        return current == "sleep"
    return task_type not in REST or current != "awake"
