"""Sleep pressure is derived from experience. Never feed its projection back into VAD."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

from styx.emotional.state import EmotionalVector, clamp_vector


def record_act(state: dict, now: datetime, characters: int, tool_calls: int) -> None:
    """Called exactly once inside the transaction committing a new act."""
    load = state.setdefault("load", {})
    previous = datetime.fromisoformat(load["last"]) if load.get("last") else now
    # Only count time close to activity. A week offline is not a week of work.
    minutes = min(15.0, max(0.0, (now - previous).total_seconds() / 60))
    load["work"] = load.get("work", 0.0) + 1 + characters / 4000 + tool_calls * 0.5 + minutes / 10
    load["last"] = now.isoformat()
    load["acts"] = load.get("acts", 0) + 1


def emotional_work(conn, agent, state, now):
    # Exclude decay, maintenance and the projection itself. Count both signs.
    after = state.get("affect_since") or state.get("through") or state.get("coverage_start")
    start = datetime.fromisoformat(after) if after else now - timedelta(days=1)
    value = conn.execute(
        "SELECT coalesce(sum((coalesce(intensity,0) + "
        "abs(coalesce(delta_valence,0))+abs(coalesce(delta_arousal,0))+"
        "abs(coalesce(delta_dominance,0)))*coalesce(transition_confidence,1)),0) "
        "FROM emotional_state WHERE agent_id=%s AND event_id IS NOT NULL AND at>%s AND at<=%s",
        (agent, start, now),
    ).fetchone()[0]
    return float(value) + state.get("emotional_carry", 0.0)


def recover(conn, agent, state, now, fraction):
    """Retain unprocessed work even after saturation of the displayed scale."""
    load = state.setdefault("load", {})
    remaining = 1.0 - fraction
    load["work"] = load.get("work", 0.0) * remaining
    load["acts"] = load.get("acts", 0) * remaining
    if not remaining:
        load.pop("last", None)
    if fraction:
        state["emotional_carry"] = emotional_work(conn, agent, state, now) * remaining if remaining else 0.0
        state["affect_since"] = now.isoformat()
    state["recovery"] = round(fraction, 3)


def project(conn, agent, state, schedule, now, causes, session, *, reviews: int = 0):
    """All weights are internal heuristics. Do not expose queue details or private routing."""
    load = state.get("load", {})
    work = float(load.get("work", 0))
    emotional = emotional_work(conn, agent, state, now)
    from styx.engine.pre_llm_channels.self_state import _structured_causes

    structured, _ = _structured_causes(causes, now=now)
    active = [c for c in structured if c["cause_active"]]
    tension = sum(c["posture_weight"] for c in active)
    # Only unresolved decisions add pressure. A read never increments debt.
    tension += math.log1p(reviews)
    unresolved = reviews > 0 or any(
        c.get("cause_class") in ("conflicting_signals", "task_uncertainty", "interpersonal_tension")
        for c in active
    )
    interrupted = state.get("interrupted_cycles", 0)
    # Work since a verified boundary is distinct from queue retries.
    debt = float(load.get("acts", 0)) + (8 if state.get("planned_until") else 0)
    amount = work / 60 + emotional / 15 + debt / 80 + min(0.35, tension / 12) + min(0.7, interrupted * 0.18)
    start = datetime.fromisoformat(state["through"]) if state.get("through") else None
    due = schedule.night(now)
    if work or emotional or debt:
        if start:
            amount += min(0.14, max(0.0, (now - start).total_seconds() / 86400 * 0.06))
        if due and state.get("completed") != due:
            amount += 0.12
    pressure = round(min(1.0, 1 - math.exp(-amount)), 3)
    reasons = []
    if work >= 8:
        reasons.append("sustained_cognitive_activity")
    if emotional >= 3:
        reasons.append("emotional_load")
    if unresolved:
        reasons.append("unresolved_tension")
    if debt >= 6:
        reasons.append("unconsolidated_experience")
    if interrupted:
        reasons.append("interrupted_sleep")
    previous = state.get("previous_pressure", 0.0)
    need = {
        "intensity": pressure,
        "trend": "rising"
        if pressure > previous + 0.01
        else "falling"
        if pressure < previous - 0.01
        else "steady",
        "causes": reasons,
        "recovery": state.get("recovery"),
        "preferred_activity": "rest"
        if pressure >= 0.85
        else "finish_current"
        if pressure >= 0.5
        else "normal",
    }
    event = state.get("last_wake")
    if event:
        need["last_sleep"] = {k: event[k] for k in ("event", "duration_seconds", "recovery")}
        if (
            event.get("session") == str(session)
            and event.get("resume_intent")
            and now < datetime.fromisoformat(event["resume_until"])
        ):
            need["resume_intent"] = event["resume_intent"]
    return need


def modulate(vector, need):
    """Transient, bounded bias. Positive valence and high arousal can coexist with fatigue."""
    p = need["intensity"]
    if vector is None or not p:
        return vector
    return clamp_vector(
        EmotionalVector(
            vector.valence + min(0.0, vector.valence) * 0.15 * p * p,
            vector.arousal - 0.15 * p,
            vector.dominance - (0.14 if "unresolved_tension" in need["causes"] else 0.04) * p,
        )
    )
