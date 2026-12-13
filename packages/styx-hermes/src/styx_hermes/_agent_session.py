"""Profile-scoped bindings and bounded per-session cognition coordination.

Hermes 1.0 multiplexes profiles in one process. Hooks and transports resolve
only the current Hermes home; an unscoped multiplexed call has no binding.
Provider shutdown removes only its own client, preserving other sessions.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from styx_hermes._profile import profile_key

if TYPE_CHECKING:
    from styx_hermes.client import StyxCoreClient

log = logging.getLogger(__name__)


@dataclass
class _ProfileState:
    bindings: dict[int, tuple[str, "StyxCoreClient", str]] = field(default_factory=dict)
    turn_keys: dict[str, str] = field(default_factory=dict)
    turn_content_keys: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    preturn_by_act: OrderedDict = field(default_factory=OrderedDict)
    preturn_parents: OrderedDict = field(default_factory=OrderedDict)
    act_coordinates: OrderedDict = field(default_factory=OrderedDict)
    last_act_keys: OrderedDict = field(default_factory=OrderedDict)
    committed_act_keys: OrderedDict = field(default_factory=OrderedDict)


_LOCK = threading.RLock()
_PROFILES: dict[str, _ProfileState] = {}


def _state() -> _ProfileState:
    key = profile_key()
    # No process-home fallback when Hermes requires a bound profile scope.
    return _PROFILES.setdefault(key, _ProfileState()) if key else _ProfileState()


_SNAPSHOT_TTL_S = 120.0
_STATE_TTL_S = 30.0 * 60.0
_MAX_ACT_STATE = 2_048


def _prune_act_state(state: _ProfileState, now: float | None = None) -> None:
    current = time.monotonic() if now is None else now
    for key, (_snapshot, touched_at) in list(state.preturn_by_act.items()):
        if current - touched_at > _SNAPSHOT_TTL_S:
            state.preturn_by_act.pop(key, None)
    for key, (_, touched_at) in list(state.preturn_parents.items()):
        if current - touched_at > _STATE_TTL_S:
            state.preturn_parents.pop(key, None)
    for key, (_parent, _snapshot, touched_at) in list(state.act_coordinates.items()):
        if current - touched_at > _STATE_TTL_S:
            state.act_coordinates.pop(key, None)
    for key, (_act_key, touched_at) in list(state.last_act_keys.items()):
        if current - touched_at > _STATE_TTL_S:
            state.last_act_keys.pop(key, None)
    for key, touched_at in list(state.committed_act_keys.items()):
        if current - touched_at > _STATE_TTL_S:
            state.committed_act_keys.pop(key, None)
    for mapping in (
        state.preturn_by_act,
        state.preturn_parents,
        state.act_coordinates,
        state.last_act_keys,
        state.committed_act_keys,
    ):
        while len(mapping) > _MAX_ACT_STATE:
            mapping.popitem(last=False)


def _bounded_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    marker = "\n...[bounded by styx]...\n"
    available = max(0, limit - len(marker))
    head = available // 2
    return value[:head] + marker + value[-(available - head):]


def _content_fingerprint(user_content: str, assistant_content: str) -> str:
    bounded = (
        _bounded_text(user_content, 20_000) + "\0"
        + _bounded_text(assistant_content, 40_000)
    )
    return hashlib.sha256(bounded.encode("utf-8")).hexdigest()


def set_session(
    agent_id: str, client: "StyxCoreClient", *, session_id: str = "",
    hermes_home: str | None = None,
) -> None:
    """Bind a provider instance to its profile and physical session."""
    key = profile_key(hermes_home)
    if key is None:
        raise RuntimeError("Styx provider initialization requires a Hermes profile scope")
    with _LOCK:
        state = _PROFILES.setdefault(key, _ProfileState())
        ids = {item[0] for item in state.bindings.values()}
        if ids and agent_id not in ids:
            log.warning("replacing active session agent_id %r with %r in profile %s",
                        sorted(ids), agent_id, key)
            state = _PROFILES[key] = _ProfileState()
        state.bindings[id(client)] = (agent_id, client, session_id)


def get_session(session_id: str = "") -> "tuple[str, StyxCoreClient] | None":
    """Resolve within the current profile only, never from another profile."""
    with _LOCK:
        state = _PROFILES.get(profile_key())
        if state is None:
            return None
        bindings = list(state.bindings.values())
        if session_id:
            exact = [item for item in bindings if item[2] == session_id]
            # A child/auxiliary agent may share this profile while deliberately
            # omitting its memory provider. Never borrow a sibling's binding.
            bindings = exact or [item for item in bindings if not item[2]]
        if not bindings:
            return None
        agent_id, client, _ = bindings[-1]
        return agent_id, client


def has_binding(home: str, agent_id: str, base_url: str) -> bool:
    with _LOCK:
        state = _PROFILES.get(home)
        return state is not None and any(
            bound_agent == agent_id and client.base_url == base_url
            for bound_agent, client, _ in state.bindings.values()
        )


def clear_session(*, client: "StyxCoreClient | None" = None,
                  hermes_home: str | None = None) -> bool:
    """Release only the caller's binding; return whether this profile is empty."""
    key = profile_key(hermes_home)
    with _LOCK:
        state = _PROFILES.get(key)
        if state is None:
            return True
        if client is not None:
            state.bindings.pop(id(client), None)
            if state.bindings:
                return False
        _PROFILES.pop(key, None)
        return True


def remember_preturn_snapshot(
    session_id: str, snapshot_token: str | None, *, act_key: str | None = None
) -> None:
    """Remember a fence only when Hermes exposed its physical turn key.

    An unkeyed FIFO can attach a cancelled preturn to a later act, so it is
    intentionally discarded rather than guessed.
    """
    with _LOCK:
        state = _state()
        if not act_key:
            return
        now = time.monotonic()
        _prune_act_state(state, now)
        coordinate = (session_id or "", act_key)
        state.preturn_by_act.pop(coordinate, None)
        state.preturn_by_act[coordinate] = (snapshot_token, now)
        _prune_act_state(state, now)


def predecessor_act_key(session_id: str, act_key: str | None = None) -> str | None:
    """Return the physical predecessor known before the current act is declared.

    Freeze the parent before HTTP. Sibling turns may commit while the
    preturn request is in flight, or before the post hook runs.
    """
    with _LOCK:
        state = _state()
        now = time.monotonic()
        _prune_act_state(state, now)
        session = session_id or ""
        if act_key:
            existing = state.act_coordinates.get((session, act_key))
            if existing is not None:
                return existing[0]
            pending = state.preturn_parents.get((session, act_key))
            if pending is not None:
                return pending[0]
        latest = state.last_act_keys.get(session)
        parent = latest[0] if latest is not None else None
        if act_key:
            state.preturn_parents[(session, act_key)] = (parent, now)
            _prune_act_state(state, now)
        return parent


def declare_act(session_id: str, act_key: str) -> tuple[str | None, str | None]:
    """Return stable parent/snapshot coordinates for a terminal retry.

    Host order, not timestamps or response text, establishes ancestry.  The
    declaration is retained even after a failed HTTP attempt so a later turn
    still names the physical act it actually followed.
    """
    with _LOCK:
        state = _state()
        now = time.monotonic()
        _prune_act_state(state, now)
        session = session_id or ""
        coordinate = (session, act_key)
        existing = state.act_coordinates.pop(coordinate, None)
        if existing is not None:
            parent, snapshot, _ = existing
            state.act_coordinates[coordinate] = (parent, snapshot, now)
            return parent, snapshot
        parent_entry = state.preturn_parents.pop(coordinate, state.last_act_keys.get(session))
        parent = parent_entry[0] if parent_entry is not None else None
        snapshot_entry = state.preturn_by_act.pop(coordinate, None)
        snapshot = snapshot_entry[0] if snapshot_entry is not None else None
        state.act_coordinates[coordinate] = (parent, snapshot, now)
        state.last_act_keys.pop(session, None)
        state.last_act_keys[session] = (act_key, now)
        _prune_act_state(state, now)
        return parent, snapshot


def mark_cognition_committed(act_key: str) -> None:
    with _LOCK:
        state = _state()
        now = time.monotonic()
        _prune_act_state(state, now)
        state.committed_act_keys.pop(act_key, None)
        state.committed_act_keys[act_key] = now
        _prune_act_state(state, now)


def cognition_committed(act_key: str | None) -> bool:
    if act_key is None:
        return False
    with _LOCK:
        state = _state()
        _prune_act_state(state)
        touched_at = state.committed_act_keys.pop(act_key, None)
        if touched_at is None:
            return False
        state.committed_act_keys[act_key] = time.monotonic()
        return True


def remember_turn_key(
    session_id: str,
    idempotency_key: str,
    *,
    user_content: str = "",
    assistant_content: str = "",
) -> None:
    """Publish the finalized physical-turn key for MemoryProvider.sync_turn."""
    with _LOCK:
        state = _state()
        state.turn_keys[session_id or ""] = idempotency_key
        fingerprint = _content_fingerprint(user_content, assistant_content)
        content_key = (session_id or "", fingerprint)
        keys = state.turn_content_keys.setdefault(content_key, [])
        if not keys or keys[-1] != idempotency_key:
            keys.append(idempotency_key)
        if len(state.turn_keys) > 256:
            oldest = next(iter(state.turn_keys))
            state.turn_keys.pop(oldest, None)
        while len(state.turn_content_keys) > 2_048:
            oldest_content = next(iter(state.turn_content_keys))
            state.turn_content_keys.pop(oldest_content, None)


def get_turn_key(
    session_id: str,
    *,
    user_content: str = "",
    assistant_content: str = "",
) -> str | None:
    """Return, but do not consume, the latest finalized key for a session.

    Keeping the key makes a host retry after an ambiguous HTTP outcome use the
    same durable identity. Hermes invokes post_llm_call before memory sync.
    """
    with _LOCK:
        state = _state()
        session = session_id or ""
        exact = state.turn_content_keys.get((
            session,
            _content_fingerprint(user_content, assistant_content),
        ))
        if exact:
            # Preserve the last key for ambiguous transport retries. When two
            # distinct physical turns have identical content, consume them in
            # Hermes' ordered sync queue one by one.
            return exact.pop(0) if len(exact) > 1 else exact[0]
        return state.turn_keys.get(session)
