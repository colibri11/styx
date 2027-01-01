"""Request a post-commit sleep and hand its wake back to the same Hermes route."""

from __future__ import annotations

import json
import logging
import threading
import time

from styx_hermes._profile import profile_key

log = logging.getLogger(__name__)
_lock = threading.Lock()
_hosts = {}
_waiting = set()


def bind_host(ctx):
    if not callable(getattr(ctx, "inject_message", None)):
        return
    home = profile_key(getattr(getattr(ctx, "_manager", None), "home_path", None))
    if home:
        with _lock:
            _hosts[home] = ctx


def keep_executor(key):
    with _lock:
        return key in _waiting


def _can_route(ctx):
    # A classic CLI queue ignores session_key. Only a host accepting a
    # targeted message is suitable for an asynchronous continuation.
    manager = getattr(ctx, "_manager", None)
    return getattr(manager, "_cli_ref", None) is None and (
        getattr(manager, "has_gateway_message_injector", False)
        or getattr(manager, "has_tui_message_injector", False)
    )


def _wait(client, ctx, key, session, route, ticket):
    home, agent, _ = key
    try:
        disconnect_deadline = time.monotonic() + 600
        delay = 1.0
        while time.monotonic() < disconnect_deadline:
            time.sleep(delay)
            with _lock:
                if _hosts.get(home) is not ctx:
                    return
            try:
                outcome = client.claim_sleep_wake(agent, session, ticket)["status"]
            except Exception:  # noqa: BLE001 - no response bodies in logs
                delay = min(15.0, delay * 2)
                continue
            delay = 1.0
            if outcome == "waiting":
                disconnect_deadline = time.monotonic() + 600
                continue
            # Only fixed messages may trigger a host turn.
            if outcome in ("sleep_completed", "sleep_failed") and (
                not _can_route(ctx) or not ctx.inject_message("Styx: " + outcome, session_key=route)
            ):
                log.warning("Styx wake declined by Hermes")
            return
    except Exception:  # noqa: BLE001 - ambiguous admission must not be retried
        log.warning("Styx wake delivery unavailable")
    finally:
        with _lock:
            _waiting.discard(key)
        client.close()


def request_sleep(client, agent, home, session, args):
    from gateway.session_context import bound_session_env, bound_session_key

    route = bound_session_key()
    current = bound_session_env("HERMES_SESSION_ID")
    with _lock:
        ctx = _hosts.get(home)
    if (
        not client
        or not agent
        or not home
        or not session
        or not route
        or not ctx
        or profile_key() != home
        or current != session
        or not _can_route(ctx)
    ):
        return json.dumps({"error": "sleep requires the current live Hermes session"})
    allowed = getattr(ctx, "_gateway_injection_allowed", None)
    if not callable(allowed) or not allowed():
        return json.dumps(
            {"error": "Hermes gateway wake requires plugins.entries.styx.allow_gateway_injection"}
        )
    key = home, agent, client.base_url
    with _lock:
        if key in _waiting:
            return json.dumps({"error": "sleep already requested"})
        _waiting.add(key)
    poller = None
    try:
        poller = client.wake_client()
        result = client.request_sleep(agent, session, args.get("resume_intent"), args.get("reason"))
        threading.Thread(
            target=_wait,
            args=(poller, ctx, key, session, route, result["ticket"]),
            daemon=True,
            name="styx-sleep-wake",
        ).start()
    except Exception:  # noqa: BLE001 - daemon rejects disabled or ambiguous requests
        with _lock:
            _waiting.discard(key)
        if poller:
            poller.close()
        return json.dumps({"error": "sleep unavailable for this turn"})
    return json.dumps({"status": "after_turn", "next": "Finish this turn now. Wait for a Styx wake event."})
