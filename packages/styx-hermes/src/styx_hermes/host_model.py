"""Run Styx inference in the Hermes profile that owns the memory."""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time

import requests

from styx_hermes import _agent_session
from styx_hermes._profile import profile_key, profile_value

log = logging.getLogger(__name__)
_lock = threading.Lock()
_executors: dict[tuple[str, str, str], threading.Thread] = {}


def start_for_turn(llm, session_id: str) -> None:
    token = profile_value("STYX_HOST_MODEL_TOKEN")
    if not token:
        return
    binding = _agent_session.get_session(session_id)
    home = profile_key()
    if not binding or home is None:
        return
    agent_id, client = binding
    key = home, agent_id, client.base_url
    with _lock:
        if key in _executors:
            return
        context = contextvars.copy_context()
        thread = threading.Thread(
            target=context.run, args=(_poll, key, llm, token), daemon=True,
            name="styx-host-model",
        )
        _executors[key] = thread
        thread.start()


def _poll(key: tuple[str, str, str], llm, token: str) -> None:
    home, agent_id, base_url = key
    refused = False
    try:
        with requests.Session() as client:
            client.headers["X-Styx-Model-Token"] = token
            while _agent_session.has_binding(home, agent_id, base_url):
                try:
                    response = client.post(
                        f"{base_url}/model/host/claim", json={"agent_id": agent_id},
                        timeout=3, allow_redirects=False,
                    )
                    if response.status_code in (401, 403, 404):
                        if not refused:
                            log.warning("Styx host model executor was not accepted by the daemon")
                        refused = True
                        time.sleep(5)
                        continue
                    response.raise_for_status()
                    refused = False
                    request = response.json()["request"]
                    if request is not None:
                        _execute(client, base_url, agent_id, llm, request)
                except (requests.RequestException, ValueError, KeyError):
                    log.debug("Styx host model handoff unavailable")
                time.sleep(1.0)
    finally:
        with _lock:
            _executors.pop(key, None)


def _execute(client: requests.Session, base_url: str, agent_id: str, llm, request: dict) -> None:
    messages = request["messages"]
    instructions = "\n\n".join(message["content"] for message in messages if message["role"] == "system")
    user_input = "\n\n".join(message["content"] for message in messages if message["role"] == "user")
    payload = {"agent_id": agent_id, "request_id": request["request_id"], "status": "retry"}
    try:
        result = llm.complete_structured(
            instructions=instructions or "Return one JSON value.",
            input=[{"type": "text", "text": user_input}],
            json_schema=request["json_schema"],
            json_mode=request["json_schema"] is None,
            purpose="styx.memory", timeout=max(0.1, request["timeout_s"] - 1),
        )
        text = json.dumps(result.parsed, ensure_ascii=False) if result.parsed is not None else result.text
        if isinstance(text, str) and len(text) <= 131072:
            payload.update(status="ok", text=text)
        else:
            payload.update(status="invalid")
    except ValueError:
        payload.update(status="invalid")
    except Exception:
        log.debug("Hermes model call for Styx failed")
    response = client.post(
        f"{base_url}/model/host/complete", json=payload, timeout=3, allow_redirects=False,
    )
    if response.status_code != 409:
        response.raise_for_status()
