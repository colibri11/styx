"""Run Styx inference in the Hermes profile that owns the memory."""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time

import requests
from jsonschema import ValidationError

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


_CORRECTION = (
    "The previous response failed schema validation. Return exactly one JSON object "
    "with no_residue, reason and residues. Start with { and end with }. "
    "Do not quote or escape the whole object. No Markdown or commentary. "
    "Follow the schema, including the length limit on reason."
)


def _is_reduction_schema(schema) -> bool:
    if not isinstance(schema, dict):
        return False
    # The evidence-free variant has just the no_residue branch.
    branches = schema.get("oneOf", [schema])
    return isinstance(branches, list) and bool(branches) and all(
        isinstance(branch, dict) and branch.get("type") == "object"
        and set(branch.get("required", ())) == {"no_residue", "reason", "residues"}
        for branch in branches
    )


def _json_type(value) -> str:
    return {
        str: "string", dict: "object", list: "array", bool: "boolean",
        int: "number", float: "number", type(None): "null",
    }.get(type(value), "unknown")


def _complete(llm, instructions: str, user_input: str, schema, timeout_s: float) -> str | None:
    deadline = time.monotonic() + timeout_s - 1  # reserve the completion POST
    reduction = _is_reduction_schema(schema)
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if attempt and remaining < 0.1:
            break
        path = "$"
        try:
            result = llm.complete_structured(
                instructions=instructions or "Return one JSON value.",
                input=[{"type": "text", "text": user_input}],
                json_schema=schema, json_mode=schema is None,
                purpose="styx.memory", timeout=max(0.1, remaining),
            )
        except ValueError as exc:
            # Hermes wraps schema failures. Other ValueErrors can be request errors.
            error = exc.__cause__
            if not reduction or not isinstance(error, ValidationError):
                raise
            # jsonschema may select a nested oneOf error as the best match.
            while error.parent is not None:
                error = error.parent
            root_type = _json_type(error.instance) if not error.path else "unknown"
            # A oneOf failure wraps errors from both branches. Report a field
            # only when the failing constraint identifies it unambiguously.
            if any(e.validator == "maxLength" and list(e.path) == ["reason"]
                   for e in [error, *error.context]):
                path = "$.reason"
                root_type = "object"
            category = "schema"
        else:
            root = result.parsed
            if not reduction or isinstance(root, dict):
                return json.dumps(root, ensure_ascii=False) if root is not None else result.text
            # Hermes also returns unparseable text with parsed=None.
            category = "unparsed" if root is None else "schema"
            root_type = _json_type(root) if root is not None else "unknown"

        # Never log validation messages, instance values or model-supplied paths.
        log.warning("Reduction output rejected category=%s root=%s path=%s attempt=%d",
                    category, root_type, path, attempt + 1)
        if not attempt:
            instructions += "\n\n" + _CORRECTION
    return None


def _execute(client: requests.Session, base_url: str, agent_id: str, llm, request: dict) -> None:
    messages = request["messages"]
    instructions = "\n\n".join(message["content"] for message in messages if message["role"] == "system")
    user_input = "\n\n".join(message["content"] for message in messages if message["role"] == "user")
    payload = {"agent_id": agent_id, "request_id": request["request_id"], "status": "retry"}
    try:
        text = _complete(llm, instructions, user_input, request["json_schema"], request["timeout_s"])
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
