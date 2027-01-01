"""Run Styx inference in the Hermes profile that owns the memory."""

from __future__ import annotations

import argparse
import contextvars
import json
import logging
import threading
import time

import requests
from jsonschema import ValidationError
from styx import importance_contract as importance

from styx_hermes import _agent_session
from styx_hermes._profile import profile_key, profile_value

log = logging.getLogger(__name__)
_lock = threading.Lock()
_executors: dict[tuple[str, str, str], threading.Thread] = {}


# Only local, explicitly registered keys can be passed to the host.
TASKS = {
    importance.TASK: ("styx_importance", "Importance scoring"),
    "usage_classification": ("styx_usage", "Memory usage classification"),
    "dialogue_batch_consolidation": ("styx_dialogue", "Dialogue summaries"),
    "memory_daily_consolidation": ("styx_consolidation", "Daily memory consolidation"),
    "reinterpret_merge": ("styx_reinterpret", "Memory reinterpretation"),
    "act_residue_reduction": ("styx_reduction", "Cognitive act reduction"),
    "affect": ("styx_affect", "Emotional transitions"),
}


def register_tasks(ctx) -> bool:
    register = getattr(ctx, "register_auxiliary_task", None)
    if not callable(register):
        return False
    register("styx_memory", display_name="Styx · Memory", description="Default for Styx tasks")
    for key, title in TASKS.values():
        register(key, display_name=f"Styx · {title}", description=title, inherit_from="styx_memory")
    return True


def start_for_turn(llm, session_id: str, *, routed: bool = True) -> None:
    if profile_value("STYX_HOST_EXECUTOR") == "standalone":
        return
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
            target=context.run, args=(_poll, key, llm, token, routed), daemon=True,
            name="styx-host-model",
        )
        _executors[key] = thread
        thread.start()


def _poll(key: tuple[str, str, str], llm, token: str, routed: bool = True,
          *, standalone: bool = False) -> None:
    home, agent_id, base_url = key
    from styx_hermes.sleep import keep_executor

    refused = False
    try:
        with requests.Session() as client:
            client.headers["X-Styx-Model-Token"] = token
            while standalone or _agent_session.has_binding(home, agent_id, base_url) or keep_executor(key):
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
                        _execute(client, base_url, agent_id, llm, request, routed=routed)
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


class _ImportanceRejected(ValueError):
    """A fixed code only. Never serialize a ValidationError or the offending value."""


def _check_importance_reply(result) -> None:
    parsed = result.parsed
    text = getattr(result, "text", None)
    if text:
        try:
            original = importance.single_value(text)
        except importance.InvalidReply:
            raise _ImportanceRejected("unparsed_or_multiple") from None
        if (importance.skip_issue(original) != importance.skip_issue(parsed)
                or (isinstance(original, dict) and isinstance(parsed, dict)
                    and isinstance(original.get("skip"), bool)
                    and original["skip"] is not parsed.get("skip"))):
            raise _ImportanceRejected("skip_changed")
    if issue := importance.skip_issue(parsed):
        raise _ImportanceRejected(issue)


def _complete(llm, instructions: str, user_input: str, schema, timeout_s: float, task=None,
              *, scoring=False) -> str | None:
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
                **({"task": task} if task else {}),
            )
        except ValueError as exc:
            # Hermes wraps schema failures. Other ValueErrors can be request errors.
            error = exc.__cause__
            if scoring and isinstance(error, ValidationError):
                while error.parent is not None:
                    error = error.parent
                issue = importance.skip_issue(error.instance) if not error.path else None
                raise _ImportanceRejected(issue or "invalid_fields") from None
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
            if scoring:
                _check_importance_reply(result)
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


def _execute(client: requests.Session, base_url: str, agent_id: str, llm, request: dict, *, routed: bool = True) -> None:
    messages = request["messages"]
    instructions = "\n\n".join(message["content"] for message in messages if message["role"] == "system")
    user_input = "\n\n".join(message["content"] for message in messages if message["role"] == "user")
    payload = {"agent_id": agent_id, "request_id": request["request_id"], "status": "retry"}
    try:
        slot = TASKS.get(request.get("task_type"), ("styx_memory", ""))[0] if routed else None
        text = _complete(
            llm, instructions, user_input, request["json_schema"], request["timeout_s"], slot,
            scoring=request.get("task_type") == importance.TASK,
        )
        if isinstance(text, str) and len(text) <= 131072:
            payload.update(status="ok", text=text)
        else:
            payload.update(status="invalid")
    except _ImportanceRejected as exc:
        payload.update(status="invalid", text=str(exc))
    except ValueError:
        payload.update(status="invalid")
    except Exception:
        log.debug("Hermes model call for Styx failed")
    response = client.post(
        f"{base_url}/model/host/complete", json=payload, timeout=3, allow_redirects=False,
    )
    if response.status_code != 409:
        response.raise_for_status()


def _profile_llm():
    """Use the installed plugin's own identity and policy, even without a session."""
    from agent.plugin_llm import PluginLlm
    from hermes_cli.plugins import get_plugin_auxiliary_tasks

    owners = [row["plugin"] for row in get_plugin_auxiliary_tasks()
              if row["key"] == "styx_memory"]
    if len(owners) != 1 or owners[0].split("/")[-1] != "styx":
        raise SystemExit("Enable the Styx plugin in this Hermes profile first")
    return PluginLlm(plugin_id=owners[0])


def main() -> None:
    """Long-lived executor for one profile. No conversational agent or synthetic turns."""
    parser = argparse.ArgumentParser(description="Serve Styx memory jobs from one Hermes profile")
    parser.add_argument("--agent-id", required=True)
    args = parser.parse_args()
    from styx_hermes._hermes_path import ensure_on_path

    ensure_on_path()
    from hermes_cli.env_loader import load_hermes_dotenv
    from styx_hermes._profile import profile_config

    load_hermes_dotenv()
    home = profile_key()
    token = profile_value("STYX_HOST_MODEL_TOKEN")
    url = profile_value("STYX_DAEMON_URL") or profile_config().get("daemon_url")
    if not home or not token or not url or not args.agent_id.strip():
        parser.error("A bound profile, agent ID, daemon URL and STYX_HOST_MODEL_TOKEN are required")
    if profile_value("STYX_HOST_EXECUTOR") != "standalone":
        parser.error("Set STYX_HOST_EXECUTOR=standalone for both Hermes and this executor")
    _poll((home, args.agent_id, url.rstrip("/")), _profile_llm(), token, standalone=True)
