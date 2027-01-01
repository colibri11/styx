"""Contract tests for the fenced Hermes ``pre_llm_call`` transport."""

from __future__ import annotations

import inspect
import json
import uuid
from types import SimpleNamespace

import pytest

from styx_hermes import _agent_session
from styx_hermes.client import StyxCoreClient
from styx_hermes.engine import post_llm_hook, pre_llm_hook


class _CaptureClient:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    def cognition_preturn(self, agent_id: str, **kwargs):
        self.calls.append((agent_id, kwargs))
        if self.error is not None:
            raise self.error
        return {
            "messages": [],
            "line_version": 9,
            "snapshot_token": "snapshot-9",
            "system_prompt_addition": (
                "<styx-cognitive-continuity>{}</styx-cognitive-continuity>"
            ),
        }


@pytest.fixture(autouse=True)
def _clear_session():
    _agent_session.clear_session()
    yield
    _agent_session.clear_session()


def test_pre_llm_hook_injects_canonical_envelope_and_remembers_fence() -> None:
    client = _CaptureClient()
    _agent_session.set_session("agent-a", client)

    result = pre_llm_hook.on_pre_llm_call(
        session_id="session-1",
        turn_id="turn-1",
        user_message="current event",
        model="model-x",
        platform="cli",
        is_first_turn=True,
    )

    assert result == {
        "context": (
            "<styx-cognitive-continuity>{}</styx-cognitive-continuity>"
        )
    }
    agent_id, payload = client.calls[0]
    assert agent_id == "agent-a"
    assert payload["messages"] == [{"role": "user", "content": "current event"}]
    assert payload["query"] == "current event"
    assert payload["host_key"] == "hermes:session-1:turn-1"
    assert payload["parent_host_key"] is None
    assert payload["extra"]["current_event"] == {
        "turn_id": "turn-1",
        "is_first_turn": True,
    }
    parent, snapshot = _agent_session.declare_act(
        "session-1", "hermes:session-1:turn-1"
    )
    assert parent is None
    assert snapshot == "snapshot-9"


@pytest.mark.parametrize("first,second", [("b", "c"), ("c", "b")])
def test_overlapping_turns_keep_parent_and_snapshot_from_preturn(first, second):
    class Client(_CaptureClient):
        def cognition_preturn(self, agent_id, **kwargs):
            result = super().cognition_preturn(agent_id, **kwargs)
            result["snapshot_token"] = "snapshot-" + kwargs["host_key"]
            return result

    client = Client()
    _agent_session.set_session("agent-a", client)
    _agent_session.declare_act("s", "hermes:s:a")
    for turn in ("b", "c"):
        pre_llm_hook.on_pre_llm_call(session_id="s", turn_id=turn, user_message="choose")
    for turn in (first, second):
        key = "hermes:s:" + turn
        assert _agent_session.predecessor_act_key("s", key) == "hermes:s:a"
        expected = ("hermes:s:a", "snapshot-" + key)
        assert _agent_session.declare_act("s", key) == expected
        assert _agent_session.declare_act("s", key) == expected


def test_pre_llm_hook_forwards_normalized_host_conversation() -> None:
    client = _CaptureClient()
    _agent_session.set_session("agent-a", client)
    pre_llm_hook.on_pre_llm_call(
        session_id="session-1",
        turn_id="turn-1",
        user_message="current event",
        conversation_history=[
            {"role": "system", "content": "rules"},
            {"role": "user", "content": [{"type": "text", "text": "question"}]},
            {
                "role": "tool",
                "name": "read",
                "tool_call_id": "call-1",
                "content": "result",
            },
        ],
    )

    assert client.calls[0][1]["messages"] == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "question"},
        {
            "role": "tool", "content": "result", "name": "read",
            "tool_call_id": "call-1",
        },
    ]


def test_pre_llm_hook_bounds_current_event_metadata() -> None:
    client = _CaptureClient()
    _agent_session.set_session("agent-a", client)
    extra = {f"field-{index}": "x" * 10_000 for index in range(100)}

    pre_llm_hook.on_pre_llm_call(
        session_id="s", user_message="q", **extra
    )

    event = client.calls[0][1]["extra"]["current_event"]
    assert len(event) <= pre_llm_hook._MAX_CURRENT_EVENT_FIELDS
    assert all(
        not isinstance(value, str)
        or len(value) <= pre_llm_hook._MAX_CURRENT_EVENT_TEXT
        for value in event.values()
    )


def test_pre_llm_hook_is_fail_open() -> None:
    client = _CaptureClient(error=RuntimeError("down"))
    _agent_session.set_session("agent-a", client)
    assert pre_llm_hook.on_pre_llm_call(user_message="q") is None


def test_spill_budget_does_not_use_another_sessions_window(monkeypatch) -> None:
    from agent.subagent_lifecycle import bind_subagent_parent
    from hermes_cli import config

    from agent.hook_output_spill import get_spill_config

    # Hermes 1.0.2 has a fixed default, 1.1.2 scales it by the live window.
    fallback = 8_000 if "default_max_chars" in inspect.signature(get_spill_config).parameters else 10_000
    monkeypatch.setattr(config, "load_config", lambda: {})
    agent = SimpleNamespace(
        session_id="other", context_compressor=SimpleNamespace(context_length=128_000),
    )
    with bind_subagent_parent(agent):
        assert pre_llm_hook._hermes_prompt_limit("session-1") == fallback
    assert pre_llm_hook._hermes_prompt_limit("session-1") == fallback
    monkeypatch.setattr(config, "load_config", lambda: {
        "hooks": {"output_spill": {"enabled": False}},
    })
    assert pre_llm_hook._hermes_prompt_limit("session-1") is None


@pytest.mark.parametrize("window, override, limit", [
    (8192, None, 8_000),
    (128_000, None, 16_000),
    (128_000, 10_000, 10_000),
    (8192, 16_000, 16_000),
])
def test_hermes_request_carries_the_complete_rendered_envelope(
    window, override, limit, monkeypatch, tmp_path,
) -> None:
    from agent.subagent_lifecycle import bind_subagent_parent
    from agent.turn_context import _collect_pre_llm_call_context, build_api_messages
    from hermes_cli import config, lifecycle
    from styx.storage.cognition import build_system_prompt_addition

    from agent.hook_output_spill import get_spill_config

    if override is None and "default_max_chars" not in inspect.signature(get_spill_config).parameters:
        limit = 10_000
    spill_config = {"directory": str(tmp_path)}
    if override is not None:
        spill_config["max_chars"] = override
    monkeypatch.setattr(config, "load_config", lambda: {
        "hooks": {"output_spill": spill_config}
    })
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **kwargs: [
        pre_llm_hook.on_pre_llm_call(**kwargs)
    ])
    carrier = "решение|" + "я" * 5_980 + "|сохранить"
    will = {
        "formed": True,
        "projection_status": "ready",
        "projection_available": True,
        "carrier_text": carrier,
        "root_count": 2,
    }
    observations = [
        {"observation_id": str(uuid.uuid4()), "content": f"итог {index}: " + "с" * 220}
        for index in range(4)
    ]
    traces = [
        {
            "memory_id": str(uuid.uuid4()),
            "role": "constraint",
            "kind": "decision",
            "content": f'{index}: "факт"\n' + "ц" * 580,
        }
        for index in range(8)
    ]
    rendered = []

    class CoreClient(StyxCoreClient):
        def _post(self, path, payload, **kwargs):
            assert path == "/cognition/preturn"
            assert payload["prompt_max_chars"] == (limit if limit < 16_000 else None)
            rendered.append(build_system_prompt_addition(
                will=will, pending=observations, traces=traces, cognitive_posture={},
                prompt_max_chars=payload["prompt_max_chars"],
            ))
            return {"snapshot_token": "snapshot", "system_prompt_addition": rendered[0]}

    _agent_session.set_session("agent-a", CoreClient(token=""))
    agent = SimpleNamespace(
        session_id="session-1", model="test-model", _current_turn_timestamp=0,
        context_compressor=SimpleNamespace(context_length=window),
        _copy_reasoning_content_for_api=lambda *_: None,
        _should_sanitize_tool_calls=lambda: False, ephemeral_system_prompt="",
    )
    messages = [{"role": "user", "content": "Продолжим"}]
    with bind_subagent_parent(agent):
        context = _collect_pre_llm_call_context(
            agent, effective_task_id="task", turn_id="turn-1",
            original_user_message="Продолжим", messages=messages, conversation_history=[],
        )
    wire, _ = build_api_messages(
        agent, messages, current_turn_user_idx=0, ext_prefetch_cache="",
        plugin_user_context=context, active_system_prompt="",
        **({"moa_config": None} if "moa_config" in inspect.signature(build_api_messages).parameters else {}),
    )

    assert len(rendered) == 1
    assert len(rendered[0]) <= limit
    assert wire == [{"role": "user", "content": "Продолжим\n\n" + rendered[0]}]
    assert not list(tmp_path.rglob("*.txt"))
    body = json.loads(rendered[0].splitlines()[1])
    projection = body["technical_projection"]
    if limit == 8_000:
        # The complete carrier and observations cannot fit together.
        assert projection["projection_available"] is False
        assert projection["carrier_unavailable_reason"] == "complete_carrier_exceeds_prompt_budget"
        assert projection["carrier_text"] == ""
    else:
        assert projection["carrier_text"] == carrier
    assert [item["observation_id"] for item in body["observations"]] == [
        item["observation_id"] for item in observations
    ]
    delivered_ids = [item["memory_id"] for item in body["reconstructed_subjective_traces"]]
    assert delivered_ids == [item["memory_id"] for item in traces[:len(delivered_ids)]]
    if limit == 8_000:
        assert not delivered_ids
    elif limit < 16_000:
        assert 0 < len(delivered_ids) < len(traces)
    else:
        assert len(delivered_ids) == len(traces)
    assert _agent_session.declare_act("session-1", "hermes:session-1:turn-1")[1] == "snapshot"


def test_oversized_response_from_old_core_does_not_ack_snapshot(monkeypatch, caplog) -> None:
    class OldCore(_CaptureClient):
        def cognition_preturn(self, agent_id, **kwargs):
            return {"snapshot_token": "unseen", "system_prompt_addition": "x" * 10_001}

    monkeypatch.setattr(pre_llm_hook, "_hermes_prompt_limit", lambda session_id: 10_000)
    _agent_session.set_session("agent-a", OldCore())

    result = pre_llm_hook.on_pre_llm_call(
        session_id="session-1", turn_id="turn-1", user_message="q",
    )

    assert result is None
    assert "hooks.output_spill.max_chars" in caplog.text
    assert _agent_session.declare_act("session-1", "hermes:session-1:turn-1") == (None, None)


def test_pre_llm_hook_without_session_is_noop() -> None:
    assert pre_llm_hook.on_pre_llm_call(user_message="q") is None


def test_minimal_hermes_lifecycle_shares_one_fence_and_host_identity() -> None:
    class LifecycleClient(_CaptureClient):
        def __init__(self) -> None:
            super().__init__()
            self.commits: list[dict] = []

        def cognition_commit(self, agent_id: str, **kwargs):
            assert agent_id == "agent-a"
            self.commits.append(kwargs)
            return {"committed": True, "duplicate": False}

    client = LifecycleClient()
    _agent_session.set_session("agent-a", client)
    history = [{"role": "user", "content": "current"}]
    assert pre_llm_hook.on_pre_llm_call(
        session_id="session-1",
        turn_id="turn-1",
        user_message="current",
        conversation_history=history,
    ) is not None
    post_llm_hook.on_post_llm_call(
        session_id="session-1",
        turn_id="turn-1",
        user_message="current",
        assistant_response="answer",
        conversation_history=history + [
            {"role": "assistant", "content": "answer"}
        ],
    )

    assert len(client.calls) == 1
    assert len(client.commits) == 1
    assert client.commits[0]["host_key"] == "hermes:session-1:turn-1"
    assert client.calls[0][1]["host_key"] == client.commits[0]["host_key"]
    assert client.commits[0]["snapshot_token"] == "snapshot-9"
    assert client.commits[0]["parent_host_key"] is None


def test_second_preturn_names_the_declared_predecessor() -> None:
    client = _CaptureClient()
    _agent_session.set_session("agent-a", client)
    first_key = "hermes:session-1:turn-1"
    assert _agent_session.declare_act("session-1", first_key) == (None, None)

    pre_llm_hook.on_pre_llm_call(
        session_id="session-1",
        turn_id="turn-2",
        user_message="next",
    )

    assert client.calls[0][1]["parent_host_key"] == first_key


def test_pre_llm_hook_without_turn_id_omits_physical_host_key() -> None:
    client = _CaptureClient()
    _agent_session.set_session("agent-a", client)

    pre_llm_hook.on_pre_llm_call(session_id="session-1", user_message="q")

    assert client.calls[0][1]["host_key"] is None
