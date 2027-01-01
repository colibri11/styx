import json
from types import SimpleNamespace

import pytest
from gateway import session_context
from styx_hermes import sleep
from styx_hermes._profile import profile_key
from styx_hermes.providers.memory import StyxMemoryProvider


@pytest.mark.parametrize(
    "result", ["sleep_completed", "sleep_failed", "cancelled", "denied", "missing_route", "other"]
)
def test_wake_target_is_captured_from_callers_session(monkeypatch, result):
    home = profile_key()
    calls = []
    delivered = []
    ctx = SimpleNamespace(
        _manager=SimpleNamespace(has_gateway_message_injector=True),
        inject_message=lambda text, session_key: delivered.append((session_key, text)) or True,
        _gateway_injection_allowed=lambda: result != "denied",
    )
    client = SimpleNamespace(
        base_url="http://localhost",
        request_sleep=lambda *a: calls.append(a) or {"ticket": "opaque"},
        claim_sleep_wake=lambda *a: {"status": result},
        close=lambda: None,
    )
    client.wake_client = lambda: client
    monkeypatch.setattr(sleep, "_hosts", {})
    sleep.bind_host(ctx)
    provider = StyxMemoryProvider()
    assert "styx_request_sleep" in {tool["name"] for tool in provider.get_tool_schemas()}
    provider._hermes_home, provider._agent_id, provider._client = home, "agent", client
    provider._sleep_session_id = "chat"
    threads = []
    monkeypatch.setattr(
        sleep,
        "threading",
        SimpleNamespace(Thread=lambda **kw: SimpleNamespace(start=lambda: threads.append(kw))),
    )
    monkeypatch.setattr(sleep, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    tokens = session_context.set_session_vars(
        session_id="other" if result == "other" else "chat",
        session_key="" if result == "missing_route" else "agent:main:test",
    )
    try:
        answer = json.loads(
            provider.handle_tool_call(
                "styx_request_sleep",
                {"resume_intent": "finish work", "session_key": "injected", "reason": "private"},
            )
        )
    finally:
        session_context.clear_session_vars(tokens)
    if result in ("missing_route", "denied", "other"):
        assert answer.get("error")
        assert not calls and not threads
        return
    assert answer["status"] == "after_turn"
    assert calls == [("agent", "chat", "finish work", "private")]
    assert sleep.keep_executor((home, "agent", client.base_url))
    (thread,) = threads
    thread["target"](*thread["args"])
    assert not sleep.keep_executor((home, "agent", client.base_url))
    assert delivered == ([] if result == "cancelled" else [("agent:main:test", "Styx: " + result)])


def test_hermes_live_injector_honours_profile_and_permission(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    manager = PluginManager(scope_key=str(tmp_path), owner_home=tmp_path)
    ctx = PluginContext(PluginManifest(name="styx"), manager)
    monkeypatch.setattr(sleep, "_hosts", {})
    sleep.bind_host(ctx)
    assert not sleep._can_route(ctx)
    delivered = []
    manager.set_gateway_message_injector(object(), lambda **kw: delivered.append(kw) or True)
    assert sleep._can_route(ctx)
    assert not ctx._gateway_injection_allowed()
    (tmp_path / "config.yaml").write_text(
        "plugins:\n  entries:\n    styx:\n      allow_gateway_injection: true\n"
    )
    assert ctx._gateway_injection_allowed()
    monkeypatch.setattr(sleep, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    client = SimpleNamespace(claim_sleep_wake=lambda *a: {"status": "sleep_completed"}, close=lambda: None)
    sleep._wait(client, ctx, (str(tmp_path.resolve()), "agent", "url"), "chat", "agent:main:test", "ticket")
    assert delivered == [
        {
            "session_key": "agent:main:test",
            "plugin_home": tmp_path.resolve(),
            "content": "Styx: sleep_completed",
            "plugin_id": "styx",
        }
    ]
    manager._cli_ref = object()
    assert not sleep._can_route(ctx)
