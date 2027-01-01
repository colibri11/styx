import json
from types import SimpleNamespace

from styx_hermes.host_model import _execute


def test_hermes_host_model_uses_structured_call_for_bound_agent():
    calls = []
    schema = {"type": "object"}

    def complete_structured(**kwargs):
        assert kwargs["purpose"] == "styx.memory"
        assert kwargs["instructions"] == "extraction instructions"
        assert kwargs["input"] == [{"type": "text", "text": "bounded evidence"}]
        assert kwargs["json_schema"] == schema
        assert "provider" not in kwargs and "model" not in kwargs
        return SimpleNamespace(parsed={"valid": True}, text="")

    def post(url, **kwargs):
        calls.append((url, kwargs["json"]))
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    _execute(SimpleNamespace(post=post), "http://styx.test", "styx-agent",
             SimpleNamespace(complete_structured=complete_structured), {
                 "request_id": "request", "json_schema": schema, "timeout_s": 10,
                 "messages": [
                     {"role": "system", "content": "extraction instructions"},
                     {"role": "user", "content": "bounded evidence"},
                 ],
             })
    [(url, result)] = calls
    assert url == "http://styx.test/model/host/complete"
    assert result["agent_id"] == "styx-agent"
    assert result["request_id"] == "request"
    assert result["status"] == "ok"
    assert json.loads(result["text"]) == {"valid": True}


def _run_reduction(monkeypatch, replies, *, evidence=True, timeout=10):
    from agent.plugin_llm import _parse_structured_text
    from styx.workers.handlers.act_residue import ActCoordinates, _act_residue_json_schema
    from styx_hermes import host_model

    coords = ActCoordinates(frozenset({"text"} if evidence else ()), frozenset(),
                            frozenset(), frozenset())
    schema = _act_residue_json_schema(coords)
    calls, posts = [], []
    clock = [0]
    monkeypatch.setattr(host_model, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def complete_structured(**kwargs):
        calls.append(kwargs)
        clock[0] += 2
        reply = replies[len(calls) - 1]
        if isinstance(reply, Exception):
            raise reply
        parsed, _ = _parse_structured_text(
            text=reply, json_mode=kwargs["json_mode"], json_schema=kwargs["json_schema"],
        )
        return SimpleNamespace(parsed=parsed, text=reply)

    def post(url, **kwargs):
        posts.append(kwargs["json"])
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    _execute(SimpleNamespace(post=post), "http://styx.test", "agent",
             SimpleNamespace(complete_structured=complete_structured), {
                 "request_id": "r", "json_schema": schema, "timeout_s": timeout,
                 "messages": [{"role": "system", "content": "reduce"},
                              {"role": "user", "content": "test"}],
             })
    [result] = posts
    return calls, result


def test_corrects_string_with_real_hermes_parser(monkeypatch, caplog):
    valid = '{"no_residue":true,"reason":"probe","residues":[]}'
    calls, result = _run_reduction(monkeypatch, ['"private-response"', valid])
    first, second = calls
    assert first["timeout"] == 9 and second["timeout"] == 7
    assert first["input"] == second["input"]
    assert first["json_schema"] == second["json_schema"]
    assert second["instructions"].startswith("reduce")
    assert "exactly one JSON object" in second["instructions"]
    assert "private-response" not in str(calls) + caplog.text + str(result)
    assert "root=string" in caplog.text
    assert result["status"] == "ok" and json.loads(result["text"]) == json.loads(valid)


def test_invalid_twice_is_terminal_even_for_quoted_object(monkeypatch):
    quoted = json.dumps('{"no_residue":true,"reason":"probe","residues":[]}')
    calls, result = _run_reduction(monkeypatch, ["bad JSON", quoted])
    assert len(calls) == 2
    assert result == {"agent_id": "agent", "request_id": "r", "status": "invalid"}


def test_reason_length_is_validated_again(monkeypatch, caplog):
    def answer(length):
        return json.dumps(dict(no_residue=True, reason="x" * length, residues=[]))

    for evidence in (True, False):
        caplog.clear()
        calls, result = _run_reduction(monkeypatch, [answer(241), answer(240)], evidence=evidence)
        assert len(calls) == 2 and result["status"] == "ok"
        assert "root=object path=$.reason" in caplog.text
    calls, result = _run_reduction(monkeypatch, [answer(240)])
    assert len(calls) == 1 and result["status"] == "ok"


def test_no_correction_for_unrelated_errors(monkeypatch):
    for error, status in [(ValueError("configuration"), "invalid"), (TimeoutError(), "retry")]:
        calls, result = _run_reduction(monkeypatch, [error])
        assert len(calls) == 1 and result["status"] == status


def test_no_correction_after_deadline(monkeypatch):
    calls, result = _run_reduction(monkeypatch, ['"bad"'], timeout=3)
    assert len(calls) == 1 and result["status"] == "invalid"


def test_registered_routing_only_for_own_tasks():
    from styx_hermes import plugin
    registered = {}
    ctx = SimpleNamespace(
        register_auxiliary_task=lambda key, **spec: registered.update({key: spec}),
        register_hook=lambda *args: None,
    )
    plugin.register(ctx)
    assert registered["styx_dialogue"]["inherit_from"] == "styx_memory"
    assert registered["styx_reduction"]["inherit_from"] == "styx_memory"
    calls = []
    llm = SimpleNamespace(complete_structured=lambda **kw: (
        calls.append(kw) or SimpleNamespace(parsed={"ok": True})
    ))
    client = SimpleNamespace(post=lambda *a, **kw: SimpleNamespace(
        status_code=200, raise_for_status=lambda: None))
    for typ in ["dialogue_batch_consolidation", "act_residue_reduction", "untrusted", None]:
        _execute(client, "http://localhost", "a", llm, {
            "request_id": "r", "json_schema": None, "timeout_s": 20,
            "messages": [], "task_type": typ,
        })
    assert [kw["task"] for kw in calls] == [
        "styx_dialogue", "styx_reduction", "styx_memory", "styx_memory",
    ]


def test_standalone_uses_one_bound_profile_without_chat(monkeypatch):
    from styx_hermes import host_model
    from hermes_cli import env_loader
    import sys

    captured = []
    env = {"STYX_HOST_EXECUTOR":"standalone", "STYX_HOST_MODEL_TOKEN":"token",
           "STYX_DAEMON_URL":"http://localhost/"}
    monkeypatch.setattr(host_model, "profile_value", env.get)
    monkeypatch.setattr(host_model, "profile_key", lambda: "home")
    monkeypatch.setattr(env_loader, "load_hermes_dotenv", lambda: None)
    monkeypatch.setattr(host_model, "_profile_llm", lambda: "llm")
    monkeypatch.setattr(host_model, "_poll", lambda *a, **kw: captured.append((a,kw)))
    monkeypatch.setattr(sys, "argv", ["styx-hermes-executor", "--agent-id", "bound"])
    host_model.start_for_turn(None, "unused")
    host_model.main()
    assert captured == [((("home", "bound", "http://localhost"), "llm", "token"), {"standalone":True})]
