"""Offline transport probe with Hermes' own structured parser and Styx HTTP routes."""

import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from styx import importance_contract as contract
from styx.host_model import HostChatClient, HostModelBroker
from styx.http.routes.host_model import router
from styx.llm import OllamaTerminalError
from styx.workers.handlers import importance
from styx.workers.runtime import HandlerContext, LlmTask
from styx_hermes.host_model import _execute

FIELDS = {
    "importance_score": 0.82,
    "rationale": "example",
    "signals": {
        "has_specific_facts": True,
        "self_reference": True,
        "emotional_weight": 0.1,
        "declarative": True,
        "abstraction_level": "concrete",
    },
}
GOOD = json.dumps(dict(FIELDS, skip=False))
SKIP = json.dumps({"skip": True, "skip_reason": "brief"})


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (json.dumps(FIELDS), "skip_missing"),
        (json.dumps(dict(FIELDS, skip=None)), "skip_null"),
        (json.dumps(dict(FIELDS, skip="false")), "skip_type_string"),
        (json.dumps(dict(FIELDS, skip=0)), "skip_type_number"),
        (json.dumps(dict(FIELDS, skip="private")), "skip_type_string"),
        (json.dumps(dict(FIELDS, skip=False, rationale=None)), "invalid_fields"),
        (json.dumps({"result": FIELDS}), "skip_missing"),
        (GOOD + "\n{}", "unparsed_or_multiple"),
        ("```json\n" + GOOD + "\n```\n```json\n" + SKIP + "\n```", "unparsed_or_multiple"),
        ("```json\n" + GOOD + "\n```", "score"),
        (GOOD, "score"),
        (SKIP, "skip"),
    ],
)
def test_importance_transport(monkeypatch, reply, expected):
    from agent.plugin_llm import _parse_structured_text

    app = FastAPI()
    app.include_router(router)
    broker = app.state.host_model_broker = HostModelBroker({"a": "test"})
    task = LlmTask(uuid.uuid4(), contract.TASK, uuid.uuid4(), {}, 0, "a")
    ctx = HandlerContext(None, HostChatClient(broker, "a", 5, task.task_type), Mock(), logging.getLogger())
    memory = SimpleNamespace(
        created_at="2027-01-01", kind="episode", importance_provisional=0.5, content="private"
    )
    write = Mock()
    monkeypatch.setattr(importance, "worker_load_memory", lambda *_: memory)
    monkeypatch.setattr(importance, "worker_update_importance_final", write)
    posts = []

    def complete(**kwargs):
        parsed, _ = _parse_structured_text(
            text=reply,
            json_mode=kwargs["json_mode"],
            json_schema=kwargs["json_schema"],
        )
        return SimpleNamespace(text=reply, parsed=parsed)

    llm = SimpleNamespace(complete_structured=Mock(side_effect=complete))
    with TestClient(app, headers={"X-Styx-Model-Token": "test"}) as client, ThreadPoolExecutor(1) as pool:

        def claim():
            return client.post("/model/host/claim", json={"agent_id": "a"}).json()["request"]

        def send(url, **kw):
            posts.append(kw["json"])
            return client.post(url, json=kw["json"])

        assert claim() is None
        future = pool.submit(importance.create_importance_handler(), task, ctx)
        for _ in range(100):
            req = claim()
            if req:
                break
            time.sleep(0.005)
        assert req
        _execute(SimpleNamespace(post=send), "http://testserver", "a", llm, req)
        llm.complete_structured.assert_called_once()
        args = llm.complete_structured.call_args.kwargs
        assert args["task"] == "styx_importance"
        assert args["json_schema"] == contract.SCHEMA and not args["json_mode"]
        [post] = posts
        if expected in ("score", "skip"):
            assert future.result().skipped_by_llm == (expected == "skip")
            assert post["status"] == "ok"
        else:
            with pytest.raises(OllamaTerminalError) as exc:
                future.result()
            assert str(exc.value) == f"schema_mismatch: {expected} stage=hermes"
            assert post["status"] == "invalid" and post["text"] == expected
        if expected == "score":
            write.assert_called_once_with(None, task.memory_id, 0.82)
        else:
            write.assert_not_called()


def test_adapter_detects_changed_flag_without_echoing_the_reply():
    session = Mock()
    llm = Mock()
    llm.complete_structured.return_value = SimpleNamespace(text=GOOD, parsed=json.loads(SKIP))
    _execute(
        session,
        "http://testserver",
        "a",
        llm,
        {
            "request_id": "test",
            "task_type": contract.TASK,
            "json_schema": contract.SCHEMA,
            "timeout_s": 10,
            "messages": [{"role": "user", "content": "private"}],
        },
    )
    session.post.assert_called_once()
    body = session.post.call_args.kwargs["json"]
    assert body["status"] == "invalid" and body["text"] == "skip_changed"
