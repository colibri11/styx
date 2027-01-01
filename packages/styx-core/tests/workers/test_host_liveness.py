import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from styx import host_model as hm


def wait_for_job(broker, future, agent="a"):
    end = time.monotonic() + 2
    while not future.done():
        with broker._condition:
            if agent in broker._requests:
                return broker.claim(agent)
        assert time.monotonic() < end
        time.sleep(0.001)
    future.result()
    pytest.fail("unexpected completion")


@pytest.mark.parametrize("delays", [(4.9, 1), (5, 1), (5.1, 1), (8.5, 12, 7)])
def test_serial_requests_without_extra_polls(monkeypatch, delays):
    now = 100.0
    monkeypatch.setattr(hm, "time", SimpleNamespace(monotonic=lambda: now))
    broker = hm.HostModelBroker({"a": "a", "b": "b"})
    client = hm.HostChatClient(broker, "a", 60)
    broker.claim("a")
    broker.claim("b")
    with ThreadPoolExecutor(1) as pool:
        try:
            for delay in delays:
                future = pool.submit(client.chat_json, [])
                job = wait_for_job(broker, future)
                now += delay
                assert "a" in broker.ready_agents()
                assert "a" not in broker.available_agents()
                with pytest.raises(hm.HostModelUnavailable, match="busy"):
                    client.chat_json([])
                assert not broker.complete("b", job["request_id"], "ok", "{}")
                assert broker.complete("a", job["request_id"], "ok", '{"ok":true}')
                assert future.result(timeout=1) == {"ok": True}
            assert broker.available_agents() == ["a"]
            now += 6
            assert not broker.complete("a", job["request_id"], "ok", "{}")
            assert not broker.ready_agents()
        finally:
            broker.close()


@pytest.mark.parametrize("cause", ["retry", "deadline", "close", "invalid", "json"])
def test_executor_outcomes(monkeypatch, cause):
    now = 100.0
    monkeypatch.setattr(hm, "time", SimpleNamespace(monotonic=lambda: now))
    broker = hm.HostModelBroker({"a": "a"})
    broker.claim("a")
    with ThreadPoolExecutor(1) as pool:
        try:
            future = pool.submit(hm.HostChatClient(broker, "a", 30).chat_json, [])
            job = wait_for_job(broker, future)
            now += 30 if cause == "deadline" else 9
            if cause == "close":
                broker.close()
            status = cause if cause in ("retry", "invalid") else "ok"
            assert broker.complete("a", job["request_id"], status, "x") == (
                cause not in ("deadline", "close")
            )
            if cause == "deadline":
                assert not broker.ready_agents()
                broker.close()
            with pytest.raises(
                {"invalid": hm.HostOutputRejected, "json": hm.HostOutputNotJson}.get(
                    cause, hm.HostModelUnavailable
                )
            ):
                future.result(timeout=1)
            if cause == "retry":
                broker.claim("a")
                assert not broker.ready_agents()
                now += 5
                assert broker.ready_agents() == ["a"]
            if cause in ("close", "deadline"):
                broker.claim("a")
                assert not broker.ready_agents()
        finally:
            broker.close()


def test_independent_profiles_and_busy_readiness(monkeypatch):
    from fastapi.testclient import TestClient
    from styx.config import StyxConfig
    from styx.http.app import create_app
    from styx.http.routes import healthz

    now = 100.0
    monkeypatch.setattr(hm, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(healthz, "_ping_ollama", lambda *a: True)
    app = create_app(
        StyxConfig(
            database_url="unused",
            llm_backend="host",
            embedding_backend="ollama",
            host_model_tokens={"a": "a" * 32, "b": "b" * 32},
        )
    )
    broker = app.state.host_model_broker
    with TestClient(app) as http, ThreadPoolExecutor(2) as pool:
        try:
            jobs = {}
            for agent in ("a", "b"):
                broker.claim(agent)
                future = pool.submit(hm.HostChatClient(broker, agent, 30).chat_json, [])
                jobs[agent] = future, wait_for_job(broker, future, agent)["request_id"]
            now += 1
            assert broker.complete("b", jobs["b"][1], "ok", "{}")
            assert jobs["b"][0].result(timeout=1) == {}
            now += 8
            assert not broker.complete("b", jobs["a"][1], "ok", "{}")
            assert not broker.complete("a", "unknown", "ok", "{}")
            assert (
                http.post(
                    "/model/host/claim", json={"agent_id": "b"}, headers={"X-Styx-Model-Token": "a" * 32}
                ).status_code
                == 403
            )
            assert broker.available_agents() == []
            assert http.get("/readyz").json()["host_executors_ready"] == 1
            assert http.get("/readyz").is_success
            assert broker.complete("a", jobs["a"][1], "ok", "{}")
            assert jobs["a"][0].result(timeout=1) == {}
            now += 6
            assert http.get("/readyz").status_code == 503
        finally:
            broker.close()


def test_wake_cancels_only_unclaimed_background_job():
    broker = hm.HostModelBroker({"a": "a"})
    broker.claim("a")
    revision = broker.revision("a")
    client = hm.HostChatClient(broker, "a", 10, "reinterpret_merge", revision)
    with ThreadPoolExecutor(1) as pool:
        try:
            future = pool.submit(client.chat_json, [])
            end = time.monotonic() + 2
            while not broker._requests:
                assert time.monotonic() < end
                time.sleep(0.001)
            broker.wake("a")
            assert not broker.claim("a")
            with pytest.raises(hm.HostModelUnavailable, match="interrupted"):
                future.result(timeout=1)
            with pytest.raises(hm.HostModelUnavailable, match="interrupted"):
                client.chat_json([])
        finally:
            broker.close()
