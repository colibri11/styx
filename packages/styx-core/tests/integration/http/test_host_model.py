import time
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from fastapi.testclient import TestClient

from styx.config import StyxConfig
from styx.http.app import create_app
from styx.llm import LLMRateLimiter
from styx.workers.main import build_worker
from styx.workers.runtime import HandlerResult, LlmWorker, insert_pending_task


def test_host_model_queue_waits_for_its_agent_and_keeps_retryable_jobs(migrated_db):
    alice_token = "a" * 32
    bob_token = "b" * 32
    app = create_app(StyxConfig(database_url=migrated_db, host_model_tokens={
        "agent-a": alice_token, "agent-b": bob_token,
    }))
    broker = app.state.host_model_broker

    class Fallback:
        def chat_json(self, messages, **kwargs):
            assert messages[0]["content"] == "fallback"
            return {"executor": "fallback"}

    worker = LlmWorker(
        dsn=migrated_db, llm=Fallback(), host_model_broker=broker,
        rate_limit=LLMRateLimiter(capacity=1, refill_per_second=1), host_model_timeout_s=5,
    )
    worker.register_handler("mode-test", lambda task, ctx: HandlerResult(result=ctx.llm.chat_json(
        [{"role": "user", "content": task.payload["text"]}], json_schema={"type": "object"},
    )))
    with psycopg.connect(migrated_db) as conn:
        job_a = insert_pending_task(conn, task_type="mode-test", payload={"agent_id": "agent-a", "text": "private-a"})
        job_b = insert_pending_task(conn, task_type="mode-test", payload={"agent_id": "agent-b", "text": "private-b"})
        fallback_job = insert_pending_task(conn, task_type="mode-test", payload={"agent_id": "local", "text": "fallback"})

        def state(job):
            return conn.execute("SELECT status,retry_count,result FROM llm_tasks WHERE id=%s", (job,)).fetchone()

        with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as executor:
            def post(path, agent, token, **extra):
                return client.post(f"/model/host/{path}", json={"agent_id": agent, **extra},
                                   headers={"X-Styx-Model-Token": token})

            assert worker.process_one()
            assert state(fallback_job) == ("done", 0, {"executor": "fallback"})
            assert not worker.process_one()
            assert post("claim", "agent-a", bob_token).status_code == 403
            assert post("claim", "agent-a", alice_token).json()["request"] is None
            future = executor.submit(worker.process_one)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                request = post("claim", "agent-a", alice_token).json()["request"]
                if request is not None:
                    break
                time.sleep(.01)
            else:
                pytest.fail("worker did not dispatch host generation")
            assert request["messages"][0]["content"] == "private-a"
            assert post("claim", "agent-b", bob_token).json()["request"] is None
            assert post("complete", "agent-b", bob_token, request_id=request["request_id"],
                        status="ok", text='{"executor":"wrong"}').status_code == 409
            assert post("complete", "agent-a", alice_token, request_id=request["request_id"],
                        status="retry").status_code == 200
            assert future.result(timeout=3)
            assert state(job_a) == ("pending", 0, None)
            assert state(job_b) == ("pending", 0, None)
            future = executor.submit(worker.process_one)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                request = post("claim", "agent-b", bob_token).json()["request"]
                if request is not None:
                    break
                time.sleep(.01)
            else:
                pytest.fail("worker did not dispatch the other agent's request")
            assert request["messages"][0]["content"] == "private-b"
            complete = {"request_id": request["request_id"], "status": "ok", "text": '{"executor":"host"}'}
            assert post("complete", "agent-b", bob_token, **complete).status_code == 200
            assert future.result(timeout=3)
            assert post("complete", "agent-b", bob_token, **complete).status_code == 409
            assert state(job_b) == ("done", 0, {"executor": "host"})


@pytest.mark.parametrize(("reply", "code"), [
    ({"status": "retry"}, None),
    ({"status": "ok", "text": '{"no_residue":true,"reason":"probe","residues":[]}'}, None),
    ({"status": "invalid"}, "host_output_rejected"),
    ({"status": "ok", "text": "not-json"}, "host_output_not_json"),
    ({"status": "ok", "text": "{}"}, "reducer_schema_mismatch"),
])
def test_host_reducer_outcomes(migrated_db, monkeypatch, reply, code):
    monkeypatch.setenv("STYX_DATABASE_URL", migrated_db)
    token = "c" * 32
    config = StyxConfig(database_url=migrated_db, llm_backend="host", llm_timeout_s=5,
                        host_model_tokens={"agent": token})
    app = create_app(config)
    worker = build_worker(config, broker=app.state.host_model_broker)
    headers = {"X-Styx-Model-Token": token}
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as executor:
        assert client.post("/context/bootstrap", json={"agent_id": "agent"}).status_code == 200
        committed = client.post("/cognition/commit", json={
            "agent_id": "agent", "host_key": "host-model-test", "user_message": "question",
            "assistant_response": "bounded response",
        })
        assert committed.status_code == 200, committed.text
        job = committed.json()["reduction_task_id"]
        # Committing dialogue can also enqueue importance jobs. Isolate the reducer.
        with psycopg.connect(migrated_db) as conn:
            conn.execute("UPDATE llm_tasks SET status='done' WHERE id<>%s AND status='pending'", (job,))
        assert not worker.process_one()
        claim_url = "/model/host/claim"
        assert client.post(claim_url, headers=headers, json={"agent_id": "agent"}).status_code == 200
        future = executor.submit(worker.process_one)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            request = client.post(claim_url, headers=headers, json={"agent_id": "agent"}).json()["request"]
            if request is not None:
                break
            time.sleep(.01)
        else:
            pytest.fail("reducer did not dispatch generation")
        assert request["json_schema"]
        assert "finalized_act_evidence" in request["messages"][1]["content"]
        response = client.post("/model/host/complete", headers=headers, json={
            "agent_id": "agent", "request_id": request["request_id"], **reply,
        })
        assert response.status_code == 200
        assert future.result(timeout=3)
        retry = reply["status"] == "retry"
        outcome = "pending" if retry else ("terminal_failure" if code else "no_residue")
        with psycopg.connect(migrated_db) as conn:
            assert conn.execute(
                "SELECT status,retry_count FROM llm_tasks WHERE id=%s", (job,),
            ).fetchone() == ("pending" if retry else "done", 0)
            assert conn.execute(
                "SELECT status,attempt_count,last_error_code FROM cognitive_act_reductions "
                "WHERE task_id=%s", (job,),
            ).fetchone() == (outcome, 0 if retry else 1, code)

        if code:
            child = client.post("/cognition/commit", json={
                "agent_id": "agent", "host_key": "next", "parent_host_key": "host-model-test",
                "user_message": "question", "assistant_response": "bounded response",
            })
            assert child.status_code == 200, child.text
            child_job = child.json()["reduction_task_id"]
            with psycopg.connect(migrated_db) as conn:
                conn.execute("UPDATE llm_tasks SET status='done' WHERE id<>%s AND status='pending'",
                             (child_job,))
            # No executor reply is supplied for the child.
            assert worker.process_one()
            with psycopg.connect(migrated_db) as conn:
                assert conn.execute(
                    "SELECT status,attempt_count,last_error_code FROM cognitive_act_reductions "
                    "WHERE task_id=%s", (child_job,),
                ).fetchone() == ("terminal_failure", 1, "parent_terminal_failure")
        assert client.post("/agent/shutdown", json={"agent_id": "agent"}).status_code == 204


@pytest.mark.parametrize(("status", "text", "error"), [
    ("invalid", "private", "Host model rejected structured output"),
    ("ok", '{"skip":true,"skip_reason":"brief"}\n{}', "schema_mismatch: unparsed_or_multiple stage=broker"),
    ("ok", '{"skip":null}', "schema_mismatch: skip_null stage=core"),
    ("invalid", "skip_missing", "schema_mismatch: skip_missing stage=hermes"),
])
def test_importance_broker_routes_recovery_and_only_accepts_fixed_errors(migrated_db, status, text, error):
    from styx import importance_contract as contract
    from styx import sleep
    from styx.host_model import HostModelBroker
    from styx.workers.sleep_cycle import sleep_tick

    broker = HostModelBroker({"a": "test"})
    config = StyxConfig(
        database_url=migrated_db, llm_backend="host", host_model_tokens=broker.tokens,
        sleep=sleep.SleepSchedule(), batch_consolidation_enabled=False,
        memory_consolidation_enabled=False, reinterpret_enabled=False,
    )
    worker = build_worker(config, broker=broker)
    with psycopg.connect(migrated_db, autocommit=True) as conn, ThreadPoolExecutor(1) as pool:
        conn.execute("INSERT INTO memories(agent_id,role,kind,content) VALUES('a','user','episode','private')")
        conn.execute("UPDATE llm_tasks SET status='failed',error='schema_mismatch: skip_missing stage=core'")
        sleep_tick(conn, config, now=sleep.utcnow().replace(hour=3, minute=30))
        assert broker.claim("a") is None
        future = pool.submit(worker.process_one)
        for _ in range(200):
            req = broker.claim("a")
            if req:
                break
            time.sleep(0.01)
        else:
            broker.close()
            pytest.fail("no recovery request")
        assert req["task_type"] == contract.TASK and req["json_schema"] == contract.SCHEMA
        assert broker.complete("a", req["request_id"], status, text)
        assert future.result(timeout=3)
        assert conn.execute(
            "SELECT status,error,result FROM llm_tasks WHERE task_type=%s", (contract.RETRY,),
        ).fetchone() == ("failed", error, None)
        assert not worker.process_one()
    worker._close_conn()
