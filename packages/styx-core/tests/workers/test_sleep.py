from datetime import datetime, timedelta, timezone

import psycopg
import pytest
from styx.config import StyxConfig, load
from styx.sleep import SleepSchedule, mark_activity, phase, read_state
from styx.workers.main import build_worker
from styx.workers.runtime import HandlerResult, insert_pending_task
from styx.workers.sleep_cycle import sleep_tick

NIGHT = datetime(2027, 1, 1, 3, 30, tzinfo=timezone.utc)


def test_window_and_configuration(monkeypatch):
    monkeypatch.setenv("STYX_DATABASE_URL", "unused")
    assert load().sleep is None
    monkeypatch.setenv("STYX_SLEEP", '{"timezone":"Asia/Barnaul","start":"23:00","end":"05:00"}')
    schedule = load().sleep
    assert schedule.night(NIGHT.replace(hour=16)) == "2027-01-01"
    assert schedule.night(NIGHT.replace(hour=21)) == "2027-01-01"
    assert schedule.night(NIGHT.replace(hour=22)) is None
    for bad in [
        '{"timezone":"not/a/zone"}',
        '{"start":"05:00"}',
        '{"idle_before_sleep_minutes":-1}',
        '{"end":"25:00"}',
        "[]",
    ]:
        monkeypatch.setenv("STYX_SLEEP", bad)
        with pytest.raises(ValueError):
            load()


def test_wake_survives_restart_and_is_local(migrated_db):
    config = StyxConfig(database_url=migrated_db, sleep=SleepSchedule(idle_before_sleep_minutes=1))
    with psycopg.connect(migrated_db) as db:
        for a in ("a", "b"):
            db.execute(
                "INSERT INTO memories(agent_id,role,content,kind) VALUES(%s,'user','test','episode')", (a,)
            )
        db.commit()
        sleep_tick(db, config, now=NIGHT)
        assert phase(db, "a", config.sleep, NIGHT) == "sleep"
        mark_activity(db, "a", NIGHT)
    with psycopg.connect(migrated_db) as db:
        later = NIGHT + timedelta(minutes=5)
        sleep_tick(db, config, now=later)
        assert phase(db, "a", config.sleep, NIGHT) == "awake"
        assert phase(db, "a", config.sleep, later) == "rest"
        assert phase(db, "b", config.sleep, later) == "sleep"
        sleep_tick(db, config, now=NIGHT + timedelta(days=1))
        assert phase(db, "a", config.sleep, NIGHT + timedelta(days=1)) == "sleep"


def test_claim_filters_and_priority(migrated_db, monkeypatch):
    from styx import sleep

    now = NIGHT
    monkeypatch.setattr(sleep, "utcnow", lambda: now)
    config = StyxConfig(
        database_url=migrated_db,
        llm_backend="ollama",
        sleep=SleepSchedule(),
        batch_consolidation_enabled=False,
    )
    worker = build_worker(config)
    seen = []

    def capture(task, ctx):
        seen.append(task.task_type)
        return HandlerResult()

    with psycopg.connect(migrated_db) as db:
        db.execute("INSERT INTO memories(agent_id,role,content,kind) VALUES('a','user','hi','episode')")
        db.execute("DELETE FROM llm_tasks")
        for task in ("reinterpret_merge", "usage_classification", "act_residue_reduction"):
            worker.register_handler(task, capture)
            insert_pending_task(db, task_type=task, payload={"agent_id": "a"})
        mark_activity(db, "a", now)
        db.commit()
        assert worker.process_one()
        assert not worker.process_one()
        now += timedelta(minutes=20)
        assert worker.process_one()
        assert not worker.process_one()
        sleep_tick(db, config, now=now)
        assert worker.process_one()
        assert seen == ["act_residue_reduction", "usage_classification", "reinterpret_merge"]


def test_night_commits_boundary_only_after_application_and_catches_up(migrated_db):
    from styx.storage.queries import AgentScopedQueries

    config = StyxConfig(database_url=migrated_db, sleep=SleepSchedule())
    with psycopg.connect(migrated_db) as db:

        def group(at, axis):
            for i in range(3):
                vector = [0.0] * 768
                vector[axis] = 1.0
                mid = AgentScopedQueries(db, "a").insert_memory(
                    role="summary",
                    content=f"note {axis} {i}",
                    kind="note",
                    kind_src="subjective",
                    embedding=vector,
                )
                db.execute("UPDATE memories SET created_at=%s WHERE id=%s", (at, mid))
            db.commit()

        def jobs():
            return db.execute(
                "SELECT status FROM llm_tasks WHERE task_type='memory_daily_consolidation' "
                "ORDER BY created_at"
            ).fetchall()

        group(NIGHT - timedelta(hours=2), 0)
        sleep_tick(db, config, now=NIGHT)
        assert jobs() == [("pending",)]
        assert "through" not in read_state(db, "a")
        mark_activity(db, "a", NIGHT + timedelta(minutes=1))
        db.execute("""UPDATE llm_tasks SET status='done', result='{"skip":true}'
                      WHERE task_type='memory_daily_consolidation'""")
        db.commit()
        sleep_tick(db, config, now=NIGHT + timedelta(minutes=30))
        assert "through" not in read_state(db, "a")
        group(NIGHT + timedelta(hours=12), 1)
        tomorrow = NIGHT + timedelta(days=1)
        sleep_tick(db, config, now=tomorrow)
        assert jobs() == [("done",), ("pending",)]
        assert read_state(db, "a")["through"] == NIGHT.isoformat()
        db.execute("""UPDATE llm_tasks SET status='done', result='{"skip": true}'
                      WHERE task_type='memory_daily_consolidation'""")
        db.commit()
        sleep_tick(db, config, now=tomorrow)
        sleep_tick(db, config, now=tomorrow + timedelta(minutes=15))
        assert read_state(db, "a")["through"] == tomorrow.isoformat()
        assert len(jobs()) == 2
        group(tomorrow + timedelta(hours=4), 2)
        sleep_tick(db, config, now=tomorrow + timedelta(days=10))
        assert len(jobs()) == 3  # Debt older than the usual seven-day horizon.


@pytest.mark.parametrize("skip,interrupt", [(True, False), (False, False), (False, True)])
def test_multichunk_real_worker(migrated_db, monkeypatch, skip, interrupt):
    import json
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from styx import host_model, sleep
    from styx.llm import LLMRateLimiter
    from styx.storage.queries import get_batch_state
    from styx.workers.handlers.dialogue_batch_consolidation import (
        create_dialogue_batch_handler,
    )
    from styx.workers.runtime import LlmWorker
    from styx.workers.sweep.batch_consolidation import (
        BatchSchedulerConfig,
        maybe_schedule,
    )

    current = NIGHT
    monkeypatch.setattr(sleep, "utcnow", lambda: current)
    seconds = 100.0
    monkeypatch.setattr(host_model, "time", SimpleNamespace(monotonic=lambda: seconds))
    config = StyxConfig(database_url=migrated_db, sleep=SleepSchedule())
    broker = host_model.HostModelBroker({"a": "x" * 32})

    def new_worker():
        worker = LlmWorker(
            dsn=migrated_db,
            llm=None,
            rate_limit=LLMRateLimiter(capacity=1, refill_per_second=1),
            host_model_broker=broker,
            host_model_only=True,
            sleep_schedule=config.sleep,
        )
        worker.register_handler("dialogue_batch_consolidation", create_dialogue_batch_handler())
        return worker

    worker = new_worker()
    calls = []
    with psycopg.connect(migrated_db) as db, ThreadPoolExecutor(1) as pool:
        for i in range(50):
            db.execute(
                "INSERT INTO memories(agent_id,role,content,kind,created_at) "
                "VALUES ('a','user',%s,'episode',%s)",
                (str(i) + "x" * 1900, NIGHT - timedelta(seconds=100 - i)),
            )
        db.execute("DELETE FROM llm_tasks")
        db.commit()
        sleep_tick(db, config, now=current)
        assert not maybe_schedule(db, "a", at=current, config=BatchSchedulerConfig(), flush=True)
        db.commit()
        broker.claim("a")
        try:
            future = pool.submit(worker.process_one)
            for i in range(2):
                end = time.monotonic() + 4
                while not future.done():
                    with broker._condition:
                        if (pending := broker._requests.get("a")) and not pending.claimed:
                            break
                    assert time.monotonic() < end
                    time.sleep(0.002)
                if future.done():
                    pytest.fail(f"unexpected completion {future.result()}")
                job = broker.claim("a")
                assert job["task_type"] == "dialogue_batch_consolidation"
                calls.append(job["messages"][1]["content"])
                seconds += 8.5
                if interrupt and not i:
                    mark_activity(db, "a", current)
                    db.commit()
                    broker.wake("a")
                response = {"skip": skip, "vad": {"valence": 0.1, "arousal": 0.2, "dominance": 0.3}}
                response.update({"skip_reason": "synthetic"} if skip else {"summary": f"note {i}"})
                assert broker.complete("a", job["request_id"], "ok", json.dumps(response))
                if interrupt and not i:
                    assert future.result(timeout=4)
                    assert db.execute("SELECT status,retry_count FROM llm_tasks").fetchall() == [
                        ("pending", 0)
                    ]
                    assert not get_batch_state(db, "a")["last_message_created_at"]
                    assert not worker.process_one()
                    worker._close_conn()
                    worker = new_worker()
                    current += timedelta(days=1)
                    sleep_tick(db, config, now=current)
                    broker.claim("a")
                    future = pool.submit(worker.process_one)
            assert future.result(timeout=5)
        finally:
            broker.close()
        assert calls[0] != calls[1]
        assert db.execute(
            "SELECT status,retry_count FROM llm_tasks WHERE task_type='dialogue_batch_consolidation'"
        ).fetchall() == [("done", 0)]
        assert get_batch_state(db, "a")["last_message_created_at"]
        assert (
            db.execute(
                "SELECT count(*) FROM emotional_events WHERE source_kind='peer_signal:batch'"
            ).fetchone()[0]
            == 1
        )
        assert db.execute(
            "SELECT count(*) FROM memories WHERE kind_src='dialogue_batch_consolidation'"
        ).fetchone()[0] == (0 if skip else 2)
        worker._close_conn()


def test_activity_preempts_cluster_scan(migrated_db, monkeypatch):
    from styx.workers import sleep_cycle

    config = StyxConfig(database_url=migrated_db, sleep=SleepSchedule())
    with psycopg.connect(migrated_db) as db:
        db.execute("INSERT INTO memories(agent_id,role,content,kind) VALUES('a','summary','test','note')")
        db.commit()

        def interrupted(conn, agent, **kwargs):
            with psycopg.connect(migrated_db) as user:
                user.execute("SET LOCAL lock_timeout='1s'")
                mark_activity(user, agent, NIGHT)
            from styx.storage.queries import enqueue_llm_task

            enqueue_llm_task(conn, task_type="memory_daily_consolidation", payload={"agent_id": agent})
            return 1

        monkeypatch.setattr(sleep_cycle, "_maybe_run_for_agent", interrupted)
        sleep_tick(db, config, now=NIGHT)
        state = read_state(db, "a")
        assert state["interrupted"] == state["night"]
        assert "planned_until" not in state
        assert not db.execute(
            "SELECT FROM llm_tasks WHERE task_type='memory_daily_consolidation'"
        ).fetchall()


def test_http_wake_and_ready_event_pause(migrated_db, monkeypatch):
    from fastapi.testclient import TestClient
    from styx import sleep
    from styx.http import registry
    from styx.http.app import create_app
    from styx.http.routes import healthz

    monkeypatch.setattr(sleep, "utcnow", lambda: NIGHT)
    monkeypatch.setattr(healthz, "_ping_ollama", lambda *a: True)
    config = StyxConfig(
        database_url=migrated_db,
        sleep=SleepSchedule(),
        embedding_backend="ollama",
        http_token="secret",
        llm_backend="host",
        host_model_tokens={"a": "x" * 32},
    )
    app = create_app(config)
    broker = app.state.host_model_broker
    claims = []

    class Core:
        def cognition_ready_claim(self, **kwargs):
            claims.append(kwargs)
            return {"events": []}

        def cognition_preturn(self, **kwargs):
            from styx.http.routes.cognition import SnapshotReplayConflict

            raise SnapshotReplayConflict("already handled")

        def shutdown(self):
            pass

    with psycopg.connect(migrated_db) as db, TestClient(app) as client:
        # Keep a real dialogue job pending while checking the claim gate.
        db.execute("INSERT INTO memories(agent_id,role,content,kind) VALUES('a','user','test','episode')")
        db.commit()
        sleep_tick(db, config, now=NIGHT)
        registry.register("a", Core())
        headers = {"Authorization": "Bearer secret"}
        path = "/cognition/ready-events/claim"
        ready = {"agent_id": "a", "consumer_id": "host"}
        assert client.post(path, json=ready, headers=headers).json()["events"] == []
        assert not claims
        broker.claim("a")
        assert client.get("/readyz").json()["host_executors_ready"] == 1
        assert client.post("/cognition/preturn", json={"agent_id": "a"}).status_code == 401
        assert phase(db, "a", config.sleep) == "sleep"
        assert broker.revision("a") == 0
        assert client.post("/cognition/preturn", json={"agent_id": "a"}, headers=headers).status_code == 409
        assert phase(db, "a", config.sleep) == "awake"
        assert broker.revision("a") == 1
        assert client.post(path, json=ready, headers=headers).is_success
        assert len(claims) == 1
        registry.unregister("a")


def test_old_overlapping_windows_skip_committed_prefix(migrated_db):
    import uuid
    from types import SimpleNamespace

    from styx.storage.queries import get_batch_state, set_batch_state
    from styx.workers.handlers.dialogue_batch_consolidation import (
        create_dialogue_batch_handler,
    )
    from styx.workers.runtime import HandlerContext, LlmTask

    requests = []

    def chat_json(messages):
        requests.append(messages[1]["content"])
        return {"skip": True, "skip_reason": "synthetic"}

    with psycopg.connect(migrated_db) as db:
        for i, text in enumerate(("covered-entry", "fresh-entry")):
            db.execute(
                "INSERT INTO memories(agent_id,role,content,kind,created_at) "
                "VALUES('a','user',%s,'episode',%s)",
                (text, NIGHT + timedelta(seconds=i)),
            )
        set_batch_state(db, "a", {"last_message_created_at": NIGHT.isoformat()})
        ctx = HandlerContext(
            conn=db, llm=SimpleNamespace(chat_json=chat_json), rate_limit=None, logger=None
        )
        handler = create_dialogue_batch_handler()
        for seconds in (-1, 0, 1):
            task = LlmTask(
                id=uuid.uuid4(),
                task_type="dialogue_batch_consolidation",
                memory_id=None,
                retry_count=0,
                payload={
                    "agent_id": "a",
                    "window_from": None,
                    "window_to": (NIGHT + timedelta(seconds=seconds)).isoformat(),
                    "with_overlap": True,
                },
            )
            handler(task, ctx)
        assert len(requests) == 1
        # The independent 24-hour memory context can include recent history.
        window, context = requests[0].split("memory_context:", 1)
        assert "covered-entry" not in window and "fresh-entry" in window
        assert "[user]: covered-entry" not in context
        assert (
            get_batch_state(db, "a")["last_message_created_at"]
            == (NIGHT + timedelta(seconds=1)).isoformat()
        )


def test_cycle_finishes_after_admission_window_and_stays_finished(migrated_db):
    config = StyxConfig(database_url=migrated_db, sleep=SleepSchedule())
    with psycopg.connect(migrated_db) as db:
        db.execute("INSERT INTO memories(agent_id,role,content,kind) VALUES('a','user','work','episode')")
        db.commit()
        start = NIGHT.replace(hour=4, minute=59)
        sleep_tick(db, config, now=start)
        assert phase(db, "a", config.sleep, start) == "sleep"
        end = start + timedelta(minutes=2)
        db.execute("UPDATE llm_tasks SET status='done', completed_at=%s", (end,))
        db.commit()
        sleep_tick(db, config, now=end, admit=False)
        state = read_state(db,"a")
        assert state["completed"] == start.date().isoformat()
        assert state["last_wake"]["event"] == "sleep_completed"
        assert "notify" not in state
        assert phase(db, "a", config.sleep, end) == "rest"
        sleep_tick(db, config, now=end + timedelta(seconds=2))
        assert read_state(db,"a") == state


def test_chunk_checkpoint_extends_sleep_but_a_stalled_job_does_not(migrated_db):
    config = StyxConfig(database_url=migrated_db, sleep=SleepSchedule())
    with psycopg.connect(migrated_db) as db:
        db.execute("INSERT INTO memories(agent_id,role,content,kind) VALUES('a','user','work','episode')")
        db.commit()
        sleep_tick(db, config, now=NIGHT)
        sleep_tick(db, config, now=NIGHT + timedelta(seconds=3))
        db.execute("""UPDATE llm_tasks SET status='running', result='{"chunks":[{}]}'
                      WHERE task_type='dialogue_batch_consolidation'""")
        db.commit()
        later = NIGHT + timedelta(minutes=11)
        sleep_tick(db, config, now=later)
        assert phase(db, "a", config.sleep, later) == "sleep"
        sleep_tick(db, config, now=later + timedelta(minutes=11))
        state = read_state(db, "a")
        assert state["last_wake"]["event"] == "sleep_failed"
        assert "through" not in state
