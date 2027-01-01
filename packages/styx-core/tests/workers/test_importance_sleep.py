"""A rejected importance score never replays the act or gets unlimited attempts."""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import psycopg
import pytest
from styx import importance_contract as contract
from styx import sleep
from styx.config import StyxConfig
from styx.host_model import HostModelUnavailable
from styx.workers.main import build_worker
from styx.workers.sleep_cycle import sleep_tick

NIGHT = datetime(2027, 1, 1, 3, 30, tzinfo=UTC)
SCORE = {
    "skip": False,
    "importance_score": 0.77,
    "rationale": "specific",
    "signals": {
        "has_specific_facts": True,
        "self_reference": False,
        "emotional_weight": 0.1,
        "declarative": True,
        "abstraction_level": "concrete",
    },
}
SKIP = {"skip": True, "skip_reason": "brief"}


@pytest.fixture
def setup(migrated_db, monkeypatch):
    monkeypatch.setattr(sleep, "utcnow", lambda: NIGHT)
    cfg = StyxConfig(
        database_url=migrated_db,
        llm_backend="ollama",
        sleep=sleep.SleepSchedule(),
        batch_consolidation_enabled=False,
        memory_consolidation_enabled=False,
        causal_forgetting_enabled=False,
        relation_decay_enabled=False,
        reinterpret_enabled=False,
    )
    worker = build_worker(cfg)
    worker._llm = Mock()
    with psycopg.connect(migrated_db, autocommit=True) as db:
        yield db, cfg, worker, worker._llm.chat_json
    worker._close_conn()


def add(db):
    return db.execute(
        "INSERT INTO memories(agent_id,role,content,kind) VALUES ('a','user','private','episode') RETURNING id"
    ).fetchone()[0]


def score(db, mid):
    return db.execute("SELECT importance_final FROM memories WHERE id=%s", (mid,)).fetchone()[0]


def jobs(db):
    return db.execute("SELECT task_type,status FROM llm_tasks ORDER BY created_at").fetchall()


@pytest.mark.parametrize(
    "answer,final,status",
    [
        (SCORE, 0.77, "done"),
        (SKIP, None, "done"),
        ({"skip": None}, None, "failed"),
        (HostModelUnavailable("deadline"), None, "failed"),
    ],
)
def test_one_recovery_preserves_failure_and_does_not_block_neighbors(setup, answer, final, status, caplog):
    db, cfg, worker, chat = setup
    mid = add(db)
    neighbor = add(db)
    chat.side_effect = [{"skip": "private"}, SCORE, answer]
    assert worker.process_one() and worker.process_one()
    assert not worker.process_one()
    assert score(db, mid) is None
    assert score(db, neighbor) == pytest.approx(0.77)
    assert chat.call_count == 2
    assert "private" not in caplog.text
    original = db.execute(
        "SELECT id, error, retry_count, result FROM llm_tasks WHERE memory_id=%s", (mid,)
    ).fetchone()
    assert original[1:] == ("schema_mismatch: skip_type_string stage=core", 1, None)
    sleep_tick(db, cfg, now=NIGHT)
    sleep_tick(db, cfg, now=NIGHT)
    assert jobs(db)[-1] == (contract.RETRY, "pending")
    assert worker.process_one()
    for day in (0, 1):
        now = NIGHT + timedelta(days=day)
        sleep_tick(db, cfg, now=now)
        assert sleep.read_state(db, "a")["completed"] == now.date().isoformat()
        assert not worker.process_one()
    assert jobs(db) == [(contract.TASK, "failed"), (contract.TASK, "done"), (contract.RETRY, status)]
    assert (
        db.execute(
            "SELECT id,error,retry_count,result FROM llm_tasks WHERE id=%s", (original[0],)
        ).fetchone()
        == original
    )
    assert db.execute(
        "SELECT payload->>'retry_of' FROM llm_tasks WHERE task_type=%s", (contract.RETRY,)
    ).fetchone() == (str(original[0]),)
    assert score(db, mid) == (pytest.approx(final) if final else None)
    assert chat.call_count == 3
    assert all(
        c.kwargs["json_schema"] == contract.SCHEMA and c.kwargs["max_attempts"] == 1
        for c in chat.call_args_list
    )


def test_only_one_legacy_rejection_per_cycle_and_no_stale_overwrite(setup):
    db, cfg, worker, chat = setup
    add(db)
    newest = add(db)
    db.execute(
        "UPDATE llm_tasks SET status='failed',error='schema_mismatch: skip должен быть bool, получено None'"
    )
    sleep_tick(db, cfg, now=NIGHT)
    assert len(jobs(db)) == 3

    def concurrent_score(**kwargs):
        db.execute("UPDATE memories SET importance_final=0.31 WHERE id=%s", (newest,))
        return SCORE

    chat.side_effect = concurrent_score
    assert worker.process_one()
    sleep_tick(db, cfg, now=NIGHT)
    assert not worker.process_one()
    assert chat.call_count == 1
    assert score(db, newest) == pytest.approx(0.31)
    assert jobs(db)[-1] == (contract.RETRY, "done")
    sleep_tick(db, cfg, now=NIGHT + timedelta(days=1))
    assert jobs(db)[-1] == (contract.RETRY, "pending")


@pytest.mark.parametrize("interrupted", [True, False])
def test_unclaimed_work_expires_safely(setup, interrupted):
    db, cfg, worker, chat = setup
    add(db)
    chat.return_value = {}
    assert worker.process_one()
    sleep_tick(db, cfg, now=NIGHT)
    assert len(jobs(db)) == 2
    if interrupted:
        sleep.mark_activity(db, "a", NIGHT)
    else:
        sleep_tick(db, cfg, now=NIGHT + timedelta(seconds=16))
        assert sleep.read_state(db, "a")["completed"] == NIGHT.date().isoformat()
    assert jobs(db) == [(contract.TASK, "failed")]
    assert not worker.process_one()
    assert chat.call_count == 1


def test_new_content_with_legitimate_skip_prevents_recovery(setup):
    db, cfg, worker, chat = setup
    mid = add(db)
    chat.side_effect = [{}, SKIP]
    assert worker.process_one()
    db.execute("UPDATE memories SET content='changed' WHERE id=%s", (mid,))
    assert worker.process_one()
    sleep_tick(db, cfg, now=NIGHT)
    assert not worker.process_one()
    assert score(db, mid) is None and chat.call_count == 2
    assert jobs(db) == [(contract.TASK, "failed"), (contract.TASK, "done")]


@pytest.mark.parametrize("mode", ["restart", "stale"])
def test_claimed_recovery_is_never_replayed_after_worker_loss(setup, mode):
    db, cfg, worker, chat = setup
    add(db)
    chat.return_value = {}
    assert worker.process_one()
    sleep_tick(db, cfg, now=NIGHT)
    assert worker._claim_next(worker._conn).task_type == contract.RETRY
    if mode == "restart":
        assert worker._reset_running_on_startup() == 1
    else:
        db.execute("UPDATE llm_tasks SET started_at=now()-interval '1 day' WHERE status='running'")
        assert worker.reap_stale_running() == 1
    sleep_tick(db, cfg, now=NIGHT)
    sleep_tick(db, cfg, now=NIGHT + timedelta(days=1))
    assert not worker.process_one()
    assert jobs(db) == [(contract.TASK, "failed"), (contract.RETRY, "failed")]
    assert chat.call_count == 1


def test_rescore_checks_current_status_before_spending(setup):
    db, cfg, worker, chat = setup
    mid = add(db)
    chat.return_value = {}
    assert worker.process_one()
    sleep_tick(db, cfg, now=NIGHT)
    db.execute("UPDATE memories SET importance_final=0.12 WHERE id=%s", (mid,))
    assert worker.process_one()
    assert chat.call_count == 1
    assert score(db, mid) == pytest.approx(0.12)
    assert jobs(db) == [(contract.TASK, "failed"), (contract.RETRY, "done")]


def test_sleep_disabled_does_not_claim_recovery_and_provider_errors_are_private(setup, caplog):
    db, cfg, worker, chat = setup
    add(db)
    chat.side_effect = RuntimeError("private")
    assert worker.process_one()
    assert "private" not in caplog.text
    assert db.execute("SELECT error FROM llm_tasks").fetchone() == ("importance provider error",)
    sleep_tick(db, cfg, now=NIGHT)
    assert jobs(db) == [(contract.TASK, "failed")]
    add(db)
    chat.side_effect = None
    chat.return_value = {}
    assert worker.process_one()
    sleep_tick(db, cfg, now=NIGHT + timedelta(days=1))
    assert jobs(db)[-1] == (contract.RETRY, "pending")
    worker._schedule = None
    assert not worker.process_one()
    assert chat.call_count == 2


def test_voluntary_sleep_resumes_after_optional_failure(setup):
    db, cfg, worker, chat = setup
    add(db)
    chat.return_value = {}
    assert worker.process_one()
    noon = NIGHT.replace(hour=12)
    state = sleep.read_state(db, "a", lock=True)
    request = {"ticket": "t", "session": "s", "resume_intent": "continue"}
    sleep.begin(state, "manual:t", noon, request)
    sleep.save_state(db, "a", state)
    sleep_tick(db, cfg, now=noon, admit=False)
    assert worker.process_one()
    sleep_tick(db, cfg, now=noon, admit=False)
    state = sleep.read_state(db, "a")
    assert state["notify"]["ticket"] == "t"
    assert state["last_wake"]["event"] == "sleep_completed"
    assert jobs(db) == [(contract.TASK, "failed"), (contract.RETRY, "failed")]
