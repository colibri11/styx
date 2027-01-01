# ruff: noqa: F811  -- pytest injects the imported stack fixture by name
import json
import uuid
from dataclasses import replace
from datetime import timedelta

import psycopg
import pytest
from styx import sleep, sleep_need, turn_state
from styx.emotional.state import EmotionalVector
from styx.http import registry
from styx.storage.act_reduction import ActReductionConflict, _model_visible_snapshot
from styx.workers.sleep_cycle import sleep_tick
from styx_cognition_fixture import _Embedding, stack  # noqa: F401


def bootstrap(client, enabled=True):
    agent = "agent-" + uuid.uuid4().hex
    config = replace(client.app.state.config, sleep=sleep.SleepSchedule() if enabled else None)
    client.app.state.config = config
    initialized = client.post("/agent/initialize", json={"agent_id": agent, "session_id": "chat"})
    assert initialized.is_success, initialized.text
    assert ("styx_request_sleep" in [t["name"] for t in initialized.json()["tools"]]) == enabled
    registry.get(agent).core._embedding = _Embedding()
    return config, {"agent_id": agent, "session_id": "chat"}


def pre(client, scope, key):
    response = client.post(
        "/cognition/preturn",
        json={
            **scope,
            "host_key": key,
            "messages": [],
            "query": "continue",
            "platform": "hermes" if key else "openclaw",
        },
    )
    assert response.is_success, response.text
    return response.json()


def need(preturn):
    return json.loads(preturn["system_prompt_addition"].splitlines()[1])["cognitive_posture"][
        "internal_needs"
    ]["sleep"]


def test_disabled(stack):
    client, _ = stack
    _, scope = bootstrap(client, False)
    assert "internal_needs" not in pre(client, scope, "start")["system_prompt_addition"]
    assert client.post("/sleep/request", json={**scope, "resume_intent": "test"}).status_code == 409


@pytest.mark.parametrize("host", ["hermes", "openclaw"])
@pytest.mark.parametrize("end", ["completed", "user", "timeout", "failed"])
def test_bound_daytime_sleep(stack, monkeypatch, host, end):
    client, dsn = stack
    config, scope = bootstrap(client)
    agent = scope["agent_id"]
    day = sleep.utcnow().replace(hour=15, minute=0)
    monkeypatch.setattr(sleep, "utcnow", lambda: day)
    snapshot = pre(client, scope, "turn1" if host == "hermes" else None)
    assert need(snapshot)["intensity"] == 0
    intent = "check the second test"
    request = {**scope, "resume_intent": intent, "reason": "many decisions"}
    assert client.post("/sleep/request", json={**request, "session_id": "wrong"}).status_code == 409
    assert client.post("/sleep/request", json={**request, "session_key": "other"}).status_code == 422
    res = client.post("/sleep/request", json=request)
    assert res.is_success, res.text
    assert client.post("/sleep/request", json=request).status_code == 409
    wake = {**scope, "ticket": res.json()["ticket"]}

    def poll(**kwargs):
        out = client.post("/sleep/wake", json={**wake, **kwargs})
        assert out.is_success, out.text
        return out.json()["status"]

    assert poll() == "waiting"
    with psycopg.connect(dsn) as db:
        assert sleep.phase(db, agent, config.sleep) == "awake"
        kwargs = (
            {"snapshot_token": snapshot["snapshot_token"]}
            if host == "hermes"
            else {"snapshot_policy": "latest_session", "parent_policy": "latest_session"}
        )
        body = {
            **scope,
            **kwargs,
            "host_key": "turn1",
            "user_message": "continue",
            "assistant_response": "recorded",
            "platform": host,
        }
        turn_state.observe(agent, now=day)
        out = client.post("/cognition/commit", json=body)
        assert out.is_success, out.text
        assert client.post("/cognition/commit", json=body).json()["duplicate"]
        assert sleep.read_state(db, agent)["load"]["acts"] == 1
        assert sleep.phase(db, agent, config.sleep) == "sleep"
        db.commit()
        if end == "user":
            interrupted = need(pre(client, scope, "new"))
            assert interrupted["last_sleep"]["event"] == "sleep_interrupted"
            assert "resume_intent" not in interrupted
            assert "interrupted_sleep" in interrupted["causes"]
            assert poll() == "cancelled"
            assert sleep.read_state(db, agent)["interrupted_cycles"] == 1
            return
        if end == "timeout":
            sleep_tick(db, config, now=day + timedelta(minutes=20))
            assert poll() == "sleep_failed"
            assert "through" not in sleep.read_state(db, agent)
            return
        status = "failed" if end == "failed" else "done"
        db.execute("UPDATE llm_tasks SET status=%s, completed_at=%s", (status, day + timedelta(seconds=1)))
        db.commit()
        sleep_tick(db, config, now=day + timedelta(seconds=3))
        if end == "failed":
            assert poll() == "sleep_failed"
            assert "through" not in sleep.read_state(db, agent)
            return
        assert poll() == "waiting"
        db.execute("UPDATE llm_tasks SET status='done', completed_at=%s", (day + timedelta(seconds=7),))

        db.commit()
        sleep_tick(db, config, now=day + timedelta(seconds=8))
        assert poll(session_id="other") == "cancelled"
        assert poll(agent_id="stranger") == "cancelled"
        assert not db.execute("SELECT 1 FROM consolidation_state WHERE key='sleep:stranger'").fetchone()
        assert poll() == "sleep_completed"
        assert poll() == "cancelled"
        assert sleep.phase(db, agent, config.sleep) != "sleep"
        waking = pre(client, scope, "wake")
        assert need(waking)["resume_intent"] == intent
        _model_visible_snapshot(waking)
        with pytest.raises(ActReductionConflict):
            _model_visible_snapshot(
                {
                    "system_prompt_addition": waking["system_prompt_addition"].replace(
                        '"resume_intent"', '"ticket"'
                    )
                }
            )
        assert need(waking)["last_sleep"] == {
            "event": "sleep_completed",
            "duration_seconds": 8,
            "recovery": 1.0,
        }
        assert pre(client, scope, "wake") == waking
        assert client.post("/sleep/request", json=request).status_code == 409
        assert intent not in pre(client, scope, "next")["system_prompt_addition"]


def test_pressure_uses_both_signs_and_does_not_feed_back(stack):
    client, dsn = stack
    config, scope = bootstrap(client)
    agent = scope["agent_id"]
    now = sleep.utcnow()
    from styx.emotional.state import append_emotional_event, append_emotional_transition

    with psycopg.connect(dsn) as db:
        state = {}

        def read():
            return sleep_need.project(db, agent, state, config.sleep, now + timedelta(minutes=1), [], None)

        assert read()["intensity"] == 0
        cause = {
            "status": "active",
            "cause_active": True,
            "intensity": 0.95,
            "confidence": 1.0,
            "cause_class": "conflicting_signals",
            "lease_expires_at": (now + timedelta(minutes=1)).isoformat(),
        }
        tense = sleep_need.project(db, agent, state, config.sleep, now, [cause], None)
        assert "unresolved_tension" in tense["causes"]
        assert tense["intensity"] > 0
        assert (
            sleep_need.project(db, agent, state, config.sleep, now + timedelta(minutes=2), [cause], None)[
                "intensity"
            ]
            == 0
        )
        for i in range(35):
            sleep_need.record_act(state, now, 8000, 3)
        tired = read()
        assert tired["intensity"] > 0.85
        signal = EmotionalVector(0.2, 0.4, 0.0)
        for i in range(2):
            written = append_emotional_event(
                db,
                agent,
                source_kind="test",
                source_ref=str(i),
                idempotency_key=str(i),
                signal=signal,
                intensity=0.9,
                confidence=1.0,
            )
            append_emotional_transition(
                db,
                agent,
                EmotionalVector(0.2 if not i else -0.2, 0.1, 0.0),
                event_id=written.event.id,
                intensity=0.9,
                confidence=1.0,
            )
        assert read()["intensity"] > tired["intensity"]
        assert read() == read()
        assert sleep_need.modulate(signal, read()).valence > 0
        sleep_need.recover(db, agent, state, now + timedelta(seconds=10), 0.5)
        partial = read()
        assert 0 < partial["intensity"] < tired["intensity"]
        sleep_need.recover(db, agent, state, now + timedelta(seconds=20), 1.0)
        assert read()["intensity"] == 0


@pytest.mark.parametrize("same_call", [True, False])
def test_openclaw_long_turn_requires_the_exact_call(stack, same_call):
    client, dsn = stack
    config, scope = bootstrap(client)
    agent = scope["agent_id"]
    pre(client, scope, None)
    with psycopg.connect(dsn) as db:
        db.execute(
            "UPDATE cognitive_snapshots SET lease_expires_at=clock_timestamp() WHERE agent_id=%s", (agent,)
        )
        db.commit()
        res = client.post(
            "/sleep/request",
            json={**scope, "tool_event_id": "exact", "resume_intent": "finish token=private"},
        )
        assert res.is_success, res.text
        assert "private" not in str(sleep.read_state(db, agent))
        wake = {**scope, "ticket": res.json()["ticket"]}
        body = {
            **scope,
            "host_key": "durable",
            "user_message": "continue",
            "platform": "openclaw",
            "snapshot_policy": "latest_session",
            "parent_policy": "latest_session",
            "tool_events": [
                {
                    "name": "styx_request_sleep",
                    "tool_event_id": "exact" if same_call else "wrong",
                    "kind": "call",
                }
            ],
        }
        response = client.post("/cognition/commit", json=body)
        assert response.is_success, response.text
        assert db.execute(
            "SELECT used_by_act_id FROM cognitive_snapshots WHERE agent_id=%s", (agent,)
        ).fetchone() == (None,)
        assert (sleep.phase(db, agent, config.sleep) == "sleep") == same_call
        assert client.post("/sleep/wake", json=wake).json()["status"] == (
            "waiting" if same_call else "cancelled"
        )
        if same_call:
            late = sleep.utcnow() + timedelta(hours=1)
            from styx.providers.memory import _coerce_session_id

            assert (
                sleep.claim_wake(db, agent, _coerce_session_id("chat"), wake["ticket"], late)
                == "sleep_failed"
            )
            assert "cycle" not in sleep.read_state(db, agent)


def test_new_input_beats_unclaimed_wake_and_retries_do_not(stack):
    client, dsn = stack
    config, scope = bootstrap(client)
    agent = scope["agent_id"]
    snap = pre(client, scope, "turn")
    res = client.post("/sleep/request", json={**scope, "resume_intent": "old unfinished task"})
    wake = {**scope, "ticket": res.json()["ticket"]}
    body = {
        **scope,
        "host_key": "turn",
        "snapshot_token": snap["snapshot_token"],
        "user_message": "continue",
        "platform": "hermes",
    }
    assert client.post("/cognition/commit", json=body).is_success
    # Replaying a consumed key must still conflict without waking the agent.
    replay = client.post(
        "/cognition/preturn",
        json={
            **scope,
            "host_key": "turn",
            "messages": [],
            "query": "continue",
            "platform": "hermes",
        },
    )
    assert replay.status_code == 409
    with psycopg.connect(dsn) as db:
        assert sleep.phase(db, agent, config.sleep) == "sleep"
        for _ in range(2):
            db.execute("UPDATE llm_tasks SET status='done', completed_at=clock_timestamp()")
            db.commit()
            sleep_tick(db, config, admit=False)
        assert "notify" in sleep.read_state(db, agent)
    assert "resume_intent" not in need(pre(client, scope, "other"))
    assert client.post("/sleep/wake", json=wake).json() == {"status": "cancelled"}
