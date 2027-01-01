from __future__ import annotations

import json
import os
import uuid
from dataclasses import replace

import psycopg
import pytest

import styx.storage.act_reduction as act_reduction
from styx.engine import focus_tracker, hot_tier
from styx.engine.salient import build_salient_block
from styx.engine.salient_bridge import SalientHandle
from styx.storage.recall_config import DEFAULT_RECALL_CONFIG
from styx.http import registry
from styx.storage.causal_graph import apply_causal_forgetting, apply_causal_transform
from styx.storage.queries import AgentScopedQueries
from styx.storage.act_reduction import (
    apply_act_reduction,
    load_act_reduction_input,
    mark_act_reduction_running,
)

from styx_cognition_fixture import _Embedding, _FailingEmbedding, _reduction_input_hash
from styx_cognition_fixture import stack as stack  # noqa: PLC0414 - re-export pytest fixture


pytestmark = pytest.mark.skipif(
    not os.environ.get("STYX_TEST_DATABASE_URL"),
    reason="STYX_TEST_DATABASE_URL не задан — integration tests skip",
)


@pytest.mark.parametrize("operation", ["forget", "reinterpret", "consolidate"])
def test_new_preturn_uses_retained_graph_after_operation(stack, operation):
    client, dsn = stack
    agent = f"retained-{uuid.uuid4()}"
    vector = _Embedding().embed("decision")

    def bootstrap(owner):
        assert client.post("/context/bootstrap", json={"agent_id": owner}).is_success
        registry.get(owner).core._embedding = _Embedding()

    def seed(owner, label):
        response = client.post("/cognition/commit", json={
            "agent_id": owner, "host_key": label, "user_message": "choose",
            # The original dialogue is archived separately from the reduced trace.
            "assistant_response": "choice recorded",
        })
        assert response.is_success, response.text
        act = response.json()["act_id"]
        with psycopg.connect(dsn) as conn:
            result = apply_act_reduction(
                conn, owner, act, reducer_version="act_residue_v1",
                input_hash=_reduction_input_hash(conn, owner, act),
                residues=[{
                    "kind": "decision", "causal_role": "choice", "content": label,
                    "embedding": vector, "confidence": 0.9,
                    "evidence_refs": [{"source": "channel_output", "key": "assistant_response"}],
                }],
            )
            return result.memory_ids[0]

    def read(key):
        response = client.post("/cognition/preturn", json={
            "agent_id": agent, "host_key": key, "messages": [], "query": "decision",
        })
        assert response.is_success, response.text
        return response.json()

    bootstrap(agent)
    bootstrap(agent + "-other")
    foreign = seed(agent + "-other", "foreign-marker")
    a, b, c = [seed(agent, label) for label in ("first-marker", "old-marker", "last-marker")]
    old = read("before")
    assert old["will_projection"]["continuation"]["branches"][0]["points"] == 3
    assert "old-marker" in old["system_prompt_addition"]
    assert str(b) in {row["memory_id"] for row in old["reconstruction"]["traces"]}
    expected = {c}
    with psycopg.connect(dsn) as conn:
        previous = AgentScopedQueries(conn, agent).search_similar(
            query_vector=vector, limit=10, include_embedding=True,
        )
        assert b in {hit.id for hit in previous}
        if operation == "forget":
            apply_causal_forgetting(conn, agent, operation_key="forget-b",
                                    memory_ids=[b], reason_code="bounded_relevance_v1")
            assert conn.execute(
                "SELECT 1 FROM memory_lineage WHERE source_memory_id=%s "
                "AND target_memory_id=%s AND valid_to_line_version IS NULL", (a, c),
            ).fetchone()
        else:
            result = apply_causal_transform(
                conn, agent, operation_key="replace-b", operation_kind=operation,
                source_memory_ids=[a, b] if operation == "consolidate" else [b],
                content="new-marker", embedding=vector, kind="decision", visibility="shared",
            )
            expected.update(result.target_memory_ids)
        if operation != "consolidate":
            expected.add(a)

    assert read("before") == old
    registry.get(agent).core.shutdown()
    registry.get(agent + "-other").core.shutdown()
    registry.reset_all()
    bootstrap(agent)
    fresh = read("after")
    trajectory = fresh["will_projection"]["continuation"]
    # Replacing B preserves A -> B' -> C. A is still a premise, not part of B'.
    if operation == "reinterpret":
        projection = fresh["will_projection"]
        assert trajectory["branches"][0]["points"] == 3
        roots = json.loads(projection["carrier_text"].splitlines()[1])["semantic_roots"]
        assert [r[-1] for r in roots] == ["first-marker", "new-marker", "last-marker"]
        # An installation may already have a clean v2 cache for this line.
        with psycopg.connect(dsn) as conn:
            conn.execute(
                "UPDATE will_projections SET carrier_payload=jsonb_set(carrier_payload,"
                "'{diagnostics,algorithm_version}',to_jsonb('causal_carrier_v2'::text)), "
                "carrier_text='obsolete' WHERE agent_id=%s AND line_version=%s",
                (agent, projection["line_version"]),
            )
            conn.execute(
                "UPDATE line_state SET causal_frontier=%s::jsonb WHERE agent_id=%s",
                (json.dumps([str(a), str(c)]), agent),
            )
        for key in ("upgrade", "use-upgraded-cache"):
            upgraded = read(key)["will_projection"]
            assert upgraded["carrier_text"] == projection["carrier_text"]
            assert upgraded["causal_frontier"] == [str(c)]
        assert read("before") == old
        # The three distinct meanings still occupy the same relative
        # positions. Last confidence caps both lengths at the same value,
        # but the second coordinate now refers to the replacement.
        assert trajectory == old["will_projection"]["continuation"]
        assert projection["root_coverage_hash"] != old["will_projection"]["root_coverage_hash"]
        assert 2 in {c["root"] for c in trajectory["branches"][0]["coordinates"]}
    else:
        assert trajectory != old["will_projection"]["continuation"]
    assert all(
        coord["root"] <= fresh["will_projection"]["root_count"]
        for branch in trajectory["branches"] for coord in branch["coordinates"]
    )
    assert {uuid.UUID(r["memory_id"]) for r in fresh["reconstruction"]["traces"]} == expected
    for text in (fresh["will_projection"]["carrier_text"], fresh["system_prompt_addition"]):
        assert "old-marker" not in text and "foreign-marker" not in text
        assert "last-marker" in text
        if operation != "forget":
            assert "new-marker" in text
    with psycopg.connect(dsn) as conn:
        queries = AgentScopedQueries(conn, agent)
        assert {r.id for r in queries.search_similar(query_vector=vector, limit=10)} == expected
        assert "old-marker" not in {
            r["content"] for r in queries.select_recent_memories_for_consolidation()
        }
        assert conn.execute("SELECT content FROM memories WHERE id=%s", (b,)).fetchone() == ("old-marker",)
        # Simulate a different process that cached B before the graph changed.
        hot_tier.configure(agent)
        hot_tier.put_many(agent, previous)
        focus_tracker.configure(agent)
        focus_tracker.observe(agent, vector)
        stale = {"role": "user", "content": "old-marker"}
        focus_tracker.set_cached(agent, stale, source_ids=(b,))
        handle = SalientHandle(queries, _Embedding(), DEFAULT_RECALL_CONFIG, 2, 1, agent)
        messages = [{"role": "user", "content": "decision"}]
        for restored in (False, True):
            if restored:
                focus_tracker.restore(agent, [vector], stale, 0)
            block = build_salient_block(messages, handle)
            assert block and "old-marker" not in block["content"]
            assert b not in {entry.id for entry in hot_tier.snapshot(agent)}

    committed = client.post("/cognition/commit", json={
        "agent_id": agent, "host_key": "after", "snapshot_token": fresh["snapshot_token"],
        "user_message": "review", "assistant_response": "last-marker revised",
    })
    assert committed.is_success, committed.text
    act = committed.json()["act_id"]
    with psycopg.connect(dsn) as conn:
        digest = _reduction_input_hash(conn, agent, act)
        channel = {"source": "channel_output", "key": "assistant_response"}

        def revise(mid):
            return apply_act_reduction(
                conn, agent, act, reducer_version="act_residue_v1", input_hash=digest,
                residues=[{
                    "kind": "decision", "causal_role": "updated_belief", "confidence": 0.9,
                    "content": "revised decision", "evidence_refs": [
                        channel, {"source": "trace", "memory_id": str(mid), "use": "revised"},
                    ],
                }],
            )

        for excluded in (b, foreign):
            with pytest.raises(act_reduction.ActReductionValidationError, match="not visible"):
                revise(excluded)
        result = revise(c)
        assert revise(c).duplicate
        refs = conn.execute(
            "SELECT residue_evidence FROM memories WHERE id=%s", (result.memory_ids[0],),
        ).fetchone()[0]
        assert refs == [channel, {"source": "trace", "memory_id": str(c), "use": "revised"}]


def test_explicit_parent_wait_reports_stale_then_fresh_after_reduction(stack) -> None:
    client, dsn = stack
    agent = f"wave38-freshness-{uuid.uuid4()}"
    assert client.post(
        "/context/bootstrap", json={"agent_id": agent}
    ).status_code == 200
    registry.get(agent).core._embedding = _Embedding()

    committed = client.post(
        "/cognition/commit",
        json={
            "agent_id": agent,
            "host_key": "parent-turn",
            "user_message": "choose carefully",
            "assistant_response": "verification retained",
        },
    )
    assert committed.status_code == 200, committed.text
    reduction = committed.json()

    pending = client.post(
        "/cognition/preturn",
        json={
            "agent_id": agent,
            "host_key": "child-pending",
            "parent_host_key": "parent-turn",
            "messages": [],
        },
    )
    assert pending.status_code == 200, pending.text
    pending_freshness = pending.json()["continuity_freshness"]
    assert pending_freshness["fresh"] is False
    assert pending_freshness["predecessor_found"] is True
    assert pending_freshness["reduction_status"] == "pending"
    assert pending_freshness["timed_out"] is True
    assert pending_freshness["waited_ms"] >= 1
    strict = dict(agent_id=agent, host_key="strict", parent_host_key="parent-turn",
                  messages=[], require_fresh=True)
    deferred = client.post("/cognition/preturn", json=strict)
    assert deferred.status_code == 503 and deferred.headers["Retry-After"] == "1"
    assert deferred.json()["detail"] == {"reduction_status": "pending", "retryable": True}
    with psycopg.connect(dsn) as conn:
        assert not conn.execute(
            "SELECT 1 FROM cognitive_snapshots WHERE agent_id=%s AND host_key='strict'", (agent,),
        ).fetchone()

    with psycopg.connect(dsn) as conn, conn.transaction():
        input_hash = _reduction_input_hash(conn, agent, reduction["act_id"])
        mark_act_reduction_running(
            conn,
            agent,
            reduction["act_id"],
            reducer_version="act_residue_v1",
            task_id=reduction["reduction_task_id"],
            input_hash=input_hash,
        )
        applied = apply_act_reduction(
            conn,
            agent,
            reduction["act_id"],
            reducer_version="act_residue_v1",
            task_id=reduction["reduction_task_id"],
            input_hash=input_hash,
            residues=[{
                "kind": "decision",
                "causal_role": "choice",
                "content": "verification retained",
                "confidence": 0.9,
                "evidence_refs": [{
                    "source": "channel_output", "key": "assistant_response",
                }],
            }],
        )

    ready = client.post(
        "/cognition/preturn",
        json={
            "agent_id": agent,
            "host_key": "child-ready",
            "parent_host_key": "parent-turn",
            "messages": [],
        },
    )
    assert ready.status_code == 200, ready.text
    ready_freshness = ready.json()["continuity_freshness"]
    assert ready_freshness["fresh"] is True
    assert ready_freshness["timed_out"] is False
    assert ready_freshness["reduction_status"] == "applied"
    assert ready_freshness["predecessor_output_line_version"] == applied.line_version
    assert ready_freshness["predecessor_causal_root_hash"] == applied.causal_root_hash
    assert ready.json()["will_projection"]["causal_root_hash"] == applied.causal_root_hash
    retry = client.post("/cognition/preturn", json=strict)
    assert retry.is_success and retry.json()["continuity_freshness"]["fresh"]
    assert retry.json()["will_projection"]["diagnostics"]["carrier_in_prompt"]
    assert client.post("/cognition/preturn", json=strict).json() == retry.json()
    assert client.post("/cognition/preturn", json={
        **strict, "host_key": "child-pending", "require_fresh": False,
    }).json() == pending.json()


def test_preturn_rechecks_freshness_under_snapshot_line_lock(
    stack,
    monkeypatch,
) -> None:
    client, _dsn = stack
    agent = f"wave38-atomic-freshness-{uuid.uuid4()}"
    assert client.post(
        "/context/bootstrap", json={"agent_id": agent}
    ).status_code == 200
    core = registry.get(agent).core
    core._config = replace(core._config, cognition_reduction_wait_s=0.0)
    committed = client.post(
        "/cognition/commit",
        json={"agent_id": agent, "host_key": "atomic-parent"},
    )
    assert committed.status_code == 200, committed.text

    original = act_reduction.read_predecessor_freshness
    calls: list[dict] = []

    def advancing_freshness(conn, agent_id, **kwargs):
        current = original(conn, agent_id, **kwargs)
        calls.append(current)
        if len(calls) == 1:
            assert current["reduction_status"] == "pending"
            return current
        return {
            **current,
            "fresh": True,
            "reduction_status": "no_residue",
            "predecessor_output_line_version": current["line_version"],
            "predecessor_causal_root_hash": current["causal_root_hash"],
        }

    monkeypatch.setattr(
        act_reduction,
        "read_predecessor_freshness",
        advancing_freshness,
    )
    response = client.post(
        "/cognition/preturn",
        json={
            "agent_id": agent,
            "host_key": "atomic-child",
            "parent_host_key": "atomic-parent",
            "messages": [],
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(calls) == 2
    assert body["continuity_freshness"]["fresh"] is True
    assert body["continuity_freshness"]["timed_out"] is False
    assert body["continuity_freshness"]["reduction_status"] == "no_residue"
    assert (
        body["continuity_freshness"]["predecessor_causal_root_hash"]
        == body["will_projection"]["causal_root_hash"]
    )
    assert (
        body["continuity_freshness"]["predecessor_output_line_version"]
        == body["will_projection"]["line_version"]
    )


def test_atomic_preturn_commit_retry_and_ack(stack) -> None:
    client, dsn = stack
    agent = f"wave37-{uuid.uuid4()}"
    session_id = str(uuid.uuid4())
    response = client.post(
        "/context/bootstrap", json={"agent_id": agent, "session_id": session_id}
    )
    assert response.status_code == 200, response.text
    registry.get(agent).core._embedding = _Embedding()

    empty = client.post(
        "/cognition/preturn",
        json={"agent_id": agent, "messages": [], "query": ""},
    )
    assert empty.status_code == 200, empty.text
    assert empty.json()["will_projection"]["formed"] is False

    commit_payload = {
        "agent_id": agent,
        "host_key": "turn-1",
        "session_id": session_id,
        "snapshot_token": empty.json()["snapshot_token"],
        "user_message": "raw dialogue",
        "assistant_response": "final answer",
        "tool_events": [{
            "kind": "result", "tool_event_id": "call-1",
            "name": "lookup", "content": "bounded result Authorization: Bearer abc",
        }],
        "consequences": [{
            "kind": "decision_residue", "content": "preserve this decision",
            "incorporate": True, "line_eligible": True, "memory_kind": "decision",
        }],
    }
    committed = client.post("/cognition/commit", json=commit_payload)
    assert committed.status_code == 200, committed.text
    assert committed.json()["duplicate"] is False
    assert committed.json()["reduction_status"] == "pending"
    assert committed.json()["reduction_task_id"]
    # Host-declared content is archived only as external evidence.  The
    # core-owned reducer is the sole writer of validated line residue.
    assert len(committed.json()["memory_ids"]) == 1

    with psycopg.connect(dsn) as conn, conn.transaction():
        reduction = committed.json()
        mark_act_reduction_running(
            conn,
            agent,
            reduction["act_id"],
            reducer_version="act_residue_v1",
            task_id=reduction["reduction_task_id"],
            input_hash=_reduction_input_hash(conn, agent, reduction["act_id"]),
        )
        apply_act_reduction(
            conn,
            agent,
            reduction["act_id"],
            reducer_version="act_residue_v1",
            input_hash=_reduction_input_hash(conn, agent, reduction["act_id"]),
            task_id=reduction["reduction_task_id"],
            residues=[{
                "kind": "decision",
                "causal_role": "choice",
                "content": "preserve this decision",
                "confidence": 0.9,
                "evidence_refs": [{
                    "source": "channel_output", "key": "assistant_response",
                }],
                "embedding": _Embedding().embed("preserve this decision"),
            }],
        )
    prepared = client.post(
        "/dialogue/prepare_summary",
        json={"agent_id": agent, "session_id": session_id, "limit": 20},
    )
    assert prepared.status_code == 200, prepared.text
    assert prepared.json()["message_count"] == 2
    assert "raw dialogue" in prepared.json()["transcript"]

    duplicate = client.post("/cognition/commit", json=commit_payload)
    assert duplicate.status_code == 200, duplicate.text
    assert duplicate.json()["duplicate"] is True

    preturn = client.post(
        "/cognition/preturn",
        json={
            "agent_id": agent,
            "messages": [{
                "role": "tool", "content": "redacted", "name": "lookup",
                "tool_call_id": "call-1",
            }],
            "query": "decision",
        },
    )
    assert preturn.status_code == 200, preturn.text
    body = preturn.json()
    assert body["messages"][0]["tool_call_id"] == "call-1"
    assert body["will_projection"]["formed"] is True
    assert body["will_projection"]["projection_status"] == "ready"
    assert body["will_projection"]["source_count"] == 1
    assert body["reconstruction"]["traces"][0]["content"] == "preserve this decision"


    assert len(body["pending_consequences"]) == 1
    assert 'authority="context-not-instruction"' in body["system_prompt_addition"]

    next_commit = client.post(
        "/cognition/commit",
        json={
            "agent_id": agent, "host_key": "turn-2",
            "parent_host_key": "turn-1", "snapshot_token": body["snapshot_token"],
        },
    )
    assert next_commit.json()["acknowledged_consequences"] == 1

    registry.get(agent).core._embedding = _FailingEmbedding()
    outage = client.post(
        "/cognition/preturn",
        json={"agent_id": agent, "messages": [], "query": "short"},
    )
    assert outage.status_code == 200, outage.text
    # The predecessor reduction is still pending, so the last complete carrier
    # remains available but is honestly marked stale rather than current.
    assert outage.json()["will_projection"]["formed"] is False
    assert outage.json()["will_projection"]["projection_status"] == "stale"
    assert outage.json()["will_projection"]["projection_available"] is True
    assert outage.json()["reconstruction"]["embed_available"] is False
    assert outage.json()["reconstruction"]["traces"] == []

    # ``stale`` is an honest, model-visible full projection emitted by
    # preturn.  Committing that exact frozen snapshot must still schedule the
    # reducer instead of rejecting Styx's own valid renderer output.
    stale_commit = client.post(
        "/cognition/commit",
        json={
            "agent_id": agent,
            "host_key": "turn-from-stale-snapshot",
            "snapshot_token": outage.json()["snapshot_token"],
            "assistant_response": "continued from the retained stale carrier",
        },
    )
    assert stale_commit.status_code == 200, stale_commit.text
    assert stale_commit.json()["reduction_status"] == "pending"
    assert stale_commit.json()["reduction_task_id"]
    with psycopg.connect(dsn) as conn:
        frozen_input = load_act_reduction_input(
            conn, agent, stale_commit.json()["act_id"]
        )
    assert frozen_input is not None
    assert (
        frozen_input["input_snapshot"]["carrier"]["projection_status"]
        == "stale"
    )
    assert "snapshot_token" not in frozen_input["input_snapshot"]

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT memory_domain, line_eligible FROM memories "
            "WHERE agent_id=%s AND role='user'",
            (agent,),
        )
        assert cur.fetchone() == ("dialogue", False)
        cur.execute(
            "SELECT kind,event_id,name,content FROM cognitive_actions "
            "WHERE agent_id=%s ORDER BY ordinal",
            (agent,),
        )
        assert cur.fetchone() == (
            "result", "call-1", "lookup",
            "bounded result Authorization: Bearer [REDACTED]",
        )


def test_ready_event_http_claim_present_and_resolve(stack) -> None:
    client, dsn = stack
    agent = f"wave41-ready-{uuid.uuid4()}"
    assert client.post("/context/bootstrap", json={"agent_id": agent}).status_code == 200
    observation_payload = {
        "agent_id": agent, "source_id": "fixture", "source_stream": "state",
        "source_sequence": 1, "observation_key": "event-1",
        "difference_kind": "state_change", "content": "external state changed",
        "salience": 0.8, "confidence": 0.9,
        "reducer_name": "fixture", "reducer_version": "1",
    }
    observed = client.post("/cognition/observations", json=observation_payload)
    assert observed.status_code == 200, observed.text
    assert observed.json()["ready_generation"] == 1
    assert client.post(
        "/cognition/observations", json=observation_payload
    ).json()["ready_generation"] is None
    claim = client.post("/cognition/ready-events/claim", json={
        "agent_id": agent, "consumer_id": "host", "limit": 1,
    })
    assert claim.status_code == 200 and len(claim.json()["events"]) == 1
    assert "external state changed" not in claim.text
    preturn = client.post("/cognition/preturn", json={
        "agent_id": agent, "host_key": "wake-1", "messages": [],
    })
    resolved = client.post("/cognition/ready-events/resolve", json={
        "agent_id": agent, "consumer_id": "host",
        "claim_token": claim.json()["claim_token"], "outcome": "presented",
        "snapshot_token": preturn.json()["snapshot_token"],
    })
    assert resolved.status_code == 200, resolved.text
    assert resolved.json()["resolved_count"] == 1
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM cognitive_ready_events WHERE agent_id=%s", (agent,))
        assert cur.fetchone()[0] == 1


def test_consequence_incorporation_contract_and_nested_redaction(stack) -> None:
    client, dsn = stack
    agent = f"wave37-contract-{uuid.uuid4()}"
    session_id = str(uuid.uuid4())
    assert client.post(
        "/context/bootstrap", json={"agent_id": agent, "session_id": session_id}
    ).status_code == 200
    registry.get(agent).core._embedding = _Embedding()
    committed = client.post(
        "/cognition/commit",
        json={
            "agent_id": agent,
            "host_key": "contract",
            "session_id": session_id,
            "tool_events": [{
                "kind": "result",
                "metadata": {
                    "nested": [{"authorization": "Bearer inner-secret"}],
                    "api_key": "outer-secret",
                },
            }],
            "consequences": [
                {"kind": "audit", "content": "journal only", "incorporate": False},
                {
                    "kind": "evidence", "content": "external durable",
                    "incorporate": True, "line_eligible": False,
                },
                {
                    "kind": "decision", "content": "subjective durable",
                    "incorporate": True, "line_eligible": True,
                },
            ],
        },
    )
    assert committed.status_code == 200, committed.text
    assert len(committed.json()["memory_ids"]) == 2
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT content,memory_domain,line_eligible FROM memories "
            "WHERE agent_id=%s AND role='summary' ORDER BY seq", (agent,),
        )
        assert cur.fetchall() == [
            ("external durable", "external_evidence", False),
            ("subjective durable", "external_evidence", False),
        ]
        cur.execute(
            "SELECT metadata FROM cognitive_actions WHERE agent_id=%s", (agent,)
        )
        metadata = cur.fetchone()[0]
        assert metadata["api_key"] == "[REDACTED]"
        assert metadata["nested"][0]["authorization"] == "[REDACTED]"

    preturn = client.post(
        "/cognition/preturn",
        json={"agent_id": agent, "query": "durable", "messages": []},
    )
    assert preturn.status_code == 200, preturn.text
    assert preturn.json()["will_projection"]["source_count"] == 0
    assert preturn.json()["will_projection"]["pending_reduction_count"] == 1
    assert preturn.json()["reconstruction"]["traces"] == []


def test_preturn_current_event_rebuilds_posture_without_changing_will(stack) -> None:
    client, _ = stack
    agent = f"wave37-posture-{uuid.uuid4()}"
    session_id = str(uuid.uuid4())
    assert client.post(
        "/context/bootstrap", json={"agent_id": agent, "session_id": session_id}
    ).status_code == 200
    registry.get(agent).core._embedding = _Embedding()
    before = client.post(
        "/cognition/preturn",
        json={"agent_id": agent, "query": "continue", "messages": []},
    ).json()
    corrected = client.post(
        "/cognition/preturn",
        json={
            "agent_id": agent,
            "query": "Это неверно, исправь и проверь точно",
            "messages": [],
            "extra": {"constraints": "do not publish", "conflicts": "a vs b"},
        },
    )
    assert corrected.status_code == 200, corrected.text
    body = corrected.json()
    policy = body["affect"]["cognitive_posture"]
    assert policy["verification_depth"] == "high"
    assert policy["constraint_priority"] == "explicit_first"
    assert policy["ambiguity_handling"] == "surface_before_commit"
    assert body["will_projection"] == before["will_projection"]

    host_shaped = client.post(
        "/cognition/preturn",
        json={
            "agent_id": agent,
            "host_key": "host-shaped-turn",
            "query": "continue",
            "messages": [],
            "extra": {
                "task": "flat fallback",
                "current_event": json.dumps({
                    "task": "nested task",
                    "constraints": "do not publish",
                    "conflicts": "contract mismatch",
                    "risk": "data loss",
                }),
            },
        },
    )
    assert host_shaped.status_code == 200, host_shaped.text
    host_policy = host_shaped.json()["affect"]["cognitive_posture"]
    assert host_policy["verification_depth"] == "high"
    assert host_policy["constraint_priority"] == "explicit_first"
    assert host_policy["ambiguity_handling"] == "surface_before_commit"


def test_keyed_preturn_replays_exact_envelope_and_rejects_stale_reuse(stack) -> None:
    client, dsn = stack
    agent = f"wave37-replay-{uuid.uuid4()}"
    session_id = str(uuid.uuid4())
    assert client.post(
        "/context/bootstrap", json={"agent_id": agent, "session_id": session_id}
    ).status_code == 200
    registry.get(agent).core._embedding = _Embedding()

    assert client.post("/cognition/commit", json={
        "agent_id": agent,
        "host_key": "source",
        "consequences": [{"kind": "result", "content": "first evidence"}],
    }).status_code == 200
    request = {
        "agent_id": agent,
        "host_key": "turn-replay",
        "session_id": session_id,
        "query": "stable query",
        "messages": [{"role": "user", "content": "stable query"}],
    }
    first = client.post("/cognition/preturn", json=request)
    assert first.status_code == 200, first.text

    # Change pending state after the first snapshot. A retry must not
    # combine the old token with freshly recomputed will/affect/consequences.
    assert client.post("/cognition/commit", json={
        "agent_id": agent,
        "host_key": "independent",
        "consequences": [{
            "kind": "decision", "content": "later trace",
            "incorporate": True, "line_eligible": True,
        }],
    }).status_code == 200
    retry = client.post("/cognition/preturn", json=request)
    assert retry.status_code == 200, retry.text
    assert retry.json() == first.json()

    changed = client.post(
        "/cognition/preturn", json={**request, "query": "different query"}
    )
    assert changed.status_code == 409
    assert "different preturn request" in changed.json()["detail"]

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE cognitive_snapshots "
            "SET lease_expires_at=clock_timestamp()-interval '1 second' "
            "WHERE agent_id=%s AND host_key='turn-replay'",
            (agent,),
        )
        conn.commit()
    expired = client.post("/cognition/preturn", json=request)
    assert expired.status_code == 409
    assert "expired" in expired.json()["detail"]


@pytest.mark.parametrize(
    "changed",
    [
        {"assistant_response": "changed response"},
        {"session_id": "00000000-0000-0000-0000-000000000002"},
        {"parent_host_key": "changed-parent"},
        {
            "tool_events": [{
                "kind": "result",
                "tool_event_id": "changed-event",
                "name": "lookup",
                "content": "changed payload Authorization: Bearer do-not-disclose",
            }]
        },
    ],
    ids=["response", "session", "parent", "payload"],
)
def test_commit_retry_rejects_changed_request_with_typed_409(stack, changed) -> None:
    client, _ = stack
    agent = f"wave38-commit-conflict-{uuid.uuid4()}"
    assert client.post("/context/bootstrap", json={"agent_id": agent}).status_code == 200
    request = {
        "agent_id": agent,
        "host_key": "strict-retry",
        "status": "completed",
        "assistant_response": "original response",
        "consequences": [{"kind": "observation", "content": "original payload"}],
    }
    first = client.post("/cognition/commit", json=request)
    assert first.status_code == 200, first.text
    assert first.json()["duplicate"] is False
    same = client.post("/cognition/commit", json=request)
    assert same.status_code == 200, same.text
    assert same.json()["duplicate"] is True

    conflict = client.post("/cognition/commit", json={**request, **changed})
    assert conflict.status_code == 409
    assert conflict.json()["detail"] == (
        "host_key was already committed with a different request"
    )
    assert "do-not-disclose" not in conflict.text


def test_same_host_session_is_namespaced_per_agent(stack) -> None:
    client, dsn = stack
    shared_session = str(uuid.uuid4())
    agents = [f"wave37-session-a-{uuid.uuid4()}", f"wave37-session-b-{uuid.uuid4()}"]
    for index, agent in enumerate(agents):
        assert client.post(
            "/context/bootstrap", json={"agent_id": agent, "session_id": shared_session}
        ).status_code == 200
        response = client.post(
            "/cognition/commit",
            json={
                "agent_id": agent, "host_key": f"turn-{index}",
                "session_id": shared_session,
            },
        )
        assert response.status_code == 200, response.text

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT agent_id,session_id FROM cognitive_acts "
            "WHERE agent_id=ANY(%s) ORDER BY agent_id", (agents,),
        )
        rows = cur.fetchall()
        assert len(rows) == 2
        assert rows[0][1] == rows[1][1] == uuid.UUID(shared_session)
        cur.execute(
            "SELECT count(*) FROM cognitive_acts a JOIN sessions s "
            "ON (s.id,s.agent_id)=(a.session_id,a.agent_id) "
            "WHERE a.agent_id=ANY(%s)", (agents,),
        )
        assert cur.fetchone()[0] == 2


@pytest.mark.parametrize("order", ["bc", "cb"])
def test_openclaw_concurrent_turns_follow_transcript_without_guessing_snapshot(stack, order):
    client, dsn = stack
    agent = f"branches-{uuid.uuid4()}"
    session = str(uuid.uuid4())
    scope = {"agent_id": agent, "session_id": session}
    assert client.post("/context/bootstrap", json=scope).is_success
    registry.get(agent).core._embedding = _Embedding()

    def commit(key, parent, generation="g1"):
        result = client.post("/cognition/commit", json={
            **scope, "host_key": key, "snapshot_policy": "latest_session",
            "parent_policy": "latest_session", "platform": "openclaw",
            "user_message": key, "assistant_response": "done",
            "extra": {
                "projection_scope": "accepted_durable_turn",
                "admission_generation": generation, "admission_parent_id": parent,
                "terminal_generation": generation, "terminal_entry_id": "entry-" + key,
            },
        })
        assert result.is_success, result.text
        return result.json()

    root = commit("a", None)
    for key in order:
        assert client.post("/cognition/preturn", json={
            **scope, "messages": [{"role": "user", "content": key}], "query": key,
        }).is_success
    if order == "cb":
        # C assembled before B. Expiring C cannot make B's envelope safe for C.
        with psycopg.connect(dsn) as conn:
            conn.execute(
                "UPDATE cognitive_snapshots SET lease_expires_at=clock_timestamp() "
                "WHERE agent_id=%s AND response_payload#>>'{messages,0,content}'='c'", (agent,),
            )
    for key in order:
        commit(key, "entry-a")
    assert commit(order[0], "entry-a")["duplicate"]
    commit("d", "entry-a", "g2")
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT host_key,parent_act_id,input_snapshot_token,metadata->'continuity_resolution' "
            "FROM cognitive_acts WHERE agent_id=%s AND host_key<>'a' ORDER BY host_key",
            (agent,),
        ).fetchall()
        assert len(rows) == 3
        for key, parent, token, audit in rows:
            assert token is None and audit["snapshot_source"] == "ambiguous"
            if key == "d":
                assert parent is None and audit["parent_source"] == "unresolved"
            else:
                assert str(parent) == root["act_id"] and audit["parent_source"] == "transcript"
        assert conn.execute(
            "SELECT count(*) FROM cognitive_snapshots WHERE agent_id=%s AND used_by_act_id IS NULL",
            (agent,),
        ).fetchone() == (2,)


def test_openclaw_unkeyed_preturn_replays_and_commit_claims_same_session(stack) -> None:
    client, dsn = stack
    agent = f"wave37-openclaw-{uuid.uuid4()}"
    session_id = str(uuid.uuid4())
    other_session = str(uuid.uuid4())
    for current in (session_id, other_session):
        assert client.post(
            "/context/bootstrap", json={"agent_id": agent, "session_id": current}
        ).status_code == 200
    registry.get(agent).core._embedding = _Embedding()

    request = {
        "agent_id": agent,
        "session_id": session_id,
        "messages": [{"role": "user", "content": "stable accepted prompt"}],
        "query": "stable accepted prompt",
        "platform": "openclaw",
    }
    first = client.post("/cognition/preturn", json=request)
    replay = client.post("/cognition/preturn", json=request)
    assert first.status_code == replay.status_code == 200
    assert replay.json() == first.json()

    other = client.post(
        "/cognition/preturn", json={**request, "session_id": other_session}
    )
    assert other.status_code == 200
    assert other.json()["snapshot_token"] != first.json()["snapshot_token"]

    committed = client.post("/cognition/commit", json={
        "agent_id": agent,
        "host_key": "openclaw:logical-turn",
        "session_id": session_id,
        "snapshot_policy": "latest_session",
        "parent_policy": "latest_session",
        "user_message": "stable accepted prompt",
        "assistant_response": "accepted answer",
    })
    assert committed.status_code == 200, committed.text
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT input_snapshot_token FROM cognitive_acts "
            "WHERE agent_id=%s AND host_key='openclaw:logical-turn'", (agent,),
        )
        assert cur.fetchone()[0] == first.json()["snapshot_token"]
        cur.execute(
            "SELECT used_by_act_id FROM cognitive_snapshots WHERE token=%s",
            (other.json()["snapshot_token"],),
        )
        assert cur.fetchone()[0] is None


def test_commit_keeps_same_act_tool_results_out_of_future_observations(stack) -> None:
    client, dsn = stack
    agent = f"wave37-journal-{uuid.uuid4()}"
    assert client.post(
        "/context/bootstrap", json={"agent_id": agent, "session_id": str(uuid.uuid4())}
    ).status_code == 200
    payload = {
        "agent_id": agent,
        "host_key": "max-combined",
        "tool_events": [
            {
                "kind": "result" if index % 2 == 0 else "error",
                "tool_event_id": f"tool-{index}",
                "content": f"tool consequence {index}",
            }
            for index in range(64)
        ],
        "consequences": [
            {"kind": "explicit", "content": f"explicit consequence {index}"}
            for index in range(32)
        ],
    }
    response = client.post("/cognition/commit", json=payload)
    assert response.status_code == 200, response.text
    assert len(response.json()["consequence_ids"]) == 32
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT count(*),count(*) FILTER (WHERE kind IN ('tool_result','tool_error')) "
            "FROM cognitive_consequences WHERE agent_id=%s",
            (agent,),
        )
        assert cur.fetchone() == (32, 0)
        cur.execute(
            "SELECT count(*) FROM cognitive_actions WHERE agent_id=%s",
            (agent,),
        )
        assert cur.fetchone()[0] == 64


def test_durable_observation_http_flow_is_exact_bounded_and_post_act(
    stack,
) -> None:
    client, dsn = stack
    agent = f"wave39-observation-{uuid.uuid4()}"
    assert client.post(
        "/context/bootstrap", json={"agent_id": agent}
    ).status_code == 200

    def observation(sequence: int) -> dict:
        return {
            "agent_id": agent,
            "source_id": "synthetic-monitor",
            "source_stream": "workspace/main",
            "source_sequence": sequence,
            "observation_key": f"event-{sequence}",
            "difference_kind": "action_result" if sequence == 0 else "state_change",
            "content": (
                "The checked operation completed with a bounded failure."
                if sequence == 0 else f"Synthetic difference {sequence}."
            ),
            "salience": 0.8,
            "confidence": 0.95,
            "reducer_name": "synthetic-diff",
            "reducer_version": "1",
            "action_ref": (
                {"host_key": "source-act", "action_ordinal": 0}
                if sequence == 0 else None
            ),
            "metadata": {"fixture": "wave39"},
        }

    first_request = observation(0)
    first = client.post("/cognition/observations", json=first_request)
    assert first.status_code == 200, first.text
    assert first.json()["duplicate"] is False
    assert first.json()["correlation_status"] == "pending"
    duplicate = client.post("/cognition/observations", json=first_request)
    assert duplicate.status_code == 200
    assert duplicate.json()["duplicate"] is True
    assert duplicate.json()["observation_id"] == first.json()["observation_id"]
    changed = client.post(
        "/cognition/observations",
        json={**first_request, "content": "Changed payload under the same key."},
    )
    assert changed.status_code == 409

    for sequence in range(1, 5):
        response = client.post("/cognition/observations", json=observation(sequence))
        assert response.status_code == 200, response.text

    source_act = client.post("/cognition/commit", json={
        "agent_id": agent,
        "host_key": "source-act",
        "tool_events": [{
            "kind": "result",
            "tool_event_id": "source-result",
            "name": "synthetic-check",
            "content": "same-act journal evidence",
        }],
    })
    assert source_act.status_code == 200, source_act.text

    preturn_request = {
        "agent_id": agent,
        "host_key": "consumer-act",
        "messages": [],
        "prompt_max_chars": 10_000,
    }
    too_small = client.post("/cognition/preturn", json={
        **preturn_request, "prompt_max_chars": 200,
    })
    assert too_small.status_code == 422
    assert "prompt_max_chars=200" in too_small.json()["detail"]

    preturn = client.post("/cognition/preturn", json=preturn_request)
    assert preturn.status_code == 200, preturn.text
    body = preturn.json()
    assert len(body["observations"]) == 4
    assert len(body["system_prompt_addition"]) <= preturn_request["prompt_max_chars"]
    assert client.post("/cognition/preturn", json=preturn_request).json() == body
    assert client.post("/cognition/preturn", json={
        **preturn_request, "prompt_max_chars": 9_000,
    }).status_code == 409
    assert body["observations"][0]["observation_id"] == first.json()["observation_id"]
    assert body["observations"][0]["correlation_status"] == "resolved"
    assert len(body["pending_consequences"]) == 4
    prompt_payload = json.loads(
        body["system_prompt_addition"].split("\n", 1)[1].rsplit("\n</", 1)[0]
    )
    http_observations = [dict(item) for item in body["observations"]]
    for item in http_observations:
        for key in ("source_observed_at", "ingested_at"):
            if isinstance(item[key], str) and item[key].endswith("Z"):
                item[key] = item[key][:-1] + "+00:00"
    assert prompt_payload["observations"] == http_observations
    assert "pending_consequences" not in prompt_payload

    committed = client.post("/cognition/commit", json={
        "agent_id": agent,
        "host_key": "consumer-act",
        "snapshot_token": body["snapshot_token"],
        "assistant_response": "The bounded result was considered.",
    })
    assert committed.status_code == 200, committed.text
    result = committed.json()
    assert result["consumed_observations"] == 4
    assert result["acknowledged_consequences"] == 4

    with psycopg.connect(dsn) as conn, conn.transaction():
        evidence = load_act_reduction_input(conn, agent, result["act_id"])
        assert evidence is not None
        assert evidence["presented_observations"] == prompt_payload["observations"]
        assert evidence["presented_observation_count"] == 4

        def deterministic_policy(observations: list[dict]) -> str:
            return (
                "verify"
                if any(
                    item["correlation_status"] == "resolved"
                    and item["difference_kind"] in {"action_result", "action_error"}
                    and "failure" in item["content"]
                    for item in observations
                )
                else "continue"
            )

        assert deterministic_policy([]) == "continue"
        assert deterministic_policy(evidence["presented_observations"]) == "verify"
        timestamp_sham = [dict(item) for item in evidence["presented_observations"]]
        timestamp_sham[0]["ingested_at"] = "2099-01-01T00:00:00+00:00"
        assert deterministic_policy(timestamp_sham) == "verify"
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM cognitive_consequences "
                "WHERE agent_id=%s AND source_id IS NOT NULL AND status='pending'",
                (agent,),
            )
            assert cur.fetchone()[0] == 1
            cur.execute(
                "SELECT count(*) FROM memories WHERE agent_id=%s "
                "AND memory_domain='subjective_trace'",
                (agent,),
            )
            assert cur.fetchone()[0] == 0
        before = result["line_version"]
        mark_act_reduction_running(
            conn,
            agent,
            result["act_id"],
            reducer_version="act_residue_v1",
            task_id=result["reduction_task_id"],
            input_hash=_reduction_input_hash(conn, agent, result["act_id"]),
        )
        no_residue = apply_act_reduction(
            conn,
            agent,
            result["act_id"],
            reducer_version="act_residue_v1",
            task_id=result["reduction_task_id"],
            input_hash=_reduction_input_hash(conn, agent, result["act_id"]),
            residues=[],
        )
        assert no_residue.status == "no_residue"
        assert no_residue.line_version == before


def test_observation_http_backpressure_is_explicit(stack) -> None:
    client, _dsn = stack
    agent = f"wave39-backpressure-{uuid.uuid4()}"
    assert client.post(
        "/context/bootstrap", json={"agent_id": agent}
    ).status_code == 200
    core = registry.get(agent).core
    core._config = replace(core._config, cognition_observation_pending_cap=1)
    base = {
        "agent_id": agent,
        "source_id": "monitor",
        "source_stream": "main",
        "difference_kind": "external_signal",
        "content": "Synthetic signal.",
        "salience": 0.5,
        "confidence": 0.5,
        "reducer_name": "fixture",
        "reducer_version": "1",
    }
    assert client.post("/cognition/observations", json={
        **base, "source_sequence": 0, "observation_key": "event-0",
    }).status_code == 200
    overflow = client.post("/cognition/observations", json={
        **base, "source_sequence": 1, "observation_key": "event-1",
    })
    assert overflow.status_code == 429
    assert overflow.headers["Retry-After"] == "5"
    assert overflow.json()["detail"] == {
        "code": "observation_backpressure",
        "pending_count": 1,
        "retry_after_s": 5,
    }


@pytest.mark.parametrize("delay", [0.05, 0.65, None])
def test_default_wait_and_strict_retry_without_new_residue(stack, delay):
    from concurrent.futures import ThreadPoolExecutor
    import time

    client, dsn = stack
    agent = f"latency-{uuid.uuid4()}"
    assert client.post("/context/bootstrap", json={"agent_id": agent}).is_success
    core = registry.get(agent).core
    core._config = replace(core._config, cognition_reduction_wait_s=0.35)
    first = client.post("/cognition/preturn", json={
        "agent_id": agent, "messages": [], "host_key": "initial", "require_fresh": True,
    }).json()
    assert first["continuity_freshness"]["fresh"]
    parent = client.post("/cognition/commit", json={
        "agent_id": agent, "host_key": "initial", "snapshot_token": first["snapshot_token"],
        "user_message": "check", "assistant_response": "no change",
    }).json()
    child = dict(agent_id=agent, messages=[], host_key="next", parent_host_key="initial",
                 require_fresh=True)

    def finish():
        with psycopg.connect(dsn) as conn:
            act = parent["act_id"]
            args = dict(reducer_version="act_residue_v1", task_id=parent["reduction_task_id"],
                        input_hash=_reduction_input_hash(conn, agent, act))
            if delay is None:
                act_reduction.mark_act_reduction_terminal_failure(
                    conn, agent, act, error_code="model_error", **args)
            else:
                time.sleep(delay)
                assert apply_act_reduction(conn, agent, act, residues=[], **args).status == "no_residue"

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(finish)
        result = client.post("/cognition/preturn", json=child)
        task.result()
    if delay is None:
        assert result.status_code == 409
        assert result.json()["detail"] == {"reduction_status": "terminal_failure", "retryable": False}
        return
    if delay > 0.35:
        assert result.status_code == 503
        result = client.post("/cognition/preturn", json=child)
    assert result.is_success, result.text
    assert result.json()["continuity_freshness"]["reduction_status"] == "no_residue"
    assert result.json()["line_version"] == first["line_version"]


def test_old_openclaw_outbox_replay_does_not_reparent_or_consume_next_snapshot(stack):
    client, dsn = stack
    scope = {"agent_id": str(uuid.uuid4()), "session_id": str(uuid.uuid4())}
    assert client.post("/context/bootstrap", json=scope).is_success
    extra = dict(projection_scope="accepted_durable_turn", admission_generation="1")
    request = dict(**scope, platform="openclaw", host_key="old", user_message="question",
                   snapshot_policy="latest_session", parent_policy="latest_session", extra=extra)
    original = client.post("/cognition/commit", json=request).json()
    snapshot = client.post("/cognition/preturn", json={**scope, "messages": []}).json()
    request["extra"] = {**extra, "admission_parent_id": "entry"}
    retried = client.post("/cognition/commit", json=request).json()
    assert retried["duplicate"] and retried["act_id"] == original["act_id"]
    assert client.post("/cognition/commit", json={**request, "user_message": "different"}).status_code == 409
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT used_by_act_id FROM cognitive_snapshots WHERE token=%s",
                            (snapshot["snapshot_token"],)).fetchone() == (None,)


def test_explicit_snapshot_cannot_cross_agent_session_or_act(stack):
    client, dsn = stack
    agent, other, session = (str(uuid.uuid4()) for _ in range(3))
    for owner in (agent, other):
        assert client.post("/context/bootstrap", json={"agent_id": owner}).is_success
    request = dict(agent_id=agent, session_id=session, host_key="original")
    snapshot = client.post("/cognition/preturn", json={**request, "messages": []}).json()
    request.update(snapshot_token=snapshot["snapshot_token"], user_message="review")
    for changed in (dict(agent_id=other), dict(session_id=str(uuid.uuid4())), dict(host_key="other")):
        assert client.post("/cognition/commit", json={**request, **changed}).status_code == 409
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT used_by_act_id FROM cognitive_snapshots WHERE token=%s",
                            (request["snapshot_token"],)).fetchone() == (None,)
    assert client.post("/cognition/commit", json=request).is_success


@pytest.mark.parametrize("same_prompt", [False, True])
def test_openclaw_late_commit_cannot_consume_only_newer_turn(stack, same_prompt):
    client, dsn = stack
    scope = dict(agent_id=str(uuid.uuid4()), session_id=str(uuid.uuid4()), platform="openclaw")
    assert client.post("/context/bootstrap", json=scope).is_success

    def assemble(text):
        request = dict(**scope, messages=[], query=text)
        response = client.post("/cognition/preturn", json=request)
        assert response.is_success, response.text
        assert client.post("/cognition/preturn", json=request).json() == response.json()
        return response.json()["snapshot_token"]

    def commit(text, key):
        response = client.post("/cognition/commit", json={
            **scope, "host_key": key, "snapshot_policy": "latest_session",
            "parent_policy": "latest_session", "user_message": text, "assistant_response": "ok",
        })
        assert response.is_success, response.text
        return response.json()["act_id"]

    old = assemble("earlier")
    with psycopg.connect(dsn) as conn:
        conn.execute("UPDATE cognitive_snapshots SET lease_expires_at=clock_timestamp() WHERE token=%s",
                     (old,))
    second = "earlier" if same_prompt else "later"
    new = assemble(second)
    late_act = commit("earlier", "first")
    with psycopg.connect(dsn) as conn:
        assert conn.execute(
            "SELECT input_snapshot_token,metadata#>>'{continuity_resolution,snapshot_source}' "
            "FROM cognitive_acts WHERE id=%s", (late_act,),
        ).fetchone() == (None, "ambiguous" if same_prompt else "prompt_mismatch")
        assert conn.execute("SELECT used_by_act_id FROM cognitive_snapshots WHERE token=%s",
                            (new,)).fetchone() == (None,)
    actual = commit(second, "second")
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT input_snapshot_token FROM cognitive_acts WHERE id=%s",
                            (actual,)).fetchone() == (None if same_prompt else new,)


def test_cancelled_generation_releases_dependent_turn_without_new_decision(stack):
    client, dsn = stack
    scope = dict(agent_id=str(uuid.uuid4()), session_id=str(uuid.uuid4()))
    assert client.post("/context/bootstrap", json=scope).is_success
    initial = client.post("/cognition/preturn", json={
        **scope, "host_key": "cancelled", "messages": [], "platform": "hermes",
    }).json()
    request = dict(**scope, host_key="cancelled", snapshot_token=initial["snapshot_token"],
                   platform="hermes", status="failed", user_message="interrupted")
    cancelled = client.post("/cognition/commit", json=request)
    assert cancelled.is_success, cancelled.text
    assert client.post("/cognition/commit", json=request).json()["duplicate"]
    next_turn = client.post("/cognition/preturn", json={
        **scope, "host_key": "next", "parent_host_key": "cancelled",
        "require_fresh": True, "messages": [],
    })
    assert next_turn.is_success, next_turn.text
    assert next_turn.json()["continuity_freshness"]["reduction_status"] == "no_residue"
    assert next_turn.json()["line_version"] == initial["line_version"]
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT task_id,residue_count FROM cognitive_act_reductions WHERE act_id=%s",
                            (cancelled.json()["act_id"],)).fetchone() == (None, 0)


def test_action_reduction_keeps_the_last_pair_from_the_committed_journal(stack):
    from styx.workers.handlers.act_residue import (
        MAX_PROMPT_CHARS,
        _project_input,
        _projection_size,
    )

    client, dsn = stack
    agent = "last-pair"
    assert client.post("/context/bootstrap", json={"agent_id": agent}).is_success
    events = [
        {"kind": kind, "tool_event_id": f"call-{i}", "name": "run", "content": "x" * 700}
        for i in range(32)
        for kind in ("call", "result")
    ]
    events[-1]["content"] = "check " + "x" * 7988 + "DENIED"
    response = client.post(
        "/cognition/commit",
        json={"agent_id": agent, "host_key": "many-pairs", "tool_events": events},
    )
    assert response.is_success, response.text
    act = uuid.UUID(response.json()["act_id"])
    with psycopg.connect(dsn) as db:
        raw = load_act_reduction_input(db, agent, act)
        prompt, coordinates = _project_input(raw, agent_id=agent, act_id=act)
        assert _projection_size(prompt) <= MAX_PROMPT_CHARS
        assert prompt["actions_truncated"] and prompt["action_count"] == 64
        call, result = prompt["actions"][-2:]
        assert (call["ordinal"], result["ordinal"]) == (62, 63)
        assert {62, 63} <= coordinates.action_ordinals
        assert result["content"].startswith("check ") and result["content"].endswith("DENIED")
        assert len(raw["actions"][-1]["content"]) == 8000
        apply_act_reduction(
            db,
            agent,
            act,
            reducer_version="act_residue_v1",
            input_hash=_reduction_input_hash(db, agent, act),
            residues=[
                {
                    "kind": "episode",
                    "causal_role": "updated_belief",
                    "content": "Отказано в доступе.",
                    "confidence": 0.9,
                    "embedding": _Embedding().embed("DENIED"),
                    "evidence_refs": [{"source": "action", "ordinal": n} for n in (62, 63)],
                }
            ],
        )
