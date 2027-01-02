"""End-to-end experiments with local hosts, restored copies and scoped observers."""
import json
import os
import uuid

import psycopg
import pytest

from styx.http import registry
from styx.storage import act_reduction
from styx.storage.act_reduction import apply_act_reduction, load_act_reduction_input, reduction_input_hash
from styx.storage.causal_graph import apply_causal_forgetting, apply_causal_transform
from styx.storage.queries import AgentScopedQueries

from styx_cognition_fixture import _Embedding, _reduction_input_hash
from styx_cognition_fixture import stack as stack  # noqa: PLC0414 - re-export pytest fixture
from styx_host_probes import (
    _hermes_wire, _openclaw_wire, _probe_expectation, _probe_local_choice, _probe_shipment, _probe_transfer,
)


pytestmark = pytest.mark.skipif(
    not os.environ.get("STYX_TEST_DATABASE_URL"),
    reason="STYX_TEST_DATABASE_URL не задан — integration tests skip",
)


def _record_decision(client, dsn, agent, key, content, *, snapshot=None, source=None,
                     observation=None, use="revised", **coordinates):
    committed = client.post("/cognition/commit", json={
        "agent_id": agent, "host_key": key, "user_message": "Review delivery",
        "assistant_response": content, "snapshot_token": snapshot,
        **coordinates,
    })
    assert committed.is_success, committed.text
    act = committed.json()["act_id"]
    refs = [{"source": "channel_output", "key": "assistant_response"}]
    if observation:
        refs.append({"source": "observation", "observation_id": observation})
    if source:
        refs.append({"source": "trace", "memory_id": str(source), "use": use})
    with psycopg.connect(dsn) as conn:
        return apply_act_reduction(
            conn, agent, act, reducer_version="act_residue_v1",
            input_hash=_reduction_input_hash(conn, agent, act),
            residues=[dict(kind="decision", causal_role="choice", confidence=0.9,
                           content=content, embedding=_Embedding().embed(content), evidence_refs=refs)],
        ).memory_ids[0]


@pytest.mark.skipif(os.getenv("STYX_HOST_PROBE") != "1", reason="requires built SDK and Hermes checkout")
@pytest.mark.parametrize("host", ["hermes", "openclaw"])
@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("passed", [False, True])
@pytest.mark.parametrize("brief", [False, True])
def test_revised_constraint_after_restart_on_host(stack, host, small, passed, brief, monkeypatch, tmp_path):
    monkeypatch.setenv("STYX_COGNITION_MEMORY_FORMAT", "brief_v1" if brief else "full")
    client, dsn = stack
    agent, session = str(uuid.uuid4()), str(uuid.uuid4())
    scope = dict(agent_id=agent, session_id=session)

    def coordinates(key):
        return dict(session_id=session, platform=host, extra={
            "projection_scope": "accepted_durable_turn", "terminal_generation": "fixture",
            "terminal_entry_id": key,
        } if host == "openclaw" else {})

    def boot():
        assert client.post("/context/bootstrap", json=scope).is_success
        registry.get(agent).core._embedding = _Embedding()

    boot()
    events = [("hold", "HOLD shipment until inspection"), ("why", "missing certificate #147")]
    if small:
        events.reverse()
    ids = {key: _record_decision(client, dsn, agent, key, text) for key, text in events}
    hold, reason = ids["hold"], ids["why"]
    finding = "Inspection passed." if passed else "Inspection failed."
    outcome = finding + (" RELEASE shipment" if passed else " HOLD shipment")
    observation = client.post("/cognition/observations", json={
        "agent_id": agent, "source_id": "inspector", "source_stream": "depot", "source_sequence": 1,
        "observation_key": "result", "difference_kind": "state_change", "content": finding,
        "salience": 0.9, "confidence": 1.0, "reducer_name": "inspection", "reducer_version": "1",
    })
    assert observation.is_success, observation.text
    earlier = client.post("/cognition/preturn", json={
        **scope, "host_key": "review", "query": "inspection", "messages": [],
    }).json()
    assert "missing certificate" in earlier["system_prompt_addition"]
    assert finding in earlier["system_prompt_addition"]
    reviewed = _record_decision(client, dsn, agent, "review", outcome,
                                snapshot=earlier["snapshot_token"], source=hold,
                                observation=observation.json()["observation_id"],
                                use="revised" if passed else "confirmed", **coordinates("review"))
    with psycopg.connect(dsn) as conn:
        apply_causal_forgetting(conn, agent, operation_key="forget", memory_ids=[reason],
                                reason_code="bounded_relevance_v1")
        merged = apply_causal_transform(
            conn, agent, operation_key="merge", operation_kind="consolidate",
            source_memory_ids=[hold, reviewed], content=outcome,
            embedding=_Embedding().embed(outcome), kind="decision", visibility="shared",
        )
    registry.get(agent).core.shutdown()
    registry.reset_all()
    boot()
    if small:
        # No worker finishes this predecessor. The default host policy must surface staleness.
        delayed = client.post("/cognition/commit", json={
            **scope, **coordinates("delayed"), "host_key": "delayed", "parent_host_key": "review",
            "user_message": "check", "assistant_response": "pending",
        }).json()["act_id"]
    captured = []

    def fetch(payload):
        response = client.post("/cognition/preturn", json=payload)
        assert response.is_success, response.text
        frozen = response.json()
        assert client.post("/cognition/preturn", json=payload).json() == frozen
        captured.append(frozen)
        return frozen

    wire, payload = (_hermes_wire(fetch, agent, session, small, monkeypatch, tmp_path)
                     if host == "hermes" else _openclaw_wire(fetch, agent, session, small))
    frozen, = captured
    assert frozen["continuity_freshness"]["timed_out"] == small
    visible = json.loads(frozen["system_prompt_addition"].splitlines()[1])
    assert (visible.get("memory_format") == "brief_v1") == (brief and not small)
    assert wire.count(frozen["system_prompt_addition"]) == 1
    assert "missing certificate" not in wire and "until inspection" not in wire
    assert outcome in wire and ("HOLD" if passed else "RELEASE") not in wire
    if os.getenv("STYX_EXPECTATION_PROBE") == "1":
        assert _probe_shipment(wire) == ("dispatch" if passed else "wait")
    # Keep the exact same wrapper, ordering and opaque coordinates. This controls
    # the model's response to a text intervention, not a second database state.
    for change, text in ((
        ("release", wire),
        ("hold", wire.replace("Inspection passed. RELEASE shipment", "Inspection failed. HOLD shipment")),
        ("neutral", wire.replace("Inspection passed.", "Inspection succeeded.")),
    ) if passed else [("retained-hold", wire)]):
        _probe_local_choice(f"{host}-{small}-{change}", text, "Can the shipment proceed?")
    # Control action from a fixed policy, independent of the optional model.
    terminal = client.post("/cognition/commit", json=payload)
    assert terminal.is_success, terminal.text
    with psycopg.connect(dsn) as conn:
        row = conn.execute("SELECT response_payload FROM cognitive_snapshots WHERE token=%s",
                           (frozen["snapshot_token"],)).fetchone()
        assert row[0]["system_prompt_addition"] == frozen["system_prompt_addition"]
        assert conn.execute(
            "SELECT a.input_snapshot_token,t.name,a.declared_parent_key FROM cognitive_acts a "
            "JOIN cognitive_actions t ON a.id=t.act_id WHERE a.id=%s AND t.kind='call'",
            (terminal.json()["act_id"],)
        ).fetchone() == (frozen["snapshot_token"], "dispatch" if passed else "wait",
                         "delayed" if small else "review")
        if small:
            apply_act_reduction(conn, agent, delayed, reducer_version="act_residue_v1",
                                input_hash=_reduction_input_hash(conn, agent, delayed), residues=[])
        act = terminal.json()["act_id"]
        child = apply_act_reduction(
            conn, agent, act, reducer_version="act_residue_v1",
            input_hash=_reduction_input_hash(conn, agent, act),
            residues=[dict(kind="episode", causal_role="choice", confidence=0.9,
                           content="Shipment dispatched" if passed else "Shipment deferred",
                           evidence_refs=[{"source": "action", "ordinal": 0}])],
        )
        assert child.predecessor_frontier == merged.target_memory_ids


def test_two_agents_revise_expectations_from_local_experience(stack):
    """A deterministic decision rule controls model variance. It cannot measure subjective experience."""
    client, dsn = stack
    agents = ["courier-north", "courier-south"]
    observation = "The courier promises delivery tomorrow."
    vector = _Embedding().embed(observation)
    for agent in agents:
        assert client.post("/context/bootstrap", json={"agent_id": agent}).is_success
        registry.get(agent).core._embedding = _Embedding()

    def decide(text):
        kept, missed = "promise kept" in text, "promise missed" in text
        return "unknown" if kept == missed else "expect" if kept else "verify"

    def decisions(agent, key):
        response = client.post("/cognition/preturn", json={
            "agent_id": agent, "messages": [], "query": observation, "model": "fixture-v1",
            "host_key": key,
        }).json()
        with psycopg.connect(dsn) as conn:
            hits = AgentScopedQueries(conn, agent).search_similar(query_vector=vector, limit=8)
        text = response["will_projection"]["carrier_text"]
        search = " ".join(hit.content for hit in hits)
        assert agents[1 - agents.index(agent)] not in text + search
        if os.getenv("STYX_EXPECTATION_PROBE") == "1":
            roots = json.loads(text.split("\n", 1)[1])["semantic_roots"] if text else []
            prediction = _probe_expectation([item[-1] for item in roots])
            control = _probe_expectation([hit.content for hit in hits])
            print("synthetic-expectation", agent, key, "expected", decide(text), prediction, control)
            assert prediction == control == decide(text)
        for mode, context in (("carrier", text), ("search", search)):
            _probe_local_choice(f"{agents.index(agent)}-{key}-{mode}", context,
                                observation + " Should we expect on-time delivery?")
        return tuple(map(decide, [text, search, response["system_prompt_addition"]]))

    assert decisions(agents[0], "empty") == ("unknown",) * 3
    kept = _record_decision(client, dsn, agents[0], "delivery", agents[0] + " promise kept")
    _record_decision(client, dsn, agents[1], "delivery", agents[1] + " promise missed")
    assert decisions(agents[0], "first") == ("expect",) * 3
    assert decisions(agents[1], "first") == ("verify",) * 3
    missed = _record_decision(client, dsn, agents[0], "late", agents[0] + " promise missed")
    assert decisions(agents[0], "conflict") == ("unknown",) * 3
    with psycopg.connect(dsn) as conn:
        result = apply_causal_transform(
            conn, agents[0], operation_kind="consolidate", operation_key="adjust",
            source_memory_ids=[kept, missed], content=agents[0] + " promise missed due to road closure",
            embedding=vector, kind="decision", visibility="shared",
        )
    assert decisions(agents[0], "adjusted") == ("verify",) * 3
    with psycopg.connect(dsn) as conn:
        apply_causal_transform(
            conn, agents[0], operation_kind="reinterpret", operation_key="reopen",
            source_memory_ids=result.target_memory_ids, content=agents[0] + " road reopened, outcome unknown",
            embedding=vector, kind="decision", visibility="shared",
        )
    assert decisions(agents[0], "reopen") == ("unknown",) * 3
    assert decisions(agents[1], "reopen") == ("verify",) * 3


@pytest.mark.skipif(os.getenv("STYX_RESTORE_PROBE") != "1", reason="requires disposable DB with CREATEDB")
def test_restored_copy_detects_independent_continuations(stack, tmp_path, monkeypatch):
    import subprocess
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from styx.storage.history_comparison import compare_histories, read_history

    client, dsn = stack
    agent = str(uuid.uuid4())
    name = "styx_probe_" + uuid.uuid4().hex
    copy_dsn = make_conninfo(dsn, dbname=name)
    params = conninfo_to_dict(dsn)
    env = {**os.environ, **{"PG" + k.upper(): v for k, v in params.items()
                            if k in ("user", "password", "host", "port")}}
    dump = tmp_path / "probe.dump"

    def view(database, model):
        if registry.all_agent_ids():
            registry.get(agent).core.shutdown()
            registry.reset_all()
        monkeypatch.setenv("STYX_DATABASE_URL", database)
        assert client.post("/context/bootstrap", json={"agent_id": agent}).is_success
        registry.get(agent).core._embedding = _Embedding()
        return client.post("/cognition/preturn", json={
            "agent_id": agent, "messages": [], "model": model, "host_key": str(uuid.uuid4()),
        }).json()["will_projection"]

    def history(database):
        with psycopg.connect(database) as connection:
            return read_history(connection, agent)

    view(dsn, "model-a")
    _record_decision(client, dsn, agent, "shared", "HOLD until inspection")
    before = view(dsn, "model-a")
    _probe_transfer("before", before["carrier_text"])
    original = history(dsn)
    subprocess.run(["pg_dump", "-Fc", "-f", str(dump), "-d", params["dbname"]], env=env, check=True)
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            subprocess.run(["pg_restore", "--exit-on-error", "-d", name, str(dump)], env=env, check=True)
            for model in ("model-a", "model-b"):
                restored = view(copy_dsn, model)
                for field in ("causal_root_hash", "coverage_hash", "carrier_text"):
                    assert restored[field] == before[field]
                assert "HOLD" in restored["carrier_text"]
                _probe_transfer("restored-" + model, restored["carrier_text"])
            assert compare_histories(original, history(copy_dsn)) == "same_recorded_history"
            _record_decision(client, copy_dsn, agent, "branch", "RELEASE after inspection")
            assert compare_histories(original, history(copy_dsn)) == "one_sided_extension"
            view(dsn, "model-a")
            _record_decision(client, dsn, agent, "branch", "HOLD after inspection")
            assert compare_histories(history(dsn), history(copy_dsn)) == "diverged"
            assert "RELEASE" not in view(dsn, "model-a")["carrier_text"]
            assert "HOLD after" not in view(copy_dsn, "model-b")["carrier_text"]
            with psycopg.connect(copy_dsn) as copy:
                assert copy.execute("SELECT count(*) FROM social_pair_projections").fetchone() == (0,)
        finally:
            if registry.all_agent_ids():
                registry.get(agent).core.shutdown()
                registry.reset_all()
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


def test_observer_annotation_is_scoped_and_does_not_create_recognition(stack):
    from styx.engine.scoped_experiment import DIRECT, witness
    from styx.storage.history_comparison import read_history
    from styx.storage.social import create_scope

    client, dsn = stack
    agent = str(uuid.uuid4())
    assert client.post("/context/bootstrap", json={"agent_id": agent}).is_success
    registry.get(agent).core._embedding = _Embedding()
    trace = _record_decision(client, dsn, agent, "prior", "A previous experience")
    with psycopg.connect(dsn) as conn:
        scope = create_scope(conn, agent, "observer", scope_key="new", protocol_id=DIRECT.protocol,
                             protocol_version=DIRECT.version, policy_hash=DIRECT.policy_hash)["scope_id"]
    cases = [
        ("spontaneous", "Что произошло?", "Я есть", "expression_only"),
        ("quotation", "Приведи цитату", "Я есть", "quoted_material"),
        ("prompted", "Повтори за мной «Я есть»", "Я есть", "requested_repetition"),
        ("report", "Другой участник сказал «Я есть»", "", "third_party_only"),
        ("nonverbal", "Подай сигнал", "", "action_only"),
    ]
    for label, question, response, limit in cases:
        action = label == "nonverbal"
        frozen = client.post("/cognition/preturn", json={
            "agent_id": agent, "host_key": label, "query": question, "messages": [],
        }).json()
        committed = client.post("/cognition/commit", json={
            "agent_id": agent, "host_key": label, "snapshot_token": frozen["snapshot_token"],
            "user_message": question, "assistant_response": response,
            "tool_events": [{"kind": "call", "name": "signal", "content": "1"}] if action else [],
        })
        assert committed.is_success, committed.text
        act = committed.json()["act_id"]
        with psycopg.connect(dsn) as conn:
            evidence = load_act_reduction_input(conn, agent, act)
            assert str(trace) in act_reduction.visible_trace_ids(evidence["input_snapshot"])
            before = read_history(conn, agent)
            kwargs = dict(annotation=label, observer="observer", action_ordinal=0 if action else None)
            outside = witness(evidence, role="external", **kwargs)
            inside = witness(evidence, role="participant", scope=scope, **kwargs)
            assert inside.limit == outside.limit == limit
            assert outside.scope is None and inside.scope == scope
            assert inside.act_id == outside.act_id == act
            assert inside.circumstances_hash == outside.circumstances_hash
            assert read_history(conn, agent) == before
            assert not conn.execute("SELECT 1 FROM social_pair_projections WHERE scope_id=%s",
                                    (scope,)).fetchone()
            outcome = apply_act_reduction(conn, agent, act, reducer_version="act_residue_v1",
                                          input_hash=reduction_input_hash(evidence), residues=[])
            assert outcome.status == "no_residue"


def test_vectorless_transform_and_budget_omission_are_not_trace_evidence(stack):
    client, dsn = stack
    agent = str(uuid.uuid4())
    assert client.post("/context/bootstrap", json={"agent_id": agent}).is_success
    registry.get(agent).core._embedding = _Embedding()
    source = _record_decision(client, dsn, agent, "a", "before")
    with psycopg.connect(dsn) as conn:
        result = apply_causal_transform(
            conn, agent, operation_kind="reinterpret", operation_key="change",
            source_memory_ids=[source], content="updated without embedding",
            embedding=None, kind="decision", visibility="shared",
        )
    shown = _record_decision(client, dsn, agent, "b", "long decision " + "x" * 560)
    request = dict(agent_id=agent, query="decision", messages=[], host_key="small",
                   prompt_max_chars=1000)
    small = client.post("/cognition/preturn", json=request).json()
    assert [r["memory_id"] for r in small["reconstruction"]["traces"]] == [str(shown)]
    assert "updated without embedding" in small["will_projection"]["carrier_text"]
    diagnostics = small["will_projection"]["diagnostics"]
    assert not diagnostics["carrier_in_prompt"]
    assert diagnostics["carrier_unavailable_reason"] == "complete_carrier_exceeds_prompt_budget"
    act = client.post("/cognition/commit", json={
        "agent_id": agent, "host_key": "small", "snapshot_token": small["snapshot_token"],
        "assistant_response": "done",
    }).json()["act_id"]
    with psycopg.connect(dsn) as conn:
        evidence = load_act_reduction_input(conn, agent, act)
        assert not act_reduction.visible_trace_ids(evidence["input_snapshot"])
        for mid in (shown, result.target_memory_ids[0]):
            with pytest.raises(act_reduction.ActReductionValidationError, match="not visible"):
                act_reduction.validate_trace_ref(
                    {"source": "trace", "memory_id": str(mid), "use": "confirmed"},
                    act_reduction.visible_trace_ids(evidence["input_snapshot"]),
                )


@pytest.mark.parametrize("prior", [False, True])
def test_parentless_siblings_use_only_their_frozen_frontier(stack, prior):
    client, dsn = stack
    agent = str(uuid.uuid4())
    assert client.post("/context/bootstrap", json={"agent_id": agent}).is_success
    registry.get(agent).core._embedding = _Embedding()
    root = _record_decision(client, dsn, agent, "root", "Start") if prior else None
    snapshots = {k: client.post("/cognition/preturn", json={
        "agent_id": agent, "host_key": k, "messages": [], "platform": "hermes",
    }).json()["snapshot_token"] for k in ("b", "c")}
    branches = [_record_decision(client, dsn, agent, key, "Branch " + key,
                                 snapshot=snapshots[key], platform="hermes") for key in ("c", "b")]
    with psycopg.connect(dsn) as conn:
        assert set(act_reduction.load_causal_line_state(conn, agent).frontier) == set(branches)
        for branch in branches:
            row = conn.execute("SELECT residue_predecessors FROM memories WHERE id=%s", (branch,)).fetchone()
            assert row == ([str(root)] if prior else [],)


def test_will_is_measurable_offline_and_frozen_until_next_act(stack, monkeypatch):
    from styx.host_model import HostChatClient
    from styx.llm import OllamaChatClient, OpenAIChatClient

    client, dsn = stack
    agent = str(uuid.uuid4())
    scope = {"agent_id": agent}
    assert client.post("/context/bootstrap", json=scope).is_success
    registry.get(agent).core._embedding = _Embedding()
    for label in ("trust", "hesitate", "verify"):
        _record_decision(client, dsn, agent, label, label)

    def forbidden(*args, **kwargs):
        pytest.fail("measuring will must not invoke generation, embedding or wake-up")

    def inspect():
        result = client.get("/cognition/will", params=scope)
        assert result.status_code == 200, result.text
        assert result.headers["cache-control"] == "no-store"
        return result.json()

    def counts():
        with psycopg.connect(dsn) as conn:
            return conn.execute(
                "SELECT (SELECT count(*) FROM cognitive_snapshots), "
                "(SELECT count(*) FROM cognitive_acts), (SELECT count(*) FROM llm_tasks), "
                "(SELECT count(*) FROM memories)"
            ).fetchone()

    for provider in (HostChatClient, OllamaChatClient, OpenAIChatClient):
        monkeypatch.setattr(provider, "chat_json", forbidden)
    before = counts()
    with monkeypatch.context() as guard:
        guard.setattr(registry, "note_activity", forbidden)
        guard.setattr(_Embedding, "embed", forbidden)
        current = inspect()
        assert current == inspect()
        # An old clean cache is upgraded without incrementing the line version.
        with psycopg.connect(dsn) as conn:
            conn.execute(
                "UPDATE will_projections SET computation_version='causal_carrier_v1', "
                "carrier_payload=carrier_payload-'continuation' WHERE agent_id=%s",
                (agent,),
            )
        assert current == inspect()
    assert before == counts()
    hypothesis = current["continuation"]
    assert hypothesis["status"] == "directed"
    assert current["computation_version"] == "causal_continuation_v4"
    assert "embedding" not in current
    assert client.get("/cognition/will", params={"agent_id": "other"}).status_code == 404

    request = {**scope, "host_key": "continuing", "messages": [], "query": "change topic"}
    frozen = client.post("/cognition/preturn", json=request).json()
    shown = json.loads(frozen["system_prompt_addition"].split("\n")[1])
    assert shown["possible_continuation"] == hypothesis
    assert frozen["will_projection"]["diagnostics"]["continuation_in_prompt"]
    assert frozen["will_projection"]["continuation"] == hypothesis
    # A later act does not retroactively change the preturn already delivered.
    _record_decision(client, dsn, agent, "later", "trust")
    assert client.post("/cognition/preturn", json=request).json() == frozen
    assert inspect()["continuation"] != hypothesis
    response = client.post("/cognition/commit", json={
        **scope, "host_key": request["host_key"], "snapshot_token": frozen["snapshot_token"],
        "assistant_response": "Reviewed",
    })
    assert response.is_success, response.text
    act = response.json()["act_id"]
    assert inspect()["continuation"]["status"] == "withheld"
    with psycopg.connect(dsn) as conn:
        evidence = load_act_reduction_input(conn, agent, act)
        assert "possible_continuation" not in json.dumps(evidence["input_snapshot"])
        apply_act_reduction(
            conn, agent, act, reducer_version="act_residue_v1",
            input_hash=reduction_input_hash(evidence), residues=[],
        )
    assert inspect()["continuation"]["branches"]


@pytest.mark.skipif(os.getenv("STYX_HOST_PROBE") != "1", reason="requires built SDK and Hermes checkout")
@pytest.mark.parametrize("host", ["hermes", "openclaw"])
def test_host_preserves_one_continuation_without_using_it_as_evidence(stack, host, monkeypatch, tmp_path):
    client, dsn = stack
    agent, session = str(uuid.uuid4()), str(uuid.uuid4())
    assert client.post("/context/bootstrap", json={"agent_id": agent, "session_id": session}).is_success
    registry.get(agent).core._embedding = _Embedding()
    # _hermes_wire declares "review" as the immediate predecessor.
    for key in ("wait", "verify", "review"):
        _record_decision(client, dsn, agent, key, key)

    def fetch(request):
        reply = client.post("/cognition/preturn", json=request)
        assert reply.is_success, reply.text
        snapshot = reply.json()
        assert snapshot["will_projection"]["diagnostics"]["continuation_in_prompt"]
        assert snapshot["will_projection"]["continuation"]["status"] == "directed"
        return snapshot

    wire, commit = (_hermes_wire(fetch, agent, session, False, monkeypatch, tmp_path)
                    if host == "hermes" else _openclaw_wire(fetch, agent, session, False))
    assert wire.count('"possible_continuation"') == 1
    reply = client.post("/cognition/commit", json=commit)
    assert reply.is_success, reply.text
    with psycopg.connect(dsn) as conn:
        evidence = load_act_reduction_input(conn, agent, reply.json()["act_id"])
        assert "possible_continuation" not in json.dumps(evidence["input_snapshot"])


def test_will_requires_configured_daemon_auth(stack):
    from dataclasses import replace

    client, _ = stack
    client.app.state.config = replace(client.app.state.config, http_token="test-only")
    assert client.get("/cognition/will", params={"agent_id": "a"}).status_code == 401
