"""Real HTTP, ledger, worker, scheduler and restart. Only model responses are scripted."""

import json
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import psycopg
import pytest
from styx.cli import main
from styx.storage import will_recovery as recovery
from styx.storage.act_reduction import ActReductionConflict, load_act_reduction_input
from styx_cognition_fixture import stack as stack  # noqa: PLC0414
from styx_experience import Observer, Transcript


class Counter(Transcript):
    fail = False
    calls = 0
    prefix = ""

    def chat_json(self, messages, **kwargs):
        self.calls += 1
        assert "possible_continuation" not in messages[-1]["content"]
        if self.fail:
            return {}
        result = super().chat_json(messages, **kwargs)
        for residue in result.get("residues", []):
            residue["content"] = self.prefix + residue["content"]
        return result


def failed(obs, key="broken", parent=None, platform="hermes"):
    result = obs.post(
        "/cognition/commit",
        session_id="separate-private-session",
        host_key=key,
        platform=platform,
        parent_host_key=parent,
        user_message="PRIVATE-REQUEST",
        tool_events=[
            {"kind": "result", "content": "PRIVATE-RESULT", "tool_event_id": key, "name": "test"}
        ],
    )
    obs.reducer.fail = True
    obs.drain()
    obs.reducer.fail = False
    return UUID(result["act_id"])


def inspect(obs):
    calls = obs.reducer.calls
    with psycopg.connect(obs.dsn) as db:
        before = db.execute("SELECT count(*) FROM llm_tasks").fetchone()
        results = []
        for _ in range(2):
            r = obs.client.get("/cognition/will", params={"agent_id": obs.agent})
            assert r.status_code == 200 and r.headers["cache-control"] == "no-store", r.text
            results.append(r.json())
        assert before == db.execute("SELECT count(*) FROM llm_tasks").fetchone()
    assert results[0] == results[1]
    assert obs.reducer.calls == calls
    assert "private" not in json.dumps(results[0]["diagnostics"]).lower()
    return results[0]


@pytest.mark.parametrize("scenario", ["isolated", "parent", "clipped", "clean", "unknown"])
def test_line_health_before_after_sleep_and_restart(stack, scenario):
    obs = Observer(stack, "sample", Counter())
    if scenario in {"isolated", "parent", "unknown"}:
        failed(obs, platform=None if scenario == "unknown" else "hermes")
        if scenario == "parent":
            failed(obs, "dependent", "broken")
            assert obs.reducer.calls == 1  # blocked before inference
    obs.reducer.prefix = "Test outcome " * 50 if scenario == "clipped" else ""
    for text in ("first", "second", "third"):
        obs.record(text)
    obs.reducer.prefix = ""
    blocked = scenario in {"parent", "unknown"}

    def check():
        current = inspect(obs)
        d = current["diagnostics"]
        assert d["historical_failure_count"] == (scenario == "isolated")
        assert d["required_failure_count"] == (scenario == "parent")
        assert d["unresolved_failure_count"] == blocked
        assert current["projection_status"] == ("degraded" if blocked else "ready")
        assert ("required_parent_failure" in d["continuation_withheld_reasons"]) == (
            scenario == "parent"
        )
        turn = obs.turn("continue", session_id="work")
        public = turn["will_projection"]
        assert public["continuation"] == current["continuation"]
        prompt = json.loads(turn["system_prompt_addition"].split("\n")[1])
        if blocked:
            assert current["continuation"]["status"] == "withheld"
        expected = (
            not blocked
            and current["continuation"]["status"] == "directed"
            and not d["carrier_clipped"]
        )
        assert ("possible_continuation" in prompt) == expected
        assert public["diagnostics"]["continuation_in_prompt"] == expected
        return current, turn

    start, turn = check()
    if not blocked:
        assert start["continuation"]["status"] == "directed"
    if scenario == "clipped":
        assert start["diagnostics"]["root_text_status"] == "shortened"
        assert all(word in start["carrier_text"] for word in ("first", "second", "third"))
        assert (
            turn["will_projection"]["diagnostics"]["continuation_prompt_reason"]
            == "carrier_clipped"
        )
    if scenario == "isolated":
        assert start["reduction_failure_count"] == 1
        specific = obs.turn("ask", parent_host_key="broken")
        assert (
            "requested_parent_failure"
            in specific["will_projection"]["diagnostics"]["continuation_withheld_reasons"]
        )
        assert "possible_continuation" not in specific["system_prompt_addition"]
        missing = obs.turn("ask", parent_host_key="not-yet-recorded")
        assert (
            "requested_parent_missing"
            in missing["will_projection"]["diagnostics"]["continuation_withheld_reasons"]
        )
        assert "possible_continuation" not in missing["system_prompt_addition"]
        assert inspect(obs) == start
    snapshot = obs.turn("continue", session_id="work", host_key="next")
    _, result = obs.commit("next", [], turn=snapshot)
    with psycopg.connect(obs.dsn) as db:
        evidence = load_act_reduction_input(db, obs.agent, result["act_id"])
        assert evidence["input_snapshot"]
        assert "possible_continuation" not in json.dumps(evidence)
    obs.night()
    after, _ = check()
    obs.restart()
    assert check()[0] == after
    obs.record("new evidence")
    assert check()[0]["continuation"]["status"] == ("withheld" if blocked else "directed")


def test_operator_plan_revalidates_and_recovers_in_dependency_order(stack, capsys, monkeypatch):
    monkeypatch.setattr("styx.observability.logging.setup_logging", lambda **kw: None)
    obs = Observer(stack, "owner", Counter())
    root = failed(obs)
    args = ["will-recovery", "--agent-id", obs.agent]
    capsys.readouterr()
    assert main(args) == 0
    report = capsys.readouterr().out
    assert "private" not in report.lower()
    old = json.loads(report)["acts"][0]
    assert old["model_tasks"] == 1 and old["scope"] == "historical"
    obs.record("healthy")
    obs.record("valid")
    assert inspect(obs)["formed"]
    frozen = obs.turn("keep", host_key="frozen", session_id="work")
    child = failed(obs, "dependent", "broken")
    assert inspect(obs)["continuation"]["status"] == "withheld"
    assert obs.reducer.calls == 3
    with psycopg.connect(obs.dsn) as db:
        db.execute("SET TRANSACTION READ ONLY")
        first, second = recovery.preview(db, obs.agent)["acts"]
        assert first["dependent_acts"] == 1 and first["scope"] == "required"
        assert second["blocked"] == "parent_terminal_failure" and not second["model_tasks"]
        assert recovery.preview(db, "another", root)["acts"] == []

    def apply(agent, act, plan):
        with psycopg.connect(obs.dsn) as db:
            return recovery.apply_plan(db, agent, act, plan)["status"]

    with pytest.raises(ActReductionConflict):
        apply(obs.agent, root, old["plan"])
    with pytest.raises(ActReductionConflict):
        apply("another", root, first["plan"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: apply(obs.agent, root, first["plan"]), range(2)))
    assert sorted(results) == ["already_applied", "queued"]
    assert "pending_reduction" in inspect(obs)["diagnostics"]["continuation_withheld_reasons"]
    obs.drain()
    assert obs.reducer.calls == 4
    with psycopg.connect(obs.dsn) as db:
        [ready] = recovery.preview(db, obs.agent)["acts"]
        assert ready["retained_parents"] == 1
    assert main([*args, "--act-id", str(child), "--apply", ready["plan"]]) == 0
    obs.drain()
    assert obs.reducer.calls == 5
    assert apply(obs.agent, child, ready["plan"]) == "already_applied"
    assert inspect(obs)["reduction_failure_count"] == 0
    assert obs.turn("keep", host_key="frozen", session_id="work") == frozen
    with psycopg.connect(obs.dsn) as db:
        rows = db.execute(
            "SELECT a.prior_outcome->>'status', t.status, r.attempt_count, r.status, "
            "a.new_task_id=r.task_id FROM act_recovery_audit a "
            "JOIN cognitive_act_reductions r ON r.id=a.reduction_id "
            "JOIN llm_tasks t ON t.id=(a.prior_outcome->>'task_id')::uuid"
        ).fetchall()
        assert rows == [("terminal_failure", "done", 2, "applied", True)] * 2
        assert (
            db.execute(
                "SELECT count(*) FROM memory_lineage e JOIN memories m ON m.id=e.source_memory_id "
                "JOIN memories n ON n.id=e.target_memory_id WHERE m.cognitive_act_id=%s AND n.cognitive_act_id=%s",
                (root, child),
            ).fetchone()[0]
            == 1
        )


def test_ambiguous_fragments_stay_withheld_and_have_a_public_reason(stack):
    obs = Observer(stack, "ambiguous", Counter())
    # Three roots. One window around the first difference cannot also
    # disambiguate two equal quotations with a later difference.
    obs.reducer.prefix = "same " * 125
    for text in ("A", "B", "C"):
        obs.record(("left" if text == "A" else "right") + " tail" * 88 + text)
    for _ in range(2):
        projection = inspect(obs)
        d = projection["diagnostics"]
        assert d["root_text_status"] == "collision"
        assert d["indistinguishable_excerpt_groups"] == 1
        assert d["continuation_withheld_reasons"] == ["excerpt_collision"]
        assert projection["continuation"]["status"] == "withheld"
        assert "possible_continuation" not in obs.turn("continue")["system_prompt_addition"]
        obs.restart()


def test_late_observation_blocks_an_isolated_failure_even_on_cached_line(stack):
    obs = Observer(stack, "updates", Counter())
    failed(obs)
    obs.record("first")
    obs.record("next")
    before = inspect(obs)
    assert before["formed"] and before["diagnostics"]["historical_failure_count"] == 1
    obs.observe(1, "new result", key="broken")
    after = inspect(obs)
    assert after["line_version"] == before["line_version"]
    assert after["continuation"]["status"] == "withheld"
    assert after["diagnostics"]["unresolved_failure_count"] == 1
    assert after["diagnostics"]["historical_failure_count"] == 0


def test_preflight_refuses_changed_input_and_live_legacy_frontier(stack):
    obs = Observer(stack, "invalid", Counter())
    broken = failed(obs)
    legacy = failed(obs, "legacy", platform=None)
    with psycopg.connect(obs.dsn) as db:
        db.execute("UPDATE cognitive_acts SET channel_input='{}'::jsonb WHERE id=%s", (broken,))
        report = recovery.preview(db, obs.agent)
        assert report["estimated_model_calls_before_retries"] == 0
        assert {row["act_id"]: row["blocked"] for row in report["acts"]} == {
            str(broken): "changed_input",
            str(legacy): "live_frontier",
        }
        assert not db.execute("SELECT 1 FROM act_recovery_audit").fetchall()


def test_worker_retry_after_recovery_keeps_distinct_attempts(stack):
    from styx.storage import act_reduction as ledger
    from styx.workers.sweep.act_residue import run_act_residue_retry_sweep

    obs = Observer(stack, "retry", Counter())
    act_id = failed(obs)
    with psycopg.connect(obs.dsn) as db:
        [item] = recovery.preview(db, obs.agent)["acts"]
        outcome = recovery.apply_plan(db, obs.agent, act_id, item["plan"])
        digest = db.execute(
            "SELECT input_hash FROM cognitive_act_reductions WHERE act_id=%s", (act_id,)
        ).fetchone()[0]
        args = {
            "reducer_version": ledger.DEFAULT_REDUCER_VERSION,
            "input_hash": digest,
            "task_id": outcome["task_id"],
        }
        ledger.mark_act_reduction_running(db, obs.agent, act_id, **args)
        ledger.mark_act_reduction_retryable(db, obs.agent, act_id, error_code="transient", **args)
        db.execute(
            "UPDATE llm_tasks SET status='done', completed_at=now() WHERE id=%s",
            (outcome["task_id"],),
        )
        assert run_act_residue_retry_sweep(db).requeued == 1
        assert (
            db.execute(
                "SELECT count(DISTINCT payload->>'attempt_no') FROM llm_tasks WHERE payload->>'act_id'=%s",
                (str(act_id),),
            ).fetchone()[0]
            == 3
        )
    obs.drain()
    assert not inspect(obs)["reduction_failure_count"]
