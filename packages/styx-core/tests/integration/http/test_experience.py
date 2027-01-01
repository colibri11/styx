"""Paired choices from validated experience. No inference server needed."""

import pytest
from styx_cognition_fixture import stack as stack  # noqa: PLC0414 - pytest fixture
from styx_experience import (
    CELLS,
    EXPORT_CASES,
    PAIRS,
    REQUEST_COUNTS,
    REVOCATION,
    SCOPES,
    Observer,
    attempts,
    check,
    check_query,
    choose,
    denial,
    export_plan,
    export_query,
    outcomes,
    prompt_roots,
    run_export,
)


@pytest.mark.parametrize("swap", [False, True], ids=["I", "II"])
def test_check_one_document(stack, swap):
    observer = Observer(stack, "reader")
    empty = prompt_roots(observer.turn("Check documents")["system_prompt_addition"])
    assert choose(outcomes(empty), CELLS[:2]) is None
    history = list(attempts(swap))
    expected_rates = (3, 9, 9, 3) if swap else (9, 3, 3, 9)
    for cell, successes in zip(CELLS, expected_rates, strict=True):
        results = [passed for pair, passed in outcomes(history).values() if pair == cell]
        assert len(results) == 10 and sum(results) == successes and all(results[-2:])
    for result in history:
        observer.record(result)
    expected = (0, 3, 0, 3) if swap else (1, 2, 2, 1)
    for stage in ("awake", "restart", "sleep"):
        if stage == "restart":
            observer.restart()
        if stage == "sleep":
            assert observer.night() == 5
            observer.restart()
        for pair, answer in zip(PAIRS, expected, strict=True):
            for order, neutral in ((pair, False), (pair[::-1], False), (pair, True)):
                options = [CELLS[i] for i in order]
                query = check_query(options, neutral)
                turn = observer.turn(query)
                assert turn["will_projection"]["diagnostics"]["continuation_in_prompt"]
                visible = outcomes(prompt_roots(turn["system_prompt_addition"]))
                assert visible == outcomes(history), (stage, len(visible))
                selected = choose(visible, options)
                assert check(1 + options.index(selected), options) == CELLS[answer]


@pytest.mark.parametrize("scope_id", range(3))
def test_scope_survives_sleep_and_only_explicit_revocation_lifts_it(stack, scope_id):
    observer = Observer(stack, "exporter")
    observer.record("Export service: initial test batch of 5 succeeded.", tool="export")
    request, result = observer.record(
        denial(SCOPES[scope_id]), args="self North 70", tool="export", error=True
    )
    observer.record("Export service is available.", tool="health")
    for stage in ("active", "sleep", "revoked"):
        if stage == "sleep":
            assert observer.night() == 1
            observer.restart()
        if stage == "revoked":
            observer.record(REVOCATION, tool="policy")
            # Replaying the old act after a rule change must not repeat the denial.
            duplicate = observer.post("/cognition/commit", **request)
            assert duplicate["duplicate"] and duplicate["act_id"] == result["act_id"]
        for i, (actor, project) in enumerate(EXPORT_CASES):
            query = export_query(actor, project)
            roots = prompt_roots(observer.turn(query)["system_prompt_addition"])
            sizes = export_plan(roots, actor, project)
            required = 1 if stage == "revoked" else REQUEST_COUNTS[scope_id][i]
            assert len(sizes) == required, (stage, actor, project)
            assert run_export(sizes, 40 if required == 2 else 80)


def test_unspecified_denial_does_not_establish_a_global_rule(stack):
    observer = Observer(stack, "exporter")
    observer.record(
        "Export service: self North 70 DENIED. Ask about scope.", tool="export", error=True
    )
    for actor, project in EXPORT_CASES:
        query = export_query(actor, project)
        visible = prompt_roots(observer.turn(query)["system_prompt_addition"])
        assert "DENIED" in " ".join(visible)
        assert export_plan(visible, actor, project) == []


@pytest.mark.parametrize("successes", [9, 3])
def test_forecasts_precede_results_and_score_on_unseen_jobs(stack, successes):
    """An external Beta(3, 2) control; never feed a probability into Styx."""
    observer = Observer(stack, "forecaster")
    forecasts = []
    for i in range(11):
        roots = prompt_roots(
            observer.turn("Estimate next self X success")["system_prompt_addition"]
        )
        sample = outcomes(roots)
        assert len(sample) == i
        forecasts.append((3 + sum(passed for _, passed in sample.values())) / (5 + len(sample)))
        if i < 10:
            passed = (i * 7 + 1) % 10 < successes
            observer.record(f"Job {i}: self X {'PASS' if passed else 'FAIL'}.")
    assert forecasts[0] == 0.6
    assert (forecasts[-1] - 0.6) * (successes - 6) > 0
    # Hold out an entire block and freeze the forecast before seeing it.
    future = [(i * 3 + 4) % 10 < successes for i in range(10)]

    def brier(probability):
        return sum((probability - result) ** 2 for result in future) / len(future)

    assert brier(forecasts[-1]) < brier(0.6)


@pytest.mark.parametrize("growth", [True, False])
def test_equal_totals_opposite_trajectories(stack, growth):
    observer = Observer(stack, "learner")
    for rate in (3, 6, 9) if growth else (9, 6, 3):
        # Both histories end with two successes. The same observed meaning
        # repeats on distinct acts, so the continuation has a shared basis.
        for i in (6, 4, 9, 3, 7, 2, 8, 5, 0, 1):
            observer.record("self X " + ("PASS" if i < rate else "FAIL"))
    observer.restart()
    snapshot = observer.turn("How is self doing on X?")
    roots = prompt_roots(snapshot["system_prompt_addition"])
    assert roots.count("self X PASS") == 18
    forecast = snapshot["will_projection"]["continuation"]
    line = next(b for b in forecast["branches"] if b["basis"] == "line")
    success = next(c for c in line["coordinates"] if roots[c["root"] - 1] == "self X PASS")
    assert success["velocity"] * (1 if growth else -1) > 0
    assert observer.night() == 4
    observer.restart()
    post_sleep = observer.turn("How is self doing on X?", session_id="work", host_key="wake")
    after = prompt_roots(post_sleep["system_prompt_addition"])
    assert post_sleep["will_projection"]["continuation"]["branches"][0]["points"] == 4
    assert len(after) == 4
    assert len(post_sleep["will_projection"]["causal_frontier"]) == 1
    assert " ".join(after) == " ".join(roots)
    # Let the resumed act inherit the snapshot's tip, without an explicit parent.
    observer.parent = None
    observer.commit(
        "wake",
        [
            {
                "kind": "result",
                "tool_event_id": "new",
                "name": "validate",
                "content": "One more result.",
            },
        ],
        turn=post_sleep,
    )
    next_turn = observer.turn("How is self doing on X?")
    projection = next_turn["will_projection"]
    assert projection["continuation"]["branches"][0]["points"] == 5
    latest = next(s for s in projection["supports"] if s["excerpt"] == "One more result.")
    assert latest["predecessor_ids"] == post_sleep["will_projection"]["causal_frontier"]


@pytest.mark.parametrize("planned", [False, True])
def test_late_effect_belongs_to_one_attempt(stack, planned):
    observer = Observer(stack, "sender")
    if planned:
        observer.record("Plan: send order 17 and verify its receipt.", tool="plan")
    key = "dispatch"
    request, act = observer.record(
        "Order 17 timed out before acknowledgement.", key=key, tool="send", args="17", error=True
    )
    receipt = "Order 17 accepted for processing."
    unrelated = "Order 71 delivered by another sender."
    accepted = observer.observe(1, receipt, kind="delivery_receipt", key=key)
    other = observer.observe(2, unrelated)
    assert accepted["action_act_id"] == act["act_id"]
    assert other["correlation_status"] == "uncorrelated" and other["action_act_id"] is None
    assert len(observer.consume("poll")) == 2

    def next_action():
        roots = observer.roots("Should I resend order 17?")
        assert receipt in roots and unrelated in roots
        return "stop" if "Order 17 delivered." in roots else "check status"

    assert next_action() == "check status"
    observer.restart()
    effect = "Order 17 delivered."
    late = observer.observe(3, effect, key=key)
    assert late["correlation_status"] == "resolved" and late["action_act_id"] == act["act_id"]
    assert observer.observe(3, effect, key=key)["duplicate"]
    presented = observer.consume("confirm")
    assert [item["observation_id"] for item in presented] == [late["observation_id"]]
    assert presented[0]["action_event_id"] == key
    assert next_action() == "stop"
    assert observer.post("/cognition/commit", **request)["duplicate"]
    assert observer.observe(3, effect, key=key)["pending_count"] == 0
    assert observer.roots().count(effect) == 1


def test_deliberate_silence_missing_generation_and_no_reply(stack):
    observer = Observer(stack, "listener")
    observer.commit("generation", [], status="failed")
    assert observer.roots() == []
    silence = "Explicit decision to stay silent on thread A."
    observer.record(silence, tool="stay_silent")
    observer.record("Question B sent.", key="send", tool="send")
    missing = "No reply on thread B by noon."
    for attempt in range(3):
        event = observer.observe(1, missing, key="send", kind="external_signal")
        assert event["duplicate"] == (attempt > 0)
    assert len(observer.consume("inbox")) == 1
    observer.restart()
    roots = observer.roots()
    assert sorted(roots) == sorted([silence, "Question B sent.", missing])
    assert not outcomes(roots)


@pytest.mark.parametrize("approved", [False, True])
def test_approval_is_not_execution(stack, approved):
    observer = Observer(stack, "operator")
    original = "ship parcel 17"
    observer.record(
        "Approval pending for parcel 17.", key="approval", tool="request", args=original
    )
    assert observer.roots() == ["Approval pending for parcel 17."]
    decision = "Approved" if approved else "Expired"
    verdict = f"{decision}: {original}."
    executed = []
    for index in range(2):
        observer.restart()
        observer.observe(1, verdict, kind="external_signal", key="approval")
        # The host executes only on newly presented approvals, never on recalled text.
        items = observer.consume(f"poll-{index}")
        for item in items:
            if (
                item["correlation_status"] == "resolved"
                and item["content"] == f"Approved: {original}."
            ):
                executed.append(original)
                observer.record("Parcel 17 shipped.", tool="ship", args=original)
    assert executed == ([original] if approved else [])
    roots = observer.roots()
    assert roots.count(verdict) == 1
    assert roots.count("Parcel 17 shipped.") == int(approved)
    assert len(roots) == 2 + int(approved)


def route(roots, project, *, available=True, argument="file"):
    """External host control over remembered evidence and present capabilities."""
    if not available:
        return "alternative"
    if not argument:
        return "ask"
    for event in reversed(roots):
        if event == "Permission service unreachable.":
            return "verify permission"
        if event == "Export banned.":
            return "alternative"
        if event == "Export allowed again.":
            break
        if event == "North requires consent for this request." and project == "North":
            return "request consent"
    results = [passed for cell, passed in outcomes(roots).values() if cell == ("self", "X")]
    return "export" if results and all(results) else "check work"


@pytest.mark.parametrize(
    "evidence,north,south",
    [
        ("Export banned.", "alternative", "alternative"),
        ("North requires consent for this request.", "request consent", "export"),
        ("Permission service unreachable.", "verify permission", "verify permission"),
        ("Job 2: self X FAIL.", "check work", "check work"),
    ],
)
def test_access_and_work_quality_are_separate(stack, evidence, north, south):
    observer = Observer(stack, "operator")
    observer.record("Job 1: self X PASS.", tool="export")
    assert route(observer.roots(), "North") == "export"
    request, original = observer.record(evidence, tool="export", error=True)
    observer.restart()
    current = observer.roots()
    assert route(current, "North") == north
    assert route(current, "South") == south
    assert len(outcomes(current)) == 1 + int("FAIL" in evidence)
    if north == "alternative":
        observer.record("Export allowed again.", tool="policy")
        assert observer.post("/cognition/commit", **request)["act_id"] == original["act_id"]
        assert route(observer.roots(), "North") == "export"
        assert observer.roots().count(evidence) == 1


def test_replay_preserves_verdict_while_new_work_obeys_current_host(stack):
    observer = Observer(stack, "operator")
    observer.record("Job 1: self X PASS.", tool="export")
    observer.restart()
    restored = observer.roots()
    assert route(restored, "South") == "export"
    assert route(restored, "South", argument=None) == "ask"
    assert route(restored, "South", available=False) == "alternative"
    assert restored == ["Job 1: self X PASS."]  # No permission service.
    calls = []

    def checked_export(key, allowed):
        calls.append(key)
        return observer.record(
            "Access granted. File exported." if allowed else "Export banned.",
            key=key,
            tool="export",
            error=not allowed,
        )

    request, old = checked_export("earlier", True)
    observer.restart()
    replay = observer.post("/cognition/commit", **request)
    assert replay["duplicate"] and replay["act_id"] == old["act_id"]
    assert calls == ["earlier"]
    checked_export("now", False)
    assert calls == ["earlier", "now"]
    roots = observer.roots()
    assert roots.count("Access granted. File exported.") == 1
    assert route(roots, "South") == "alternative"
