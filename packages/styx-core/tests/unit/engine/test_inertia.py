"""Dynamics can be tested without a worker, an embedding or a wall clock."""

from dataclasses import replace

import pytest
from styx.engine.inertia import Fact, Trial, analyse, estimate


def fact(key, *links, events=(), role="choice", topics=("survey",)):
    return Fact(key, key, role, links, frozenset(events), frozenset(topics), own=role == "choice")


def evaluate(*history):
    return analyse(list(history), [f.key for f in history if not f.successor])


def test_no_prior_character_and_bidirectional_update():
    target = fact("new")
    assert estimate(target, []) is None
    keep = Trial("a", target.topics, True)
    change = Trial("b", target.topics, False)
    assert estimate(target, [keep]).balance > 0
    assert estimate(target, [change]).balance < 0
    assert estimate(target, [keep, change]).balance == 0
    assert estimate(target, [keep, change, change]).balance < 0
    assert estimate(target, [keep, keep]).balance > estimate(target, [keep]).balance
    assert estimate(fact("other", topics=("delivery",)), [keep]) is None
    related = estimate(fact("other", topics=("survey", "imaging")), [keep])
    assert related.transferred and 0 < related.balance < estimate(target, [keep]).balance


def test_repetition_or_self_confirmation_does_not_train_resistance():
    a = fact("a")
    b = fact("b", ("maintained", "a"))
    c = fact("c", ("confirmed", "b"))
    d = fact("d", ("conflict", "a"), role="unresolved_tension")
    for other in (c, replace(c, events=frozenset({"e"}), links=(*c.links, ("retold", "a")))):
        result = evaluate(a, b, other, d)
        assert not result.resistance and result.experience.trials == 0
    checked = replace(c, events=frozenset({"e"}))
    result = evaluate(a, b, checked, replace(checked, key="repeat"), d)
    assert result.resistance["d"].inertia == 1
    assert result.experience.trials == result.experience.external_events == 1
    contrary = fact("contrary", ("rejected", "b"), events=["opposite"])
    assert not evaluate(a, b, checked, contrary, d).resistance
    assert not evaluate(a, b, checked, replace(d, links=(("conflict", "missing"),))).resistance


def test_revoke_only_dependent_paths_and_keep_history():
    base = fact("base")
    second = fact("other")
    repeated = fact("copy", ("retold", "base"), role="updated_belief")
    both = fact("both", ("derived", "copy"), ("derived", "other"))
    changed = fact("correction", ("rejected", "base"), role="updated_belief")
    only = fact("only", ("derived", "copy"))
    result = evaluate(base, second, repeated, both, only, changed)
    notes = {x.root: x for x in result.experience.roots}
    assert result.inactive == {"base", "copy"}
    assert notes[4].active_grounds == 1 and notes[4].state == "current"
    assert notes[5].state == "review" and notes[5].grounds == [3]
    assert result.experience.review_count == 1
    with pytest.raises(ValueError):
        result.experience.check_visible(2)


def test_transform_and_forgetting_never_create_trials():
    a = replace(fact("a"), successor="merge")
    b = replace(fact("b", ("maintained", "a")), successor="merge")
    c = replace(fact("c", ("confirmed", "b"), events=["result"]), successor="merge")
    d = fact("d", ("conflict", "next"), role="unresolved_tension")
    next_choice = fact("next")
    merged = fact("merge", role="consolidated")
    history = [a, b, c, merged, next_choice, d]
    assert evaluate(*history).resistance["d"].inertia == 1
    assert not evaluate(a, b, c, next_choice, d).resistance


def test_same_actor_does_not_connect_unrelated_topics():
    delivery = fact("logistics", topics=("Logistics",))
    accounting = fact("ledger", topics=("Finance",))
    examples = [Trial("x", delivery.topics, True), Trial("y", accounting.topics, False)]
    assert estimate(delivery, examples).inertia == 1
    assert estimate(accounting, examples).inertia == 0


def test_single_position_and_challenge_do_not_invent_a_second_route():
    from types import SimpleNamespace

    from styx.engine.will import extrapolate

    def compute(held, confidence):
        original = fact("position")
        question = fact(
            "challenge", ("conflict", original.key), role="unresolved_tension", events=["reading"]
        )
        facts = []
        for i in range(3):
            a = fact(f"basis{i}")
            b = fact(f"reply{i}", ("maintained" if held else "revised", a.key))
            c = fact(f"check{i}", ("confirmed", b.key), events=[f"check{i}"], role="updated_belief")
            facts.extend((a, b, c))
        result = evaluate(*facts, original, question)
        # Only two points participate in this branch. The older, resolved
        # trials affect its response through their shared topic.
        roots = [
            SimpleNamespace(
                trace_id=f.key,
                cognitive_act_id=f.key,
                content_hash=f.key,
                causal_role=f.role,
                line_provenance="validated_act_residue",
                predecessor_ids=[original.key] if i else [],
                confidence=confidence if not i else confidence * 0.5,
            )
            for i, f in enumerate((original, question))
        ]
        return extrapolate(roots, dynamics=result)["branches"][0]

    keep = compute(True, 1)
    change = compute(False, 1)
    weak = compute(True, 0.2)

    def direction(row):
        return {c["root"]: c["direction"] for c in row["coordinates"]}

    assert direction(keep) == direction(change) == direction(weak) == {1: 0}
    assert keep["strength"] > change["strength"] > 0
    assert weak["strength"] == pytest.approx(keep["strength"] * 0.2, abs=1e-6)
    assert keep["magnitude"] == change["magnitude"] == weak["magnitude"] == 0


def test_frozen_experience_is_optional_bounded_and_never_reducer_evidence():
    import json

    from styx.storage.act_reduction import ActReductionConflict, _project_input_snapshot
    from styx.storage.cognition import build_system_prompt_addition

    history = evaluate(fact("A"), fact("B", ("retold", "A")))
    data = history.experience.model_dump()

    def render(budget):
        return build_system_prompt_addition(
            will={
                "projection_status": "ready",
                "formed": True,
                "projection_available": True,
                "root_count": 2,
                "carrier_text": "quoted",
                "diagnostics": {"experience": data},
            },
            pending=[],
            traces=[],
            cognitive_posture={},
            prompt_max_chars=budget,
        )

    full = render(16000)
    assert "experience_context" in full and "experience_context" not in render(len(full) - 1)
    assert "experience_context" not in _project_input_snapshot({"system_prompt_addition": full})
    lines = full.splitlines()
    body = json.loads(lines[1])
    body["experience_context"]["roots"][0]["grounds"] = [3]
    lines[1] = json.dumps(body)
    with pytest.raises(ActReductionConflict):
        _project_input_snapshot({"system_prompt_addition": "\n".join(lines)})


def test_delivering_the_original_event_again_cannot_verify_a_decision():
    a = fact("base", events=["check"])
    b = fact("choice", ("maintained", "base"))
    c = fact("replay", ("confirmed", "choice"), events=["check"], role="updated_belief")
    d = fact("retelling", ("retold", "base"), events=["summary"])
    assert evaluate(a, b, c, d).experience.trials == 0
    assert evaluate(a, b, c, d).experience.choices == 2
    assert (
        evaluate(a, b, replace(c, events=frozenset({"new"}), supported=False)).experience.trials
        == 0
    )
    assert evaluate(a, b, replace(c, events=frozenset({"new"}), act=b.act)).experience.trials == 0


def test_only_a_later_deliberate_decision_can_settle_review():
    a = fact("source", role="updated_belief")
    b = fact("plan", ("derived", "source"))
    c = fact("correction", ("rejected", "source"), role="updated_belief")
    d = fact("stand", ("maintained", "plan"))
    assert evaluate(a, b, d, c).experience.review_count == 1
    assert evaluate(a, b, c, replace(d, own=False)).experience.review_count == 1
    result = evaluate(a, b, c, d)
    assert result.experience.review_count == 0
    assert result.inactive == {"source", "plan"}
    assert next(x for x in result.experience.roots if x.root == 2).grounds == [1]


def test_retracting_the_only_source_also_affects_later_uses_of_its_summary():
    original = replace(fact("report", role="updated_belief"), successor="summary")
    summary = fact("summary", role="consolidated")
    hold = fact("hold", ("derived", "summary"))
    # The correction arrived during the transformation, naming the original.
    correction = fact("correction", ("rejected", "report"), role="updated_belief")
    alone = evaluate(original, summary, hold, correction)
    assert alone.experience.review_count == 1
    assert alone.inactive == {"summary"}
    assert next(x for x in alone.experience.roots if x.root == 2).active_grounds == 0
    other = replace(fact("independent", role="updated_belief"), successor="summary")
    both = evaluate(original, other, summary, hold, correction)
    assert both.experience.review_count == 0
    assert next(x for x in both.experience.roots if x.root == 2).active_grounds == 1


@pytest.mark.parametrize("order", ["MR", "RM"])
def test_shared_receipt_never_selects_a_response_by_reference_order(order):
    initial = [fact("A"), fact("B"), fact("M", ("maintained", "A")), fact("R", ("revised", "B"))]
    tip = [fact("C"), fact("D", ("conflict", "C"), role="unresolved_tension")]
    shared = fact("E", *(("confirmed", k) for k in order), events=["E"], role="updated_belief")
    ambiguous = evaluate(*initial, shared, *tip)
    assert not ambiguous.resistance and ambiguous.experience.trials == 0
    checks = [fact("check" + k, ("confirmed", k), events=[k + "-event"]) for k in order]
    for prefix in ([], [shared]):
        separate = evaluate(*initial, *prefix, *checks, *tip)
        assert separate.experience.trials == 2
        assert separate.resistance["D"].balance == 0
    # Several residues in one report can quote the same receipt.
    split = [replace(shared, key=k + "-report", links=(("confirmed", k),)) for k in order]
    assert not evaluate(*initial, *split, *tip).resistance


@pytest.mark.parametrize("order", ["XY", "YX"])
def test_settle_objections_individually_or_by_deciding_the_position(order):
    rows = [
        fact("seed"),
        fact("response", ("maintained", "seed")),
        fact("checked", ("confirmed", "response"), events=["outcome"]),
        fact("A"),
    ]
    rows += [fact(k, ("conflict", "A"), role="unresolved_tension") for k in order]
    both = evaluate(*rows)
    assert both.experience.review_count == 1 and not both.resistance
    rows.append(fact("clearY", ("rejected", "Y")))
    remaining = evaluate(*rows)
    assert remaining.experience.review_count == 1
    assert set(remaining.resistance) == {"X"}
    assert remaining.inactive == {"Y"}
    for resolution in [fact("done", ("rejected", "X")), fact("decide", ("maintained", "A"))]:
        resolved = evaluate(*rows, resolution)
        assert resolved.experience.review_count == 0 and not resolved.resistance
        assert {"X", "Y"} <= resolved.inactive


def test_reversal_after_consolidation_depends_on_new_outcomes():
    history = []
    tip = [fact("current"), fact("objection", ("conflict", "current"), role="unresolved_tension")]
    for i in range(9):
        old, choice, receipt = f"base-{i}", f"held-{i}", f"verdict-{i}"
        history.extend(
            [
                fact(old),
                fact(choice, ("maintained", old)),
                fact(
                    receipt,
                    ("confirmed" if i < 4 else "rejected", choice),
                    events=[receipt],
                    role="updated_belief",
                ),
            ]
        )
        if i == 3:
            history = [replace(f, successor="night") for f in history] + [
                fact("night", role="consolidated")
            ]
        dynamics = evaluate(*history, *tip)
        assert dynamics.experience.trials == i + 1
        assert dynamics.resistance["objection"].balance == pytest.approx(
            (min(4, i + 1) - max(0, i - 3)) / (i + 2)
        )


def test_two_distinct_verdicts_for_one_act_do_not_choose_a_sibling():
    a = fact("A")
    b = fact("B")
    m = fact("M", ("maintained", "A"))
    r = replace(fact("R", ("revised", "B")), act=m.act)
    checks = [
        fact("first", ("confirmed", "M"), events=["receipt1"]),
        fact("second", ("confirmed", "R"), events=["receipt2"]),
    ]
    for outcomes in (checks, checks[::-1]):
        assert evaluate(a, b, m, r, *outcomes).experience.trials == 0


@pytest.mark.parametrize("verdict,expected", [("confirmed", 0.5), ("rejected", -0.5)])
def test_exact_external_verdict_needs_one_matching_retained_choice(verdict, expected):
    from styx.engine.inertia import DecisionCheck

    first = fact("basis")
    decision = replace(fact("choice", ("maintained", "basis")), calls=frozenset({2}))
    audit = replace(
        fact("report", events=["obs"], role="updated_belief"),
        checks=(DecisionCheck("choice", 2, verdict),),
    )
    tip = [fact("next"), fact("objection", ("conflict", "next"), role="unresolved_tension")]
    learned = evaluate(first, decision, audit, *tip)
    assert learned.experience.trials == 1
    assert learned.resistance["objection"].balance == expected
    assert (
        evaluate(first, decision, audit, replace(audit, key="dup", act="again")).experience.trials
        == 1
    )
    # Replacing the original basis in a summary preserves the original coordinates.
    slept = [replace(f, successor="night") for f in (first, decision, audit)]
    assert evaluate(*slept, fact("night", role="consolidated")).experience.trials == 1
    for invalid in [
        replace(decision, own=False),
        replace(decision, supported=False),
        replace(decision, calls=frozenset({1})),
        replace(decision, links=()),
        replace(decision, role="goal"),
    ]:
        assert evaluate(first, invalid, audit, *tip).experience.trials == 0
    for wrong in [
        replace(audit, events=frozenset({"obs", "other"})),
        replace(audit, links=(("derived", "basis"),)),
        replace(audit, links=(("retold", "decision"),)),
        replace(audit, links=(("rejected" if verdict == "confirmed" else "confirmed", "choice"),)),
    ]:
        assert evaluate(first, decision, wrong, *tip).experience.trials == 0
    # The same audit can also confirm a forecast. It does not become
    # a second strategy choice because the model cited that forecast.
    forecast = fact("forecast", role="updated_belief")
    for refs in [((verdict, "forecast"),), ((verdict, "choice"), (verdict, "forecast"))]:
        report = replace(audit, links=refs)
        assert evaluate(first, decision, forecast, report, *tip).experience.trials == 1
    sibling = replace(decision, key="other")
    assert evaluate(first, decision, sibling, audit, *tip).experience.trials == 0
    mismatch = replace(audit, links=((verdict, "other"),))
    assert (
        evaluate(first, decision, replace(sibling, act="another"), mismatch, *tip).experience.trials
        == 0
    )


def test_checked_choice_without_a_known_prior_never_teaches_a_strategy():
    from styx.engine.inertia import DecisionCheck

    choice = replace(fact("today"), calls=frozenset({0}))
    receipt = replace(
        fact("evaluation", role="updated_belief", events=["inspection"]),
        checks=(DecisionCheck("today", 0, "confirmed"),),
    )
    plain = evaluate(choice, receipt)
    assert plain.evaluated == {"today": True}
    assert not plain.trials_by_act and plain.experience.trials == 0
    retraction = fact("retraction", ("rejected", "evaluation"), role="updated_belief")
    assert not evaluate(choice, receipt, retraction).evaluated
    conflict = replace(
        receipt,
        key="failure",
        act="failure",
        events=frozenset({"second"}),
        checks=(DecisionCheck("today", 0, "rejected"),),
    )
    assert not evaluate(choice, receipt, conflict).evaluated
    assert not evaluate(choice, replace(receipt, checks=())).evaluated


def test_consistent_explicit_link_to_channel_choice_is_not_erased_by_observation():
    from styx.engine.inertia import DecisionCheck

    prior = fact("before")
    decision = fact("said", ("revised", "before"))
    outcome = replace(
        fact("inspection", ("confirmed", "said"), events=["report"], role="updated_belief"),
        checks=(DecisionCheck("said", 0, "confirmed"),),
    )
    assert evaluate(prior, decision, outcome).experience.trials == 1
    # No aliasing by act unless the reducer itself cited the exact choice.
    assert not evaluate(prior, decision, replace(outcome, links=())).evaluated
    assert not evaluate(prior, replace(decision, calls=frozenset({1})), outcome).evaluated
    assert not evaluate(prior, decision, replace(outcome, links=(("rejected", "said"),))).evaluated
