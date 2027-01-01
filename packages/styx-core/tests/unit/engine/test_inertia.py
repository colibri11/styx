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


def test_resistance_changes_direction_but_confidence_only_scales_displacement():
    from types import SimpleNamespace

    from styx.engine.will import extrapolate

    def compute(held, confidence):
        original = fact("position")
        question = fact("challenge", ("conflict", original.key), role="unresolved_tension")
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
                confidence=confidence,
            )
            for i, f in enumerate((original, question))
        ]
        return extrapolate(roots, dynamics=result)["branches"][0]

    keep = compute(True, 1)
    change = compute(False, 1)
    weak = compute(True, 0.2)

    def direction(row):
        return {c["root"]: c["direction"] for c in row["coordinates"]}

    assert direction(keep)[1] > 0 > direction(change)[1]
    assert direction(keep) == direction(weak)
    assert weak["magnitude"] == pytest.approx(keep["magnitude"] * 0.2, abs=1e-6)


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
