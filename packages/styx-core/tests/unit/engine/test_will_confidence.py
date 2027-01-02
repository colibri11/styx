"""Same causal paths, different support. No clocks, embeddings or inference."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from styx.engine import inertia, will


def trace(key, *links, role="choice", event=None, topics=("routing",)):
    return inertia.Fact(
        key,
        key,
        role,
        links,
        frozenset([event]) if event else frozenset(),
        frozenset(topics),
        own=role == "choice",
    )


def forecast(path, history=(), *, neutral=False):
    facts = [f for f, _ in path]
    dynamics = inertia.analyse([*history, *facts], [f.key for f in [*history, *facts]])
    if neutral:
        dynamics = replace(dynamics, resistance={})
    roots = [
        SimpleNamespace(
            trace_id=f.key,
            cognitive_act_id=f.act,
            content_hash=f.key.split("-")[0],
            causal_role=f.role,
            line_provenance="validated_act_residue",
            predecessor_ids=[facts[i - 1].key] if i else [],
            confidence=q,
        )
        for i, (f, q) in enumerate(path)
    ]
    return will.extrapolate(roots, dynamics=dynamics)


def route(q=1.0):
    return [(trace("south"), 1.0), (trace("north"), q)]


def report(key, q, use="conflict", *, event=None):
    role = "unresolved_tension" if use == "conflict" else "updated_belief"
    return trace(key, (use, "north"), role=role, event=event or key), q


def trials(hold, count=3, topics=("routing",)):
    facts = []
    for i in range(count):
        initial = trace(f"start{i}", topics=topics)
        decision = trace(
            f"answer{i}", ("maintained" if hold else "revised", initial.key)
        )
        audit = trace(
            f"audit{i}",
            ("confirmed", decision.key),
            role="updated_belief",
            event=str(i),
        )
        facts.extend((initial, decision, audit))
    return facts


def branch(path, *args, **kwargs):
    [result] = forecast(path, *args, **kwargs)["branches"]
    return result


def direction(b):
    return {c["root"]: c["direction"] for c in b["coordinates"]}


def test_erosion_pause_and_recovery_do_not_make_a_doubt_into_a_destination():
    path = route()
    original = branch(path)
    assert direction(original)[2] > 0
    for i in range(1, 5):
        path.append(report(str(i), 0.2))
        b = branch(path)
        assert direction(b) == direction(original)
        assert b["confidence"] == pytest.approx(1 - i / 5)
        for key in ("strength", "speed", "magnitude"):
            assert b[key] == pytest.approx(original[key] * b["confidence"], abs=1e-6)
    for i in (5, 6):
        path.append(report(str(i), 0.2))
        assert forecast(path)["status"] == "undirected"
        b = branch(path)
        assert b["magnitude"] == b["strength"] == b["confidence"] == 0
        assert all(
            c["now"] == c["next"] == c["then"] and not c["direction"]
            for c in b["coordinates"]
        )
    path.append(report("support", 0.6, "confirmed"))
    restored = branch(path)
    assert 0 < restored["confidence"] < 1
    assert direction(restored) == direction(original)
    assert not forecast(path)["tension_roots"]


def test_initial_strength_and_verified_experience_change_sensitivity_only():
    path = [*route(0.8), report("warning", 0.1)]
    base = branch(path)
    stiff = branch(path, trials(True))
    open_ = branch(path, trials(False))
    partial = branch(path, trials(True, topics=("routing", "freight")))
    assert branch(path, trials(True, topics=("inventory",))) == base
    assert branch(path, trials(True), neutral=True) == base
    assert partial["transferred"]
    assert (
        0
        < open_["confidence"]
        < base["confidence"]
        < partial["confidence"]
        < stiff["confidence"]
        < 0.8
    )
    assert direction(stiff) == direction(open_) == direction(base)
    for b in (stiff, open_, partial):
        assert b["magnitude"] == pytest.approx(
            base["magnitude"] * b["confidence"] / base["confidence"], abs=2e-6
        )
        assert [c["now"] for c in b["coordinates"]] == [
            c["now"] for c in base["coordinates"]
        ]
    assert forecast([*route(0.1), report("warning", 0.1)])["status"] == "undirected"
    path.append(report("another", 0.1))
    assert branch(path, trials(True))["confidence"] < stiff["confidence"]
    assert branch(path, trials(False))["confidence"] < open_["confidence"]
    path.append(report("check", 0.3, "confirmed"))
    assert (
        branch(path, trials(True))["confidence"]
        > branch(path, trials(False))["confidence"]
    )


def test_replays_and_retractions_do_not_manufacture_evidence():
    path = [*route(), report("warning", 0.3)]
    first = branch(path)
    repeated = report("copy", 0.3, event="warning")
    assert branch([*path, repeated]) == first
    retelling = trace("story", ("retold", "warning"), role="updated_belief")
    assert branch([*path, (retelling, 1.0)]) == first
    second = report("other", 0.3)
    assert branch([*path, second])["confidence"] < first["confidence"]
    retract = trace("error", ("rejected", "other"), role="updated_belief", event="test")
    assert branch([*path, second, (retract, 1.0)]) == first


def test_confirmation_of_a_measurement_is_not_a_new_position_or_a_second_vote():
    path = [*route(), report("warning", 0.3)]
    expected = branch(path)
    for previous, key in (("warning", "copy"), ("copy", "followup")):
        note = trace(key, ("confirmed", previous), role="updated_belief", event=key)
        path.append((note, 0.95))
        assert branch(path) == expected


def test_abrupt_reversal_requires_a_real_alternative_with_its_own_support():
    # Same choice as the first point, now independently observed with low
    # confidence. A succession of doubts alone never asserts that choice.
    weak = (trace("south-return"), 0.05)
    path = [*route(), report("first", 0.6)]
    competing = forecast([*path, weak])
    assert competing["status"] == "competing"
    old, recent = competing["branches"]
    assert old["confidence"] == 0.4 and recent["confidence"] == 0.05
    assert direction(old)[2] > 0 > direction(recent)[2]
    path.append(report("second", 0.4))
    assert forecast(path)["status"] == "undirected"
    reversed_ = forecast([*path, weak])
    assert reversed_["status"] == "directed"
    assert reversed_["branches"] == [recent]
    assert direction(recent)[1] > 0 and recent["magnitude"] < old["magnitude"]
    # The same last observation need not overcome a stronger initial position.
    resistant = forecast([*path, weak], trials(True))
    assert resistant["status"] == "competing"
    assert resistant["branches"][1] == recent
    assert resistant["branches"][0]["confidence"] > old["confidence"]


def test_hypothetical_withdrawal_counts_only_new_losses_and_keeps_history():
    facts = [
        trace("report", role="updated_belief"),
        trace("backup", role="updated_belief"),
        trace("copy", ("retold", "report"), role="updated_belief"),
        trace("dependent", ("derived", "copy"), role="updated_belief"),
        trace("decision", ("derived", "dependent")),
        trace("unavailable", ("derived", "missing")),
    ]
    facts.extend(
        trace(str(i), ("derived", "report"), ("derived", "backup")) for i in range(99)
    )
    ids = [f.key for f in facts]
    before = inertia.analyse(facts, ids)
    assert inertia.preview_withdrawal(facts, ids, "report") == {
        "copy",
        "dependent",
        "decision",
    }
    assert not inertia.preview_withdrawal(facts, ids, "missing")
    assert not inertia.preview_withdrawal(facts, ids, "backup")
    assert inertia.analyse(facts, ids) == before
    assert [f.key for f in facts] == ids
    actual = inertia.analyse(
        [*facts, trace("error", ("rejected", "report"))], [*ids, "error"]
    )
    assert actual.experience.review_count == before.experience.review_count + 1
    assert actual.inactive - before.inactive == {"report", "copy", "dependent"}


def test_preview_never_splits_a_mixed_summary_or_counts_hidden_rows():
    def check(mixed):
        facts = [replace(trace("old"), successor="summary")]
        if mixed:
            facts.append(replace(trace("other"), successor="summary"))
        facts += [
            trace("summary", role="consolidated"),
            trace("direct", ("derived", "old")),
            trace("plan", ("derived", "summary")),
        ]
        roots = ["summary", "direct", "plan"]
        return inertia.preview_withdrawal(facts, roots, "summary")

    assert check(False) == {"direct", "plan"}
    assert check(True) == {"plan"}


def test_loss_of_a_ground_is_local_and_copies_cannot_protect_it():
    path = [
        (trace("source", role="updated_belief"), 1),
        (trace("backup", role="updated_belief"), 1),
        (trace("copy", ("retold", "source"), role="updated_belief"), 1),
        (
            trace(
                "position",
                ("derived", "source"),
                ("derived", "copy"),
                ("derived", "backup"),
            ),
            1,
        ),
    ]
    assert branch(path)["confidence"] == 1
    path.append((trace("error", ("rejected", "source"), role="updated_belief"), 1))
    assert branch(path)["confidence"] == 0.5
    path.append((trace("error2", ("rejected", "backup"), role="updated_belief"), 1))
    assert forecast(path)["status"] == "undirected"


def test_independent_support_allows_more_erosion_without_gaining_a_new_direction():
    baseline = branch(route())
    path = [*route(), *(report(f"positive{i}", 1, "confirmed") for i in range(3))]
    for i in range(4):
        assert direction(branch(path)) == direction(baseline)
        assert branch(path)["confidence"] == 1 - i / 4
        path.append(report(f"negative{i}", 1))
    assert forecast(path)["status"] == "undirected"


def test_ambiguous_and_self_reported_objections_do_not_direct_movement():
    warning, q = report("warning", 0.5)
    for f in (
        replace(warning, links=(*warning.links, ("conflict", "south"))),
        replace(warning, events=frozenset()),
    ):
        result = forecast([*route(), (f, q)])
        assert result["tension_roots"] == [3]
        assert result["branches"] == forecast(route())["branches"]


def test_frozen_undirected_projection_cannot_assert_movement():
    result = forecast([*route(), report("warning", 1.0)])
    assert will.Continuation.model_validate(result).model_dump() == result
    result["branches"][0]["coordinates"][0]["direction"] = 1.0
    with pytest.raises(ValueError):
        will.Continuation.model_validate(result)
