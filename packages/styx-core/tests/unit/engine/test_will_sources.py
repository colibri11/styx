"""The same causal links govern learning, repeated reports and loss of support."""

from dataclasses import replace

import pytest
from styx.engine import inertia

from .test_will_confidence import branch, direction, report, trace


def external(key, source, *links, event=None, topics=("routing",)):
    return replace(
        trace(key, *links, event=event or key, role="updated_belief", topics=topics),
        source=source,
    )


def readings(provider="B", *, count=1, q=0.3):
    basis = external("basis", "A")
    data = [(basis, 1.0), (trace("north", ("derived", "basis")), 1.0)]
    for i in range(count):
        warning, _ = report(f"objection{i}", q)
        data.append((replace(warning, source=provider), q))
    return data


def checks(success, *, checker="test", topics=("routing",), n=10):
    results = []
    for i in range(n):
        p = external(f"p{i}", "B", topics=topics)
        v = external(f"v{i}", checker, ("confirmed" if success else "rejected", p.key))
        results.extend([p, v])
    return results


def analyse(facts):
    return inertia.analyse(facts, [f.key for f in facts if not f.successor])


def test_new_source_earns_influence_through_checked_claims_without_old_source():
    path = readings()
    first = branch(path)
    assert first["confidence"] == branch(readings(count=10))["confidence"] == 1
    assert branch(readings(None, count=10))["confidence"] == 1
    assert branch(path, checks(False))["confidence"] == 1
    once = branch(path, checks(True, n=1))
    later = branch(path, checks(True))
    assert 0.7 < later["confidence"] < once["confidence"] < 1
    assert direction(first) == direction(later)
    assert branch(readings("A"))["confidence"] == pytest.approx(0.7)
    assert branch(readings("C"), checks(True)) == first
    assert branch(path, checks(True, topics=("music",))) == first
    assert branch(path, checks(True, checker="B")) == first
    unrelated = readings()
    f, weight = unrelated.pop()
    unrelated.append((replace(f, topics=frozenset({"music"})), weight))
    assert branch(unrelated, checks(True, topics=("music",))) == first
    assert analyse(checks(True)).experience.trials == 0
    assert analyse([f for f, _ in path]).experience.review_count == 1


def test_replay_ambiguity_and_withdrawn_checks_cannot_manufacture_experience():
    p, v = checks(True, n=1)
    path = readings()
    expected = branch(path)
    for check in (
        replace(v, events=p.events),
        replace(v, events=frozenset()),
        replace(v, links=v.links + (("derived", p.key),)),
        replace(v, act=p.act),
        replace(v, own=True),
    ):
        assert branch(path, [p, check]) == expected
    assert branch(path, [p, v, external("revoked", "audit", ("rejected", v.key))]) == expected
    other = external("other", "B")
    joint = replace(v, links=v.links + (("confirmed", other.key),))
    assert branch(path, [p, other, joint]) == expected
    shared = replace(v, key="sibling", links=(("confirmed", other.key),))
    assert branch(path, [p, other, v, shared]) == expected
    assert branch(path, [p, v, replace(v, key="again", act="again")]) == branch(path, [p, v])


def test_objection_and_its_ground_have_distinct_roles():
    trust = trace("testimony", role="updated_belief")
    path = readings()
    f, q = path.pop()
    grounded = replace(f, links=(*f.links, ("derived", trust.key)))
    path.append((grounded, q))
    assert branch(path, [trust])["confidence"] == pytest.approx(0.7)
    loss = external("loss", "audit", ("rejected", trust.key))
    assert branch([*path, (loss, 1)], [trust])["confidence"] == 1
    ambiguous = replace(grounded, links=(*grounded.links, ("conflict", "basis")))
    assert branch([*path[:-1], (ambiguous, q)], [trust])["confidence"] == 1


def test_checked_failures_weaken_all_dependent_grounds_but_preserve_direct_verification():
    a = external("a", "B")
    b = external("b", "B")
    c = external("c", "B", topics=("music",))
    own = trace("own", role="updated_belief")
    copy = trace("copy", ("retold", "a"), role="updated_belief")
    dependent = trace("dependent", ("derived", "copy"))
    mixed = trace("mixed", ("derived", "a"), ("derived", "copy"), ("derived", "own"))
    protected = trace("protected", ("derived", "b"))
    other = trace("other", ("derived", "c"))
    proof = external("proof", "test", ("confirmed", "b"))
    history = [a, b, c, own, copy, dependent, mixed, protected, other, proof]
    before = analyse(history)
    after = analyse(history + checks(False))
    for key in ("dependent", "mixed", "protected", "other"):
        assert key not in before.ground_share
    assert 0 < after.ground_share["dependent"] < after.ground_share["mixed"] < 1
    assert "protected" not in after.ground_share and "other" not in after.ground_share
    assert not after.inactive.intersection({"a", "b", "c", "copy", "mixed"})
    assert analyse(history) == before


def test_late_discovery_and_retraction_of_a_common_event_recompute_existing_votes():
    path = readings("A", count=2)
    correction = external(
        "discovery", "audit", ("same_event", "objection0"), ("same_event", "objection1")
    )
    undo = external("undo", "audit", ("rejected", correction.key))
    assert branch(path)["confidence"] == pytest.approx(0.4)
    assert branch([*path, (correction, 1)])["confidence"] == pytest.approx(0.7)
    assert branch([*path, (correction, 1), (undo, 1)])["confidence"] == pytest.approx(0.4)
    assert branch(path)["confidence"] == pytest.approx(0.4)


def test_common_origin_prevents_self_validation_even_if_learned_late():
    p, v = checks(True, n=1)
    disclosure = external("link", "audit", ("same_event", p.key), ("same_event", v.key))
    path = readings()
    assert branch(path, [p, v])["confidence"] < 1
    assert branch(path, [p, v, disclosure])["confidence"] == 1
