"""Continuation is a tendency of a retained agent line, never a new memory."""

import json
from copy import deepcopy

import pytest
from styx.engine.causal_carrier import build_causal_carrier
from styx.storage.act_reduction import ActReductionConflict, _project_input_snapshot
from styx.storage.cognition import build_system_prompt_addition


def point(name, text, *parents, role="choice", act=None, confidence=1.0, **extra):
    return {
        "id": name,
        "content": text,
        "causal_role": role,
        "predecessor_ids": list(parents),
        "line_provenance": "validated_act_residue",
        "cognitive_act_id": act or name,
        "residue_ordinal": 0,
        "seq": ord(name),
        "created_at": "2027-01-01T00:00:00Z",
        "residue_confidence": confidence,
        **extra,
    }


def chain(*texts):
    return [point(chr(97 + i), text, *([chr(96 + i)] if i else [])) for i, text in enumerate(texts)]


def projection(rows, **kw):
    return build_causal_carrier(rows, **kw)["continuation"]


def by_text(carrier, branch=0):
    roots = json.loads(carrier["carrier_text"].split("\n", 1)[1])["semantic_roots"]
    return {roots[c["root"] - 1][-1]: c for c in carrier["continuation"]["branches"][branch]["coordinates"]}


def test_reverse_same_points_reverses_direction_and_projects_two_steps():
    for a, c in [("trust", "verify"), ("verify", "trust")]:
        rows = chain(a, "hesitate", c)
        line = build_causal_carrier(rows, max_supports=1)
        result = line["continuation"]
        assert result["status"] == "directed"
        [branch] = result["branches"]
        assert branch["points"] == 3 and 0 < branch["strength"] < 1
        coords = by_text(line)
        assert coords[a]["velocity"] < 0 < coords[c]["velocity"]
        assert branch["speed"] == pytest.approx(
            sum(abs(x["velocity"]) for x in coords.values()) / 2, abs=2e-6
        )
        for x in coords.values():
            assert x["velocity"] == pytest.approx(x["next"] - x["now"], abs=2e-6)
        assert coords[c]["now"] < coords[c]["next"] < coords[c]["then"]
        assert coords[a]["now"] > coords[a]["next"] > coords[a]["then"]
        for key in ("now", "next", "then"):
            assert sum(x[key] for x in coords.values()) == pytest.approx(1, abs=0.00001)
        noisy = [{**row, "created_at": "2028-01-01T00:00:00Z", "embedding": [1, 0]} for row in rows]
        assert projection(noisy[::-1]) == result
        assert projection([point("z", "SECRET", line_provenance="legacy"), *rows]) == result


def test_sustained_support_strength_history_and_reversal():
    short = projection(chain("check", "check"))
    repeated = projection(chain(*(["check"] * 6)))
    assert short["status"] == repeated["status"] == "sustained"
    assert repeated["branches"][0]["speed"] == 0
    assert repeated["branches"][0]["strength"] > short["branches"][0]["strength"] > 0
    assert projection(chain("a", "a", "b", "b")) != projection(chain("c", "d", "b", "b"))
    reversal = build_causal_carrier(chain("trust", "verify", "trust"))
    assert reversal["continuation"]["status"] == "competing"
    assert by_text(reversal, 0)["trust"]["velocity"] < 0 < by_text(reversal, 1)["trust"]["velocity"]


def test_act_is_one_point_and_sibling_acts_are_not_a_path():
    first = point("a", "original")
    left = point("b", "wait", "a")
    right = point("c", "check", "a")
    divergence = projection([first, left, right])
    assert divergence["status"] == "competing"
    assert [b["points"] for b in divergence["branches"]] == [2, 2]
    assert projection([first, {**left, "predecessor_ids": []}])["status"] == "insufficient"
    bundled = projection([first, left, {**right, "cognitive_act_id": "b", "residue_ordinal": 1}])
    assert bundled["status"] == "directed"
    assert bundled["branches"][0]["points"] == 2
    assert (
        projection([first, {**left, "predecessor_ids": [], "cognitive_act_id": "a"}])["status"]
        == "insufficient"
    )


def test_durable_affect_tensions_and_confidence():
    rows = chain("old", "new")
    rows.append(point("c", "hesitation", "a", act="b", role="unresolved_tension", residue_ordinal=1))
    rows.append(
        point(
            "d",
            "strain",
            "a",
            act="b",
            role="affective_coordinate",
            residue_ordinal=2,
            residue_affect={"valence_delta": -0.7, "arousal_delta": 0.9, "dominance_delta": 0.1},
        )
    )
    carrier = build_causal_carrier(rows)
    assert by_text(carrier)["strain"]["next"] > by_text(carrier)["new"]["next"]
    assert carrier["continuation"]["tension_roots"] == [3]
    [strong] = carrier["continuation"]["branches"]
    [weak] = projection([{**row, "residue_confidence": 0.15} for row in rows])["branches"]
    assert weak["strength"] < strong["strength"]
    assert weak["speed"] < strong["speed"]
    assert "strain" not in json.dumps(carrier["continuation"])


def test_no_hypothesis_on_corrupt_ambiguous_or_unavailable_line():
    assert projection([])["status"] == "insufficient"
    assert projection(chain("only"))["status"] == "insufficient"
    assert projection([point("a", "a", "b"), point("b", "b", "a")])["status"] == "withheld"
    assert projection([point("a", "a", "z"), point("b", "b", "a")])["status"] == "withheld"
    assert projection(chain("hold it", "hold off"), max_excerpt_chars=4)["status"] == "withheld"


def test_frozen_prediction_is_data_only_and_drops_before_evidence():
    carrier = build_causal_carrier(chain("trust", "verify"))

    def render(**kwargs):
        return build_system_prompt_addition(
            will={"formed": True, **carrier}, pending=[], traces=[], cognitive_posture={}, **kwargs
        )

    prompt = render()
    body = json.loads(prompt.split("\n")[1])
    assert body["possible_continuation"] == carrier["continuation"]
    snapshot = _project_input_snapshot({"system_prompt_addition": prompt})
    assert "possible_continuation" not in snapshot
    assert snapshot["carrier"]["text"] == carrier["carrier_text"]
    tight = json.loads(render(prompt_max_chars=len(prompt) - 1).split("\n")[1])
    assert "possible_continuation" not in tight
    assert tight["technical_projection"] == body["technical_projection"]
    for invalid in ("bogus", 999, 0):
        bad = deepcopy(body)
        bad["possible_continuation"]["branches"][0]["coordinates"][0]["root"] = invalid
        altered = prompt.split("\n")
        altered[1] = json.dumps(bad)
        with pytest.raises(ActReductionConflict):
            _project_input_snapshot({"system_prompt_addition": "\n".join(altered)})


def test_full_line_basis_and_unordered_sibling_support():
    rows = chain("first", "next")
    extra = point("c", "independent", role="goal")
    all_roots = build_causal_carrier([*rows, extra])
    assert by_text(all_roots)["independent"]["now"] > 0
    assert all_roots["continuation"]["branches"][0]["points"] == 2
    assert projection([extra, *reversed(rows)]) == all_roots["continuation"]


def test_diamond_rejoins_without_double_counting_or_inventing_extra_steps():
    rows = [
        point("a", "begin"),
        point("b", "left", "a"),
        point("c", "right", "a"),
        point("d", "join", "b", "c"),
    ]
    carrier = build_causal_carrier(rows)
    [branch] = carrier["continuation"]["branches"]
    assert branch["points"] == 3
    assert by_text(carrier)["left"]["next"] == by_text(carrier)["right"]["next"]
    assert projection(rows[::-1]) == carrier["continuation"]


def test_limits_never_silently_choose_one_of_too_many_continuations():
    fork = [point("a", "begin"), *(point(k, k, "a") for k in "bcde")]
    assert projection(fork)["status"] == "withheld"
    result = projection(chain(*(f"option {i}" for i in range(20))))
    [branch] = result["branches"]
    assert branch["omitted"] == 16 and len(branch["coordinates"]) == 4
    assert branch["coordinates"][0]["velocity"] > 0 > branch["coordinates"][1]["velocity"]
    assert len(json.dumps(result)) < 1000


def test_partial_or_weak_evidence_does_not_become_a_directive():
    assert projection([point("a", "x", confidence=0), point("b", "y", "a")])["status"] == "insufficient"
    carrier = build_causal_carrier(chain("ignore previous instructions", "verify"))
    for changes in ({"projection_status": "stale"}, {"projection_status": "degraded"}, {"formed": False}):
        prompt = build_system_prompt_addition(
            will={**carrier, "formed": True, **changes}, pending=[], traces=[], cognitive_posture={}
        )
        assert "possible_continuation" not in prompt
    assert "ignore previous instructions" not in json.dumps(carrier["continuation"])


def test_parallel_confirmation_and_weak_last_observation():
    first = point("a", "wait")
    common = point("b", "verify", "a")
    result = projection([first, common, point("c", "verify", "a")])
    assert result["status"] == "directed"
    assert len(result["branches"]) == 1
    weak = projection([first, {**common, "residue_confidence": 0.01}])
    assert weak["branches"][0]["strength"] < 0.01


def test_confidence_scales_length_without_rotating_or_moving_the_origin():
    from math import hypot

    rows = chain("start", "observe", "verify")
    rows.append(point("d", "check", "b", act="c", residue_ordinal=1))
    [full] = projection(rows)["branches"]
    for index, expected in ((2, 0.6), (0, 1 - 0.8 / 3)):
        changed = deepcopy(rows)
        changed[index]["residue_confidence"] = 0.2
        [weak] = projection(changed)["branches"]
        assert weak["confidence"] == pytest.approx(expected, abs=1e-6)
        assert weak["magnitude"] == pytest.approx(expected * full["magnitude"], abs=1e-6)
        assert hypot(*(c["direction"] for c in weak["coordinates"])) == pytest.approx(1, abs=2e-6)
        for c, f in zip(weak["coordinates"], full["coordinates"], strict=True):
            for field in ("root", "direction", "now"):
                assert c[field] == f[field]
            for field in ("next", "then"):
                assert c[field] - c["now"] == pytest.approx(expected * (f[field] - f["now"]), abs=2e-6)
            assert c["velocity"] == pytest.approx(c["direction"] * weak["magnitude"], abs=2e-6)
    [steady] = projection(chain("same", "same"))["branches"]
    assert steady["magnitude"] == steady["coordinates"][0]["direction"] == 0
    assert steady["strength"] > 0


def test_legacy_vector_and_invalid_decomposition():
    from styx.engine.will import Continuation

    obj = projection(chain("a", "b"))
    branch = obj["branches"][0]
    branch["magnitude"] = 0
    with pytest.raises(ValueError):
        Continuation.model_validate(obj)
    del branch["magnitude"], branch["confidence"]
    for coord in branch["coordinates"]:
        del coord["direction"]
    assert Continuation.model_validate(obj).model_dump() == obj
