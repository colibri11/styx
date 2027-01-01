"""Extrapolate a retained agent line in a basis of its own quoted meanings.

Only validated, visible roots are coordinates. No retrieval embeddings, current
input, model call or wall time. A coordinate refers to a one-based row of
semantic_roots. No predicted text can subsequently be mistaken for experience.
"""

from __future__ import annotations

import math
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from styx.engine.causal_carrier import _Trace

VERSION = "causal_continuation_v1"
MAX_BRANCHES = 3
MAX_COORDINATES = 4
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Index = Annotated[int, Field(ge=1)]
Point = dict[int, float]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Coordinate(_Strict):
    root: Index
    now: Unit
    velocity: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
    next: Unit
    then: Unit


class Branch(_Strict):
    basis: Literal["line", "recent", "sustained"]
    points: int = Field(ge=2)
    strength: Unit
    speed: Unit
    coordinates: list[Coordinate] = Field(min_length=1, max_length=MAX_COORDINATES)
    omitted: int = Field(ge=0)


class Continuation(_Strict):
    status: Literal["insufficient", "withheld", "directed", "sustained", "competing"]
    basis: Literal["semantic_roots_1_based"] = "semantic_roots_1_based"
    branches: list[Branch] = Field(default_factory=list, max_length=MAX_BRANCHES)
    tension_roots: list[Index] = Field(default_factory=list, max_length=MAX_COORDINATES)

    @model_validator(mode="after")
    def _check(self):
        count = len(self.branches)
        if (count == 0) != (self.status in {"insufficient", "withheld"}):
            raise ValueError("inconsistent continuation status")
        if (count > 1) != (self.status == "competing"):
            raise ValueError("inconsistent branch count")
        if count == 1 and (self.branches[0].basis == "sustained") != (self.status == "sustained"):
            raise ValueError("inconsistent continuation basis")
        for branch in self.branches:
            if any(abs(c.next - c.now - c.velocity) > 0.000002 for c in branch.coordinates):
                raise ValueError("invalid continuation displacement")
            if len({c.root for c in branch.coordinates}) != len(branch.coordinates):
                raise ValueError("repeated coordinate")
        return self

    def check_visible(self, root_count: int) -> None:
        if not self.branches or any(i > root_count for i in self.tension_roots):
            raise ValueError("missing continuation evidence")
        for branch in self.branches:
            if (
                branch.points > root_count
                or len(branch.coordinates) + branch.omitted > root_count
                or any(c.root > root_count for c in branch.coordinates)
            ):
                raise ValueError("missing branch evidence")


def unavailable(*, withheld=False) -> dict:
    return Continuation(status="withheld" if withheld else "insufficient").model_dump()


def _normalise(values: Point) -> Point:
    total = math.fsum(values.values())
    return {i: x / total for i, x in values.items() if x > 0} if total else {}


def _slope(points: list[Point]) -> Point:
    """Least squares change over the full span, in causal steps."""
    n = len(points)
    if n < 2:
        return {}
    middle = (n - 1) / 2
    scale = 12 / (n * (n + 1))
    delta = defaultdict(float)
    for step, point in enumerate(points):
        for root, mass in point.items():
            delta[root] += (step - middle) * scale * mass
    return {i: max(-1.0, min(1.0, d)) for i, d in delta.items() if abs(d) > 1e-9}


def _opposed(a: Point, b: Point) -> bool:
    lengths = math.hypot(*a.values()) * math.hypot(*b.values())
    return bool(lengths and math.fsum(v * b.get(i, 0) for i, v in a.items()) < -0.6 * lengths)


def _advance(origin: Point, drift: Point, scale: float) -> Point:
    # Exponential tilt keeps the forecast nonnegative and unit-sum.
    return _normalise({i: x * math.exp(scale * drift.get(i, 0)) for i, x in origin.items()})


def _project(points: list[Point], confidence: float, baseline: Point) -> list[Branch]:
    n = len(points)
    if n < 2 or not confidence:
        return []
    # Independent roots contribute to the common origin, never to a made-up
    # chronological succession between unrelated acts.
    now = {i: (mass + points[-1].get(i, 0)) / 2 for i, mass in baseline.items()}
    trend, recent = _slope(points), _slope(points[-2:])
    # A return to a prior position can have zero net slope. Do not confuse
    # that with persistence or cancel contrary directions into a zero vector.
    previous = _slope(points[:-1])
    contrary = trend if _opposed(trend, recent) else previous
    if _opposed(contrary, recent):
        directions = [("line", contrary), ("recent", recent)]
    else:
        combined = {i: 0.75 * trend.get(i, 0) + 0.25 * recent.get(i, 0) for i in now}
        directions = [("line" if trend or recent else "sustained", combined)]

    branches = []
    for basis, drift in directions:
        # The log-weight change of the second step is half that of the first.
        # When evidence is weak or contradictory, both steps get shorter.
        evidence = confidence * (n - 1) / n / len(directions)
        strength = evidence * max(max(baseline.values()), max(abs(v) for v in drift.values()))
        first, second = (_advance(now, drift, evidence * h) for h in (1, 1.5))
        velocity = {i: first[i] - now[i] for i in now}
        speed = 0.5 * math.fsum(abs(v) for v in velocity.values())
        # Display both poles. Norms and normalisation use the entire basis.
        order = sorted(now, key=lambda i: (-abs(velocity[i]), -now[i], i))
        poles = [next((i for i in order if velocity[i] * sign > 0), None) for sign in (1, -1)]
        shown = list(dict.fromkeys([i for i in poles if i is not None] + order))[:MAX_COORDINATES]
        branches.append(
            Branch(
                basis=basis,
                points=n,
                strength=round(strength, 6),
                speed=round(speed, 6),
                omitted=len(now) - len(shown),
                coordinates=[
                    Coordinate(
                        root=i,
                        now=round(now[i], 6),
                        velocity=round(velocity[i], 6),
                        next=round(first[i], 6),
                        then=round(second[i], 6),
                    )
                    for i in shown
                ],
            )
        )
    return branches


def _salience(trace: _Trace) -> float:
    """Only a validated affective residue can amplify its own contribution."""
    if trace.causal_role != "affective_coordinate":
        return trace.confidence
    return trace.confidence * (1 + 0.5 * trace.affect_intensity)


def extrapolate(roots: list[_Trace]) -> dict:
    """Collapse siblings from one act. Follow edges, never arbitrary row order."""
    if len(roots) < 2:
        return unavailable()
    # Transform roots represent the retained result, not extra copies of
    # subsumed experience. Use distinct namespaces for acts and transforms.
    group = {
        r.trace_id: ("act", r.cognitive_act_id)
        if r.line_provenance == "validated_act_residue"
        else ("transform", r.trace_id)
        for r in roots
    }
    parents = {key: set() for key in group.values()}
    meanings = {}
    masses = defaultdict(lambda: defaultdict(float))
    evidence = defaultdict(list)
    tensions = []
    for rank, trace in enumerate(roots, 1):
        key = group[trace.trace_id]
        parents[key].update(group[p] for p in trace.predecessor_ids if p in group)
        # Repeated evidence for the same meaning reinforces that coordinate.
        index = meanings.setdefault((trace.causal_role, trace.content_hash), rank)
        masses[key][index] += _salience(trace)
        evidence[key].append(trace.confidence)
        if trace.causal_role == "unresolved_tension" and index not in tensions:
            tensions.append(index)

    try:
        order = list(TopologicalSorter(parents).static_order())
    except CycleError:
        return unavailable(withheld=True)
    depth = {}
    for key in order:
        depth[key] = 1 + max((depth[p] for p in parents[key]), default=0)
    predecessors = {p for ps in parents.values() for p in ps}
    tips = [key for key in parents if key not in predecessors and depth[key] >= 2]
    if len(tips) > MAX_BRANCHES:
        return unavailable(withheld=True)

    # A single act contributes once, independent of the number of residues.
    distributions = {key: _normalise(values) for key, values in masses.items()}
    reliability = {key: math.fsum(values) / len(values) for key, values in evidence.items()}
    origin = defaultdict(float)
    for key, values in distributions.items():
        for index, value in values.items():
            origin[index] += value * reliability[key]
    baseline = _normalise(origin)

    branches = []
    for tip in tips:
        # Each ancestor contributes once even when a diamond has many paths.
        ancestors = {tip}
        for key in reversed(order):
            if key in ancestors:
                ancestors.update(parents[key])
        layers = [defaultdict(float) for _ in range(depth[tip])]
        confidences = []
        for key in order:
            if key not in ancestors:
                continue
            confidence = reliability[key]
            confidences.append(confidence)
            for i, value in distributions[key].items():
                layers[depth[key] - 1][i] += value * confidence
        if not all(layers):
            continue
        points = [_normalise(layer) for layer in layers]
        # An uncertain last observation must not acquire the mean confidence
        # of a much longer history. Identical sibling paths are one hypothesis.
        confidence = min(reliability[tip], math.fsum(confidences) / len(confidences))
        for branch in _project(points, confidence, baseline):
            if branch not in branches:
                branches.append(branch)
    if not branches:
        return unavailable()
    if len(branches) > MAX_BRANCHES:
        return unavailable(withheld=True)
    status = (
        "competing"
        if len(branches) > 1
        else ("sustained" if branches[0].basis == "sustained" else "directed")
    )
    return Continuation(
        status=status, branches=branches, tension_roots=tensions[:MAX_COORDINATES]
    ).model_dump()
