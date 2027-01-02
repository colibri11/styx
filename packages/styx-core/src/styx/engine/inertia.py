"""Read explicit relations in a single observer's retained history.

Sequence orders recorded uses of earlier evidence. Neither adjacency in the
journal nor repetition of a sentence establishes support or success.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Index = Annotated[int, Field(ge=1)]
Count = Annotated[int, Field(ge=0)]
MAX_NOTES = 32


class Grounding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    root: Index
    state: Literal[
        "current", "withdrawn", "unsupported", "review", "exception", "mixed", "resolved"
    ]
    grounds: list[Index] = Field(max_length=8)
    active_grounds: Count


class Experience(BaseModel):
    """Only local positions and counts may reach a prompt. Never include old text."""

    model_config = ConfigDict(extra="forbid", strict=True)
    external_events: Count
    retellings: Count
    choices: Count
    review_count: Count
    trials: Count
    roots: list[Grounding] = Field(max_length=MAX_NOTES)
    omitted: Count

    @model_validator(mode="after")
    def _validate(self):
        if len({n.root for n in self.roots}) != len(self.roots):
            raise ValueError("duplicate experience root")
        for n in self.roots:
            if len(set(n.grounds)) != len(n.grounds) or n.active_grounds > len(n.grounds):
                raise ValueError("inconsistent grounds")
        return self

    def check_visible(self, root_count: int):
        if any(i > root_count for note in self.roots for i in (note.root, *note.grounds)):
            raise ValueError("experience outside the visible basis")


@dataclass(frozen=True)
class DecisionCheck:
    act: str
    ordinal: int
    verdict: Literal["confirmed", "rejected"]


@dataclass(frozen=True)
class Fact:
    key: str
    act: str
    role: str
    links: tuple[tuple[str, str], ...] = ()
    events: frozenset[str] = frozenset()
    topics: frozenset[str] = frozenset()
    own: bool = False
    successor: str | None = None
    supported: bool = True
    calls: frozenset[int] = frozenset()
    checks: tuple[DecisionCheck, ...] = ()
    # Local speaker or host attribution, never emitted in the prompt.
    source: str | None = None

    def targets(self, *uses: str) -> set[str]:
        return {target for use, target in self.links if use in uses}


@dataclass(frozen=True)
class Resistance:
    """Local outcome statistics. Neither a target nor a direction of movement."""

    anchor: str
    inertia: float
    balance: float
    transferred: bool


@dataclass
class Dynamics:
    experience: Experience | None = None
    resistance: dict[str, Resistance] = field(default_factory=dict)
    # Measurement -> (position, sign). A replay has zero weight. These are
    # still visible roots, but do not become destinations of their own.
    measurements: dict[str, tuple[str | None, int]] = field(default_factory=dict)
    ground_share: dict[str, float] = field(default_factory=dict)
    inactive: set[str] = field(default_factory=set)
    # Internal audit coordinates. Never serialize these into agent context.
    evaluated: dict[str, bool] = field(default_factory=dict)
    trials_by_act: dict[str, Trial] = field(default_factory=dict)


@dataclass(frozen=True)
class Trial:
    anchor: str
    topics: frozenset[str]
    favors_holding: bool


def estimate(anchor: Fact, trials: list[Trial]) -> Resistance | None:
    """Each resolved test votes once. Shared non-personal objects allow partial transfer."""
    weights = []
    for trial in trials:
        if trial.anchor == anchor.key or (anchor.topics and trial.topics == anchor.topics):
            weight = 1.0
        else:
            shared = anchor.topics & trial.topics
            if not shared:
                continue
            weight = len(shared) / len(anchor.topics | trial.topics)
        weights.append((weight, trial.favors_holding))
    if not weights:
        return None
    total = sum(w for w, _ in weights)
    keep = sum(w for w, retained in weights if retained)
    # Shrink sparse history toward equal sensitivity to both kinds of evidence.
    return Resistance(
        anchor.key,
        round(keep / total, 6),
        (2 * keep - total) / (1 + total),
        any(w < 1 for w, _ in weights),
    )


def _representatives(history: list[Fact], visible: set[str]) -> dict[str, str]:
    # A transform is newer than its inputs. Only surviving replacements
    # may carry their structural history. Forgotten paths terminate here.
    mapped = {}
    for fact in reversed(history):
        if fact.key in visible:
            mapped[fact.key] = fact.key
        elif fact.successor in mapped:
            mapped[fact.key] = mapped[fact.successor]
    return mapped


def _lineage(facts: dict[str, Fact]):
    """Distinguish transformations of one original from mixed summaries."""
    sources = defaultdict(set)
    families = {}
    for f in facts.values():
        if f.successor:
            sources[f.successor].add(f.key)
        parents = sources[f.key] or f.targets("retold")
        family = set()
        for parent in parents:
            family.update(families.get(parent, {parent}))
            if len(family) > 1:
                break
        families[f.key] = family or {f.key}
    return sources, families


def _withdraw(withdrawn, key, pos, sources, families):
    withdrawn[key] = pos
    # A single-source quotation can stand for its original. Never revoke
    # several independent originals by implication.
    if sources[key] and len(families[key]) == 1:
        for origin in families[key]:
            withdrawn[origin] = pos


def _unsupported(facts, sources, withdrawn):
    """Position at which the last independent ground disappeared, in causal order."""
    unsupported = {}
    for pos, f in enumerate(facts.values(), 1):
        parents = sources[f.key] or f.targets("derived", "retold")
        if not f.supported:
            unsupported[f.key] = pos
        elif parents and all(k not in facts or k in withdrawn or k in unsupported for k in parents):
            unsupported[f.key] = max(withdrawn.get(k, unsupported.get(k, pos)) for k in parents)
    return unsupported


def _common_events(facts, sources, families):
    """Apply explicit corrections only to this projection, never to recorded events."""
    if not any(f.targets("same_event") for f in facts.values()):
        return facts
    withdrawn = {}
    declarations = []
    for pos, f, links in _linked(facts):
        if f.targets("retold"):
            continue
        for use, key in links:
            if use in {"rejected", "revised"}:
                _withdraw(withdrawn, key, pos, sources, families)
        if f.targets("same_event") and len(links) == len(f.links) >= 2:
            declarations.append((f, links))

    inactive = withdrawn.keys() | _unsupported(facts, sources, withdrawn).keys()
    # A later identification may join two already known families. The earliest
    # receipt in journal order will still be the only vote.
    aliases = {}

    def canonical(event):
        while event in aliases:
            parent = aliases[event]
            aliases[event] = aliases.get(parent, parent)
            event = aliases[event]
        return event

    for f, links in declarations:
        if f.key in inactive or f.role != "updated_belief":
            continue
        events = []
        for use, key in links:
            family = families[key]
            if use != "same_event" or len(family) != 1:
                break
            original = facts.get(next(iter(family)))
            if not original or len(original.events) != 1 or original.own:
                break
            events.append(canonical(next(iter(original.events))))
        else:
            first = events[0]
            for event in events[1:]:
                if event != first:
                    aliases[event] = first
    if not aliases:
        return facts
    return {
        k: replace(f, events=frozenset(map(canonical, f.events))) if f.events else f
        for k, f in facts.items()
    }


def _remaining_grounds(facts, sources, families, inactive, checked, measurements):
    """Rebuild support from surviving premises and independently checked reports.

    One vote per original prediction, however many confirmations or copies.
    An already accepted ground contributes one initial reason to rely on its
    source. A new challenger needs independent experience in this domain.
    """
    evidence = defaultdict(dict)
    for key, success in checked.items():
        f = facts[key]
        if f.source and len(f.events) == 1:
            event = next(iter(f.events))
            evidence[f.source, f.topics].setdefault(event, set()).add(success)
    counts = {}
    for scope, results in evidence.items():
        verdicts = [next(iter(v)) for v in results.values() if len(v) == 1]
        counts[scope] = (sum(verdicts), len(verdicts))

    def origin(k):
        family = families.get(k)
        if family and len(family) == 1:
            k = next(iter(family))
        f = facts.get(k)
        if f and len(f.events) == 1:
            return ("event", next(iter(f.events)))
        return ("trace", k)

    shares = {}
    providers = {}
    for key, f in facts.items():
        parents = sources[key] or f.targets("derived", "retold")
        grounds = {}
        known = set()
        for parent in parents:
            family = origin(parent)
            grounds.setdefault(family, 0.0)
            if parent in facts and parent not in inactive:
                grounds[family] = max(grounds[family], shares.get(parent, 1.0))
                known.update(providers.get(parent, ()))
        weight = math.fsum(grounds.values()) / len(grounds) if grounds else 1.0
        anchor, sign = measurements.get(key, (None, 0))
        if anchor is not None and sign and not f.source and not parents and providers.get(anchor):
            # An unknown origin cannot bypass a known basis by omitting its identity.
            weight = 0.0
        if f.source and not f.own and not f.targets("retold"):
            if key not in checked:
                topics = f.topics
                accepted = True
                if anchor is not None and sign:
                    topics = facts[anchor].topics or topics
                    accepted = bool(parents) or f.source in providers.get(anchor, ())
                hits, total = counts.get((f.source, topics), (0, 0))
                weight *= (hits + int(accepted)) / (total + 1)
            known.add(f.source)
        providers[key] = known
        if weight < 1.0:
            shares[key] = weight
    return shares


def preview_withdrawal(history: list[Fact], roots: list[str], target: str) -> set[str]:
    """Visible dependants that would lose their last ground, including choices for review.

    No synthetic act, event, evaluation or write. Compare the same retained
    history twice, keeping the identity of a summary separate from its sources.
    """
    if target not in roots:
        return set()
    mapped = _representatives(history, set(roots))
    facts = {f.key: f for f in history if f.key in mapped}
    sources, families = _lineage(facts)
    withdrawn = {}
    for pos, f, links in _linked(facts):
        if f.targets("retold"):
            continue
        for use, k in links:
            if use in {"rejected", "revised"}:
                _withdraw(withdrawn, k, pos, sources, families)
    before = withdrawn.keys() | _unsupported(facts, sources, withdrawn).keys()
    if target not in facts or target in before:
        return set()
    _withdraw(withdrawn, target, len(facts) + 1, sources, families)
    lost = _unsupported(facts, sources, withdrawn).keys() - before
    return lost.intersection(roots) - {target}


def _linked(facts):
    """Eligible references across acts, shared by real and hypothetical withdrawals."""
    earlier = set()
    for pos, f in enumerate(facts.values(), 1):
        if not f.supported:
            continue
        links = [(use, k) for use, k in f.links if k in earlier and facts[k].act != f.act]
        earlier.add(f.key)
        yield pos, f, links


def _evaluated(outcomes, inactive, unsupported) -> dict[str, bool]:
    # A check explicitly rejecting the response makes it inactive, but the
    # failure teaches as much as a success. Opposing verdicts abstain.
    # Attribute a receipt before counting votes. A joint verdict does not
    # separate the contributions of its subjects. Other, independent checks
    # of those responses remain eligible, whatever the reference order.
    subjects = defaultdict(set)
    for key, results in outcomes.items():
        for fact, _ in results:
            if fact.key not in inactive:
                for event in fact.events:
                    subjects[event].add(key)

    evaluated = {}
    for key, results in outcomes.items():
        if key in unsupported:
            continue
        verdicts = {
            verdict
            for fact, verdict in results
            if fact.key not in inactive and all(len(subjects[e]) == 1 for e in fact.events)
        }
        if len(verdicts) == 1:
            evaluated[key] = verdicts.pop()
    return evaluated


def _trials(facts, responses, evaluated) -> dict[str, Trial]:
    # An assessed choice can have no identifiable prior position. Never
    # infer the strategy from a successful action or temporal adjacency.
    by_act = defaultdict(set)
    for key, verdict in evaluated.items():
        if key not in responses:
            continue
        response = facts[key]
        use, anchor = responses[key]
        by_act[response.act].add(
            Trial(
                anchor,
                facts[anchor].topics or response.topics,
                (use == "maintained") == verdict,
            )
        )
    # Sibling residues can repeat one decision. Ambiguous siblings abstain.
    return {act: next(iter(votes)) for act, votes in by_act.items() if len(votes) == 1}


def _grounding(facts, rank, mapped, sources, related, challenged, settled, withdrawn, unsupported):
    """Fold old reasons into visible positions without bringing back old text."""
    inactive = withdrawn.keys() | unsupported.keys()
    reviews = set()
    states = defaultdict(set)
    reasons = defaultdict(set)
    active_reasons = defaultdict(set)
    for pos, f in enumerate(facts.values(), 1):
        root = mapped[f.key]
        if f.key in withdrawn:
            state = "withdrawn"
        elif f.key in unsupported:
            if f.role in {"choice", "goal"} and f.supported:
                state = "resolved" if settled.get(f.key, 0) > unsupported[f.key] else "review"
            else:
                state = "unsupported"
        elif (
            f.role == "unresolved_tension"
            and f.targets("conflict")
            and all(settled.get(k, 0) > pos for k in f.targets("conflict"))
        ):
            state = "resolved"
        elif f.targets("exception"):
            state = "exception"
        elif challenged.get(f.key):
            state = "review"
        else:
            state = "current"
        if state == "review":
            reviews.add(root)
        if not sources[f.key] or state != "current":
            states[root].add(state)
        for k in f.targets("derived", "retold"):
            if k in mapped and mapped[k] != root:
                reasons[root].add(rank[mapped[k]])
                if k not in inactive:
                    active_reasons[root].add(rank[mapped[k]])

    notes = []
    excluded = set()
    for root in rank:
        group = states[root]
        if root in withdrawn:
            state = "withdrawn"
            reviews.discard(root)
            excluded.add(root)
        elif group and group <= {"withdrawn", "unsupported", "resolved"}:
            excluded.add(root)
            state = next(s for s in ("withdrawn", "unsupported", "resolved") if s in group)
        elif len(group) > 1:
            state = "mixed"
        else:
            state = next(iter(group), "current")
        if state == "current" and not reasons[root] and root not in related:
            continue
        refs = sorted(reasons[root])[:8]
        notes.append(
            Grounding(
                root=rank[root],
                state=state,
                grounds=refs,
                active_grounds=len(active_reasons[root].intersection(refs)),
            )
        )
    notes.sort(key=lambda n: (n.state == "current", -n.root))
    return excluded, notes, len(reviews)


def analyse(history: list[Fact], roots: list[str]) -> Dynamics:
    """Evaluate a sequence of validated acts and transformations, oldest first."""
    if not history or not roots:
        return Dynamics()
    rank = {key: i for i, key in enumerate(roots, 1)}
    mapped = _representatives(history, set(rank))
    facts = {f.key: f for f in history if f.key in mapped}
    sources, families = _lineage(facts)
    facts = _common_events(facts, sources, families)
    withdrawn = {}
    challenged = defaultdict(set)
    settled = {}
    responses = {}
    calls = defaultdict(set)
    outcomes = defaultdict(list)
    report_checks = defaultdict(list)
    related = set()
    original_events = set()
    first_seen = {}
    choices = set()
    choice_keys = set()
    retellings = set()
    measurements = {}
    for pos, f, links in _linked(facts):
        if links:
            related.add(mapped[f.key])
            related.update(mapped[k] for _, k in links)
        for event in f.events:
            first_seen.setdefault(event, f.act)
        # Keep attribution local. A report on two different subjects cannot
        # quantify either. Quoting a report or retracting it is not a new move.
        if f.targets("same_event"):
            measurements[f.key] = (None, 0)
            continue
        subjects = [(use, k) for use, k in links if use != "derived"]
        if f.key in rank and len(links) == len(f.links) and len(subjects) == 1:
            use, k = subjects[0]
            if k in measurements and use in {"retold", "rejected"}:
                measurements[f.key] = (measurements[k][0], 0)
            elif (
                use in {"confirmed", "conflict"} and k in rank and len(families[k]) == 1
                and k not in f.targets("derived")
                and f.role in {"updated_belief", "unresolved_tension"}
            ):
                measurements[f.key] = (k, 1 if use == "confirmed" else -1)
            elif use == "rejected" and f.role == "updated_belief":
                measurements[f.key] = (None, 0)
        if f.key in rank and f.role == "unresolved_tension" and f.targets("conflict"):
            # Several possible targets: retain the tension without inventing
            # a destination or assigning a numerical loss to any one target.
            measurements.setdefault(f.key, (None, 0))
        if f.targets("retold"):
            retellings.add(f.act)
            continue
        original_events.update(f.events)
        own = f.own and f.role == "choice"
        if own:
            choices.add(f.act)
            choice_keys.add(f.key)
            for ordinal in f.calls:
                calls[f.act, ordinal].add(f.key)
            answered = [(use, k) for use, k in links if use in {"maintained", "revised"}]
            if len(answered) == 1:
                responses[f.key] = answered[0]
        # A reused receipt or a new deduction cannot validate a past decision.
        independent = (
            not f.targets("derived")
            and bool(f.events)
            and all(first_seen[e] == f.act for e in f.events)
        )
        for use, k in links:
            if use in {"rejected", "revised"}:
                _withdraw(withdrawn, k, pos, sources, families)
            if use == "conflict":
                challenged[k].add(f.key)
            elif use in {"revised", "rejected", "confirmed"} or (use == "maintained" and own):
                settled[k] = pos
                challenged.pop(k, None)

        if not independent:
            continue
        # Test a particular prior statement, not a person mentioned in a
        # decision. Own inferences, repeated receipts and self-attestation
        # cannot establish that an external prediction came true.
        if (
            f.source and not f.own and len(f.events) == 1
            and len(links) == len(f.links) == 1 and not f.checks
        ):
            use, k = links[0]
            subject = facts[k]
            if (
                use in {"confirmed", "rejected"} and subject.source
                and subject.source != f.source and not subject.own
                and subject.role in {"updated_belief", "unresolved_tension"}
                and len(subject.events) == 1 and first_seen[next(iter(subject.events))] == subject.act
                and not subject.targets("retold", "same_event", "confirmed", "rejected")
            ):
                report_checks[k].append((f, use == "confirmed"))
        verdicts = {
            (use, k) for use, k in links if use in {"confirmed", "rejected"} and k in choice_keys
        }
        if f.checks:
            # Only an explicit independent assessment can add a missing trial.
            # A correlation is not a verdict. Never rewrite the semantic links
            # or withdraw a position on behalf of an external observer.
            if len(f.events) != 1 or len(f.checks) != 1:
                continue
            check = f.checks[0]
            candidates = calls.get((check.act, check.ordinal), set())
            if check.act == f.act:
                continue
            if len(candidates) == 1:
                (target,) = candidates
            elif not candidates and len(verdicts) == 1:
                # A choice can be grounded solely in the assistant response.
                # Preserve an existing exact semantic link, never manufacture
                # one from the act alone or accept a different call ordinal.
                ((_, target),) = verdicts
                if facts[target].act != check.act or facts[target].calls:
                    continue
            else:
                continue
            pair = (check.verdict, target)
            # A report can also evaluate a forecast. Contest attribution
            # only when there is a verdict on another strategy or the
            # opposite verdict on this one.
            if verdicts and verdicts != {pair}:
                continue
            verdicts = {pair}
        for use, k in verdicts:
            outcomes[k].append((f, use == "confirmed"))

    # Track when the last ground disappeared. A decision to hold taken before
    # that moment cannot settle the subsequent need to reconsider.
    unsupported = _unsupported(facts, sources, withdrawn)
    inactive = withdrawn.keys() | unsupported.keys()
    for objections in challenged.values():
        objections.difference_update(inactive)
    evaluated = _evaluated(outcomes, inactive, unsupported)
    trials_by_act = _trials(facts, responses, evaluated)
    trials = list(trials_by_act.values())
    excluded, notes, reviews = _grounding(
        facts, rank, mapped, sources, related, challenged, settled, withdrawn, unsupported
    )
    dynamics = Dynamics(inactive=excluded, evaluated=evaluated, trials_by_act=trials_by_act)
    checked = _evaluated(report_checks, inactive, unsupported)
    dynamics.ground_share = _remaining_grounds(
        facts, sources, families, inactive, checked, measurements
    )
    # One external observation per act and subject. Conflicting siblings
    # abstain, and a replay of an event cannot erode confidence again.
    readings = defaultdict(list)
    for key, (anchor, sign) in measurements.items():
        f = facts[key]
        if anchor is None or anchor in inactive:
            dynamics.measurements[key] = (None, 0)
            continue
        dynamics.measurements[key] = (anchor, 0)
        if sign and key not in inactive and f.events and all(first_seen[e] == f.act for e in f.events):
            readings[anchor, f.act].append((key, sign))
    for (anchor, _), values in readings.items():
        if len(values) == 1:
            (key, sign), = values
            dynamics.measurements[key] = (anchor, sign)
    # Closing review by confirming the position does not erase the earlier
    # readings. A retraction of a particular report does remove its weight.
    conflicts = defaultdict(set)
    for key, (anchor, sign) in dynamics.measurements.items():
        if anchor is not None and (sign < 0 or challenged.get(anchor) == {key}):
            conflicts[anchor].add(key)
    for anchor, keys in conflicts.items():
        learned = estimate(facts[anchor], trials)
        if learned:
            for key in keys:
                dynamics.resistance[key] = learned
    dynamics.experience = Experience(
        external_events=len(original_events),
        choices=len(choices),
        retellings=len(retellings),
        review_count=reviews,
        trials=len(trials),
        roots=notes[:MAX_NOTES],
        omitted=max(0, len(notes) - MAX_NOTES),
    )
    return dynamics
