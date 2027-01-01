"""Read explicit relations in a single observer's retained history.

Sequence orders recorded uses of earlier evidence. Neither adjacency in the
journal nor repetition of a sentence establishes support or success.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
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

    def targets(self, *uses: str) -> set[str]:
        return {target for use, target in self.links if use in uses}


@dataclass(frozen=True)
class Resistance:
    anchor: str
    inertia: float
    balance: float
    transferred: bool


@dataclass
class Dynamics:
    experience: Experience | None = None
    resistance: dict[str, Resistance] = field(default_factory=dict)
    inactive: set[str] = field(default_factory=set)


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
    # One unit of mass belongs to the current movement itself. More independent
    # outcomes can outweigh it, never a fixed per-agent inclination.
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


def _trials(facts, responses, outcomes, inactive, unsupported) -> list[Trial]:
    # A check explicitly rejecting the response makes it inactive, but the
    # failure teaches as much as a success. Opposing verdicts abstain.
    trials = []
    spent = set()
    for key, results in outcomes.items():
        response = facts[key]
        use, anchor = responses[key]
        verdicts = {v for f, v in results if f.key not in inactive}
        ids = set().union(*(f.events for f, _ in results))
        if len(verdicts) != 1 or response.act in spent or spent & ids or key in unsupported:
            continue
        spent.update(ids | {response.act})
        trials.append(
            Trial(
                anchor,
                facts[anchor].topics or response.topics,
                (use == "maintained") == verdicts.pop(),
            )
        )
    return trials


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
        elif f.key in challenged and challenged[f.key] not in inactive:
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
    withdrawn = {}
    challenged = {}
    settled = {}
    responses = {}
    outcomes = defaultdict(list)
    related = set()
    original_events = set()
    first_seen = {}
    choices = set()
    retellings = set()
    earlier = set()
    for pos, f in enumerate(facts.values(), 1):
        if not f.supported:
            continue
        links = [(use, k) for use, k in f.links if k in earlier and facts[k].act != f.act]
        earlier.add(f.key)
        if links:
            related.add(mapped[f.key])
            related.update(mapped[k] for _, k in links)
        for event in f.events:
            first_seen.setdefault(event, f.act)
        if f.targets("retold"):
            retellings.add(f.act)
            continue
        original_events.update(f.events)
        own = f.own and f.role == "choice"
        if own:
            choices.add(f.act)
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
                withdrawn[k] = pos
                # A merged quotation can stand for a single retold source.
                # Never revoke several independent originals by implication.
                if sources[k] and len(families[k]) == 1:
                    for origin in families[k]:
                        withdrawn[origin] = pos
            if use == "conflict":
                challenged[k] = f.key
            elif use in {"revised", "rejected", "confirmed"} or (use == "maintained" and own):
                settled[k] = pos
                challenged.pop(k, None)
            if use in {"confirmed", "rejected"} and k in responses and independent:
                outcomes[k].append((f, use == "confirmed"))

    # Track when the last ground disappeared. A decision to hold taken before
    # that moment cannot settle the subsequent need to reconsider.
    unsupported = {}
    for pos, f in enumerate(facts.values(), 1):
        # A later decision can cite the summary itself. When the last
        # original falls away, all such uses lose their support too.
        parents = sources[f.key] or f.targets("derived", "retold")
        if not f.supported:
            unsupported[f.key] = pos
        elif parents and all(k not in facts or k in withdrawn or k in unsupported for k in parents):
            unsupported[f.key] = max(withdrawn.get(k, unsupported.get(k, pos)) for k in parents)
    inactive = withdrawn.keys() | unsupported.keys()
    trials = _trials(facts, responses, outcomes, inactive, unsupported)
    excluded, notes, reviews = _grounding(
        facts, rank, mapped, sources, related, challenged, settled, withdrawn, unsupported
    )
    dynamics = Dynamics(inactive=excluded)
    for anchor, conflict in challenged.items():
        # Never steer on an ambiguous summary or a withdrawn claim.
        if anchor not in rank or conflict not in rank or anchor in inactive or conflict in inactive:
            continue
        if len(facts[conflict].targets("conflict")) != 1 or len(families[anchor]) != 1:
            continue
        resistance = estimate(facts[anchor], trials)
        if resistance:
            dynamics.resistance[conflict] = resistance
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
