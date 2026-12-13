"""Offline, local protocol experiments. No authority over persisted social status."""

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from styx.engine.causal_graph import canonical_hash
from styx.engine.social_projection import evaluate_pair_projection


@dataclass(frozen=True)
class LocalRule:
    protocol: str
    version: str
    confirmations: int
    scale: str

    @property
    def policy_hash(self) -> str:
        return canonical_hash(vars(self))


DIRECT = LocalRule("direct", "1", 1, "distinct_evidence")
REPEATED = LocalRule("repeated", "1", 2, "independent_acts")


@dataclass(frozen=True)
class LocalDecision:
    scope: str
    policy_hash: str
    through_sequence: int
    status: str
    subject: str
    scale: str
    depth: int | None
    sources: tuple[str, ...]


def replay_local_rule(
    scope: Mapping[str, Any], rule: LocalRule, subject: str, peer: str,
    ledger: Iterable[Mapping[str, Any]],
) -> LocalDecision:
    """Replay the supplied snapshot, including its historical scope status."""
    if rule not in (DIRECT, REPEATED) or (
        scope["protocol_id"], scope["protocol_version"], scope["policy_hash"]
    ) != (rule.protocol, rule.version, rule.policy_hash):
        raise ValueError("unsupported policy or version")
    low, high = sorted((subject, peer))
    rows = sorted((row for row in ledger
                   if str(row["scope_id"]) == str(scope["id"])
                   and row["owner_agent_id"] == scope["owner_agent_id"]
                   and {str(row["issuer_actor_id"]), str(row["subject_actor_id"])} == {low, high}),
                  key=lambda row: row["sequence"])
    outcome = evaluate_pair_projection(rows, actor_low_id=low, actor_high_id=high,
                                       scope_status=scope["status"])
    status = outcome["status"]
    streaks: dict[str, dict[str, Mapping[str, Any]]] = {low: {}, high: {}}
    for row in rows:
        if (row["protocol_id"], row["protocol_version"]) != (rule.protocol, rule.version):
            raise ValueError("ledger protocol mismatch")
        if row["trust_level"] != "verified" or row["attestation_kind"] == "reported":
            continue
        streak = streaks[str(row["issuer_actor_id"])]
        if row["attestation_kind"] != "direct" or row["verdict"] != "positive":
            streak.clear()
            continue
        if row.get("supersedes_attestation_id") or (
            streak and next(iter(streak.values()))["issuer_principal_id"] != row["issuer_principal_id"]
        ):
            streak.clear()
        streak[str(row["source_act_id"])] = row
    if status == "mutual_positive" and min(map(len, streaks.values())) < rule.confirmations:
        status = "awaiting_confirmation"
    depth = None
    if status == "mutual_positive":
        incoming = streaks[peer]
        depth = (len(incoming) if rule == REPEATED else
                 len({canonical_hash(ref) for row in incoming.values() for ref in row["evidence_refs"]}))
    return LocalDecision(str(scope["id"]), rule.policy_hash, rows[-1]["sequence"] if rows else 0,
                         status, subject, rule.scale, depth, tuple(str(row["id"]) for row in rows))


@dataclass(frozen=True)
class Witness:
    act_id: str
    source: str
    circumstances_hash: str
    annotation: str
    observer: str
    role: str
    scope: str | None
    limit: str


def witness(
    evidence: Mapping[str, Any], *, annotation: str, observer: str, role: str,
    scope: str | None = None, action_ordinal: int | None = None,
) -> Witness:
    """Record a human annotation against a specific act. Never infer it from wording."""
    limits = {
        "spontaneous": "expression_only", "quotation": "quoted_material",
        "prompted": "requested_repetition", "nonverbal": "action_only",
        "report": "third_party_only",
    }
    if annotation not in limits or not observer.strip():
        raise ValueError("unknown annotation or observer")
    if role not in ("external", "participant") or (role == "participant") != bool(scope):
        raise ValueError("only participants require a local scope")
    if annotation == "nonverbal":
        if type(action_ordinal) is not int or not any(
            action["ordinal"] == action_ordinal and action["kind"] == "call"
            for action in evidence["actions"]
        ):
            raise ValueError("missing action")
        source = f"action/{action_ordinal}"
    else:
        key = "user_message" if annotation == "report" else "assistant_response"
        if action_ordinal is not None or not evidence["channel_output"].get(key):
            raise ValueError("missing expression")
        source = "channel_output/" + key
    return Witness(str(evidence["act_id"]), source, canonical_hash(evidence), annotation,
                   observer, role, scope, limits[annotation])
