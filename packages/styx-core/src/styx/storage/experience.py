"""Project existing per-agent evidence into text-free inputs for the will calculation."""

import json
from collections import defaultdict
from dataclasses import replace

from styx.engine.inertia import DecisionCheck, Fact


def _observation_sources(cur, agent, acts):
    # Read only the attribution the observer actually saw.
    cur.execute(
        """
        SELECT a.id AS act, p.consequence_id AS observation,
               p.presented_payload->>'source_id' AS source
          FROM cognitive_acts a
          JOIN cognitive_presentations p ON p.agent_id=a.agent_id
               AND p.snapshot_token=a.input_snapshot_token
          JOIN cognitive_consequences c ON c.agent_id=a.agent_id
               AND c.id=p.consequence_id AND c.acknowledged_by_act_id=a.id
         WHERE a.agent_id=%s AND a.id=ANY(%s) AND c.confidence>0
        """,
        (agent, list(acts)),
    )
    return {(str(r["act"]), str(r["observation"])): r["source"] for r in cur}


def _identifier(value):
    return isinstance(value, str) and bool(value.strip()) and "[REDACTED]" not in value


def _decision_checks(cur, agent: str, acts):
    """Only a consumed, independently assessed call, resolved at presentation.

    Use the actual call ordinal even for event-only references. Late resolution
    must not promote an observation that was presented as uncorrelated.
    """
    cur.execute(
        """
        SELECT c.id,c.acknowledged_by_act_id,a.act_id,a.ordinal,
               c.metadata->>'decision_verdict' AS verdict
          FROM cognitive_consequences c
          JOIN cognitive_presentations p ON p.agent_id=c.agent_id AND p.consequence_id=c.id
          JOIN cognitive_acts r ON r.agent_id=c.agent_id AND r.id=c.acknowledged_by_act_id
              AND r.input_snapshot_token=p.snapshot_token
          JOIN cognitive_actions a ON a.agent_id=c.agent_id AND a.act_id=c.action_act_id
              AND (c.declared_action_ordinal IS NULL OR c.declared_action_ordinal=a.ordinal)
              AND (c.declared_action_event_id IS NULL OR c.declared_action_event_id=a.event_id)
         WHERE c.agent_id=%s AND c.status='acknowledged' AND c.confidence>0
           AND c.acknowledged_by_act_id=ANY(%s)
           AND c.difference_kind='action_result' AND a.kind='call'
           AND c.correlation_status='resolved'
           AND p.presented_payload->>'correlation_status'='resolved'
           AND c.metadata->>'decision_verdict' IN ('confirmed','rejected')
        """,
        (agent, list(acts)),
    )
    return {
        (str(r["acknowledged_by_act_id"]), str(r["id"])): DecisionCheck(
            str(r["act_id"]), r["ordinal"], r["verdict"]
        )
        for r in cur
    }


def world_version(cur, agent: str) -> list[int]:
    # Backfill and operator merges/splits can change topics between two
    # reads of the same causal line.
    cur.execute(
        "SELECT (SELECT count(*) FROM world_indexed WHERE agent_id=%s) AS indexed,"
        " (SELECT coalesce(max(revision),0) FROM world_revisions WHERE agent_id=%s) AS revision",
        (agent, agent),
    )
    row = cur.fetchone()
    return [row["indexed"], row["revision"]]


def history(cur, agent: str) -> list[Fact]:
    """Read links and source kinds only. Superseded text never enters this projection."""
    cur.execute(
        """
        SELECT m.id,m.cognitive_act_id,m.residue_causal_role,m.residue_evidence,
               m.residue_confidence,m.superseded_by,
               ARRAY(SELECT e.object_id FROM world_evidence e
                     JOIN world_objects o ON (o.agent_id,o.id)=(e.agent_id,e.object_id)
                     WHERE e.agent_id=m.agent_id AND e.memory_id=m.id
                       AND o.merged_into IS NULL AND e.aspect <> 'source'
                       AND o.kind IN ('project','idea','system')) AS topics,
               ARRAY(SELECT e.object_id FROM world_evidence e
                     JOIN world_objects o ON (o.agent_id,o.id)=(e.agent_id,e.object_id)
                     WHERE e.agent_id=m.agent_id AND e.memory_id=m.id
                       AND o.merged_into IS NULL AND e.aspect='source'
                       AND o.kind <> 'self') AS speakers,
               (SELECT jsonb_object_agg(a.ordinal,jsonb_build_array(
                   a.kind,a.metadata->'source_id',a.metadata->'event_key'))
                FROM cognitive_actions a
                WHERE a.agent_id=m.agent_id AND a.act_id=m.cognitive_act_id) AS actions
          FROM memories m
         WHERE m.agent_id=%s AND m.memory_domain='subjective_trace'
           AND m.line_provenance IN ('validated_act_residue','validated_transform')
           AND m.line_status IN ('active','superseded')
         ORDER BY m.seq,m.id
        """,
        (agent,),
    )
    facts = []
    observed = defaultdict(list)
    for row in cur:
        links = []
        events = set()
        providers = set()
        user_message = False
        own = False
        calls = set()
        act = str(row["cognitive_act_id"] or row["id"])
        for ref in row["residue_evidence"] or ():
            if not isinstance(ref, dict):
                continue
            source = ref.get("source")
            if source == "trace":
                links.append((str(ref.get("use")), str(ref.get("memory_id"))))
            elif source == "observation" and ref.get("observation_id"):
                oid = str(ref["observation_id"])
                events.add("observation:" + oid)
                if row["cognitive_act_id"]:
                    observed[row["cognitive_act_id"]].append((len(facts), oid))
            elif source == "action":
                action = (row["actions"] or {}).get(str(ref.get("ordinal")))
                if not action:
                    continue
                kind, source_id, event_key = action
                if kind == "call":
                    own = True
                    calls.add(ref["ordinal"])
                elif kind in {"result", "error"}:
                    if _identifier(source_id):
                        providers.add("host:" + source_id)
                    if _identifier(source_id) and _identifier(event_key):
                        events.add(json.dumps([source_id, event_key]))
                    else:
                        events.add(f"result:{act}:{ref['ordinal']}")
            elif source == "channel_output" and ref.get("key") == "assistant_response":
                own = True
            elif source == "channel_output" and ref.get("key") == "user_message":
                user_message = True
        # A named speaker and the tool transporting their report are distinct.
        # Mere mention of a person, organisation or system never attributes a claim.
        if row["speakers"] and (events or user_message) and not own:
            providers = {"world:" + str(k) for k in row["speakers"]}
            if user_message and not events:
                events.add("message:" + act)
        facts.append(
            Fact(
                str(row["id"]),
                act,
                row["residue_causal_role"],
                tuple(links),
                frozenset(events),
                frozenset(map(str, row["topics"])),
                own,
                str(row["superseded_by"]) if row["superseded_by"] else None,
                row["residue_confidence"] != 0,
                calls=frozenset(calls),
                source=next(iter(providers)) if len(providers) == len(events) == 1 else None,
            )
        )
    # Skip the observation ledger altogether on ordinary tool-only histories.
    if observed:
        checks = _decision_checks(cur, agent, observed)
        origins = _observation_sources(cur, agent, observed)
        for act, refs in observed.items():
            for pos, oid in refs:
                provider = origins.get((str(act), oid))
                if not facts[pos].source and len(facts[pos].events) == 1 and _identifier(provider):
                    facts[pos] = replace(facts[pos], source="host:" + provider)
                check = checks.get((str(act), oid))
                if check and check not in facts[pos].checks:
                    facts[pos] = replace(facts[pos], checks=(*facts[pos].checks, check))
    return facts
