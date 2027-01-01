"""Project existing per-agent evidence into text-free inputs for the will calculation."""

import json

from styx.engine.inertia import Fact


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
                       AND o.merged_into IS NULL AND o.kind IN ('project','idea','system')) AS topics,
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
    for row in cur:
        links = []
        events = set()
        own = False
        act = str(row["cognitive_act_id"] or row["id"])
        for ref in row["residue_evidence"] or ():
            if not isinstance(ref, dict):
                continue
            source = ref.get("source")
            if source == "trace":
                links.append((str(ref.get("use")), str(ref.get("memory_id"))))
            elif source == "observation" and ref.get("observation_id"):
                events.add("observation:" + str(ref["observation_id"]))
            elif source == "action":
                action = (row["actions"] or {}).get(str(ref.get("ordinal")))
                if not action:
                    continue
                kind, source_id, event_key = action
                if kind == "call":
                    own = True
                elif kind in {"result", "error"}:
                    if all(
                        isinstance(v, str) and v.strip() and "[REDACTED]" not in v
                        for v in (source_id, event_key)
                    ):
                        events.add(json.dumps([source_id, event_key]))
                    else:
                        events.add(f"result:{act}:{ref['ordinal']}")
            elif source == "channel_output" and ref.get("key") == "assistant_response":
                own = True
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
            )
        )
    return facts
