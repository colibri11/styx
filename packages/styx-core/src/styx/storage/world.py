"""Per-observer indexes over live causal evidence and explicitly imported profile notes.

No commit, model calls, embeddings or cross-agent graph reads here. Indexers run
inside the same transaction as the origin. Retention is checked on every read.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

from psycopg.rows import dict_row

from styx.engine.world import (
    SPECIAL,
    Hint,
    clean_label,
    fit_world,
    hints_for,
    is_continuation,
    keys,
    name_key,
    note_terms,
    special_focus,
    typed_names,
)
from styx.storage.cognition import redact_journal_text

_LIVE = """m.memory_domain='subjective_trace' AND m.line_eligible
    AND m.line_provenance IN ('validated_act_residue','validated_transform')
    AND m.line_status='active' AND m.superseded_by IS NULL"""
_VISIBLE = f"""o.merged_into IS NULL AND (
    EXISTS (SELECT FROM world_evidence e JOIN memories m
              ON (m.agent_id,m.id)=(e.agent_id,e.memory_id)
            WHERE (e.agent_id,e.object_id)=(o.agent_id,o.id) AND {_LIVE})
    OR EXISTS (SELECT FROM world_profile_notes p
               WHERE (p.agent_id,p.object_id)=(o.agent_id,o.id)))"""
BACKFILL_BATCH = 64


def _lock(cur, agent):
    cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", ("styx-world:" + agent,))


def _create(cur, agent, name, kind):
    label = SPECIAL[kind] if kind in SPECIAL else clean_label(name)
    names = [] if kind in SPECIAL else [name_key(label)]
    cur.execute(
        "INSERT INTO world_objects(agent_id,kind,label,names) VALUES (%s,%s,%s,%s) RETURNING id",
        (agent, kind, label, names),
    )
    return cur.fetchone()["id"]


def _resolve(cur, agent, name, kind):
    if kind in SPECIAL:
        cur.execute("SELECT id FROM world_objects WHERE agent_id=%s AND kind=%s", (agent, kind))
        row = cur.fetchone()
        return row["id"] if row else _create(cur, agent, name, kind)
    cur.execute(
        f"SELECT id,kind FROM world_objects o WHERE agent_id=%s AND names && %s AND {_VISIBLE}",
        (agent, [name_key(name)]),
    )
    candidates = [row for row in cur if kind in ("other", row["kind"]) or row["kind"] == "other"]
    if not candidates:
        return _create(cur, agent, name, kind)
    if len(candidates) > 1:
        return None
    row = candidates[0]
    if row["kind"] == "other" and kind != "other":
        cur.execute(
            "UPDATE world_objects SET kind=%s WHERE agent_id=%s AND id=%s", (kind, agent, row["id"])
        )
    return row["id"]


def _index(cur, agent, mid, text, role, hints, *, source_ids=()):
    cur.execute(
        "INSERT INTO world_indexed(agent_id,memory_id) VALUES (%s,%s) ON CONFLICT DO NOTHING", (agent, mid)
    )
    if not cur.rowcount or hints == []:
        return
    found = hints_for(text, role, hints)
    if source_ids:
        # @self is not a literal name. A rewrite of personal evidence keeps
        # its subject, never the old ability, obligation or attribution.
        cur.execute(
            """SELECT count(*) AS personal FROM world_evidence e JOIN world_objects o
            ON (o.agent_id,o.id)=(e.agent_id,e.object_id)
            WHERE e.agent_id=%s AND e.memory_id=ANY(%s) AND o.kind='self'""",
            (agent, list(source_ids)),
        )
        personal = cur.fetchone()["personal"]
        if personal and (
            personal == len(source_ids) or re.search(r"(?i)\b(?:я|мне|меня|i|my)\b", text)
        ):
            found.insert(0, Hint(name="@self", kind="self", aspect="change", origin="unknown"))
            found = found[:4]
    if len(found) < 4 and (not hints or not found):
        # Reuse only unambiguous literal names, never a session pronoun.
        known, _ = _match(cur, agent, text, special=False)
        for row in known:
            if len(found) >= 4:
                break
            if not any(name_key(h.name) in row["names"] for h in found):
                found.append(
                    Hint(
                        name=row["label"],
                        kind=row["kind"],
                        aspect="change" if source_ids else "experience",
                        origin="unknown",
                    )
                )
    for hint in found:
        oid = _resolve(cur, agent, hint.name, hint.kind)
        if oid:
            cur.execute(
                "INSERT INTO world_evidence(agent_id,object_id,memory_id,aspect,origin) "
                "VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (agent, oid, mid, hint.aspect, hint.origin),
            )


def index_trace(conn, agent, mid, text, role=None, hints=None, *, source_ids=()):
    with conn.cursor(row_factory=dict_row) as cur:
        _lock(cur, agent)
        _index(cur, agent, mid, text, role, hints, source_ids=source_ids)


def backfill(conn, agent, limit=BACKFILL_BATCH):
    """Bounded reconstruction, newest first, with no interpretation of raw transcripts."""
    with conn.cursor(row_factory=dict_row) as cur:
        _lock(cur, agent)
        cur.execute(
            f"""SELECT m.id,m.content,m.residue_causal_role FROM memories m
            WHERE m.agent_id=%s AND {_LIVE} AND NOT EXISTS (
                SELECT FROM world_indexed i WHERE i.agent_id=m.agent_id AND i.memory_id=m.id)
            ORDER BY m.seq DESC LIMIT %s""",
            (agent, min(limit, BACKFILL_BATCH)),
        )
        rows = cur.fetchall()
        for row in rows:
            _index(
                cur,
                agent,
                row["id"],
                redact_journal_text(row["content"], limit=2400),
                row["residue_causal_role"],
                None,
            )
        return len(rows)


def import_profile(conn, agent, files):
    """One immutable, redacted origin per file and agent, transactional across files."""
    results = {}
    with conn.cursor(row_factory=dict_row) as cur:
        _lock(cur, agent)
        for filename, text in files.items():
            safe = redact_journal_text(text, limit=65536).strip()
            if not safe:
                raise ValueError("empty file")
            cur.execute(
                "SELECT content FROM world_profile WHERE agent_id=%s AND filename=%s", (agent, filename)
            )
            existing = cur.fetchone()
            if existing:
                if existing["content"] != safe:
                    raise ValueError("different profile snapshot already imported")
                results[filename] = "duplicate"
                continue
            cur.execute(
                "INSERT INTO world_profile(agent_id,filename,content) VALUES (%s,%s,%s)",
                (agent, filename, safe),
            )
            kind = {"SOUL.md": "self", "MEMORY.md": "notes", "USER.md": "user"}[filename]
            owner = _resolve(cur, agent, "", kind)
            chunks = [s.strip() for s in re.split(r"\n(?:§|\s*\n)|\n(?=[*-] )", safe) if s.strip()]
            if len(chunks) > 512:
                raise ValueError("too many profile entries")
            for ordinal, chunk in enumerate(chunks):
                targets = {owner}
                if kind == "notes":
                    for hint in hints_for(chunk[:2400], None):
                        oid = _resolve(cur, agent, hint.name, hint.kind)
                        if oid:
                            targets.add(oid)
                for oid in targets:
                    cur.execute(
                        "INSERT INTO world_profile_notes(agent_id,filename,ordinal,object_id,content) "
                        "VALUES (%s,%s,%s,%s,%s)",
                        (agent, filename, ordinal, oid, chunk),
                    )
            results[filename] = "imported"
    return results


def _match(cur, agent, text, *, special=True):
    tokens = list(keys(text))
    cur.execute(
        f"""SELECT id,label,kind,names FROM world_objects o WHERE o.agent_id=%s
        AND o.names && %s AND {_VISIBLE} ORDER BY length(o.label) DESC,o.id LIMIT 33""",
        (agent, tokens),
    )
    rows = cur.fetchall()
    if len(rows) > 32:
        return [], True
    hits = defaultdict(list)
    for row in rows:
        for name in set(row["names"]).intersection(tokens):
            hits[name].append(row)
    result = {}
    types = typed_names(text)
    for name, group in hits.items():
        if name in types:
            group = [r for r in group if r["kind"] in (types[name], "other")]
        if len(group) == 1 and not any(name != other and f" {name} " in f" {other} " for other in hits):
            result[group[0]["id"]] = group[0]
    if special and not hits:
        kind = special_focus(text)
        if kind:
            cur.execute(
                f"SELECT id,label,kind FROM world_objects o WHERE o.agent_id=%s AND kind=%s AND {_VISIBLE}",
                (agent, kind),
            )
            if row := cur.fetchone():
                result[row["id"]] = row
    return list(result.values())[:3], bool(hits)


def _profile_matches(cur, agent, query):
    terms = note_terms(query)
    if not terms:
        return []
    cur.execute(
        """SELECT o.id,o.kind,o.label,p.content FROM world_objects o JOIN world_profile_notes p
        ON (p.agent_id,p.object_id)=(o.agent_id,o.id)
        WHERE o.agent_id=%s AND o.kind='notes' ORDER BY p.ordinal""",
        (agent,),
    )
    for row in cur:
        if terms.intersection(note_terms(row["content"])):
            return [row]
    return []


def _focus(cur, agent, session, query):
    rows, explicit = _match(cur, agent, query)
    if rows or explicit:
        return rows
    if not session or not is_continuation(query):
        return _profile_matches(cur, agent, query)
    # Only the last *completed* turn of this physical session can resolve a
    # pronoun. A new topic, abandoned preturn or another session cannot take over.
    cur.execute(
        """SELECT s.world_focus,a.channel_output->>'user_message' AS question
        FROM cognitive_acts a LEFT JOIN cognitive_snapshots s
        ON s.agent_id=a.agent_id AND s.used_by_act_id=a.id
        WHERE a.agent_id=%s AND a.session_id=%s AND a.status='completed'
        ORDER BY a.completed_at DESC, a.id DESC LIMIT 1""",
        (agent, session),
    )
    last = cur.fetchone()
    if not last:
        return []
    ids = last["world_focus"] or []
    if last["world_focus"] is None and last["question"]:
        # The first mention can precede creation of the object by the reducer.
        rows, _ = _match(cur, agent, last["question"])
        return rows if len(rows) == 1 else []
    if len(ids) != 1:
        return []
    cur.execute(
        f"""SELECT id,label,kind FROM world_objects o WHERE agent_id=%s AND id=%s
        AND {_VISIBLE}""",
        (agent, ids[0]),
    )
    return cur.fetchall()


def _excerpt(text, terms, limit):
    """Keep the matching passage when the subject is late in a long note."""
    if len(text) <= limit or not terms:
        return text[:limit]
    # Token offsets refer to the original text, even if normalization changes length.
    for match in re.finditer(r"[^\W_]+(?:[-_.][^\W_]+)*", text):
        if name_key(match[0]) in terms:
            if match.end() < limit:
                break
            start = max(0, match.start() - limit // 3)
            return "…" + text[start : start + limit - 1]
    return text[:limit]


def _evidence(cur, agent, oid, qvec):
    # Follow only recorded replacements for this subject. An unrelated update
    # (or a second promise) cannot settle an earlier one. Retired rows supply
    # routing coordinates only, never content, labels or embeddings to the model.
    cur.execute(
        f"""WITH RECURSIVE subject AS (
            SELECT m.id,m.seq,m.superseded_by,m.line_status,m.residue_evidence,
                   e.aspect,e.origin,({_LIVE}) AS live
            FROM world_evidence e JOIN memories m ON (m.agent_id,m.id)=(e.agent_id,e.memory_id)
            WHERE e.agent_id=%(agent)s AND e.object_id=%(oid)s
              AND m.line_status IN ('active','superseded')
        ), replacements AS (
            SELECT id::text AS previous,superseded_by AS successor FROM subject
            WHERE line_status='superseded' AND superseded_by IS NOT NULL
            UNION ALL
            SELECT ref->>'memory_id',s.id FROM subject s
            CROSS JOIN LATERAL jsonb_array_elements(s.residue_evidence) ref
            WHERE s.residue_evidence @> '[{{"source":"trace"}}]'
              AND ref->>'source'='trace' AND ref->>'use' IN ('revised','rejected')
        ), promises(id) AS (
            SELECT id FROM subject WHERE aspect='obligation'
            UNION
            SELECT r.successor FROM promises p JOIN replacements r ON r.previous=p.id::text
        ), current_evidence AS (
            SELECT s.id,s.seq,s.aspect,s.origin,p.id IS NOT NULL AS commitment
            FROM subject s LEFT JOIN promises p ON s.id=p.id
            WHERE s.live AND (p.id IS NULL OR NOT EXISTS (
                SELECT FROM replacements r WHERE r.previous=s.id::text))
        ), candidates AS (
            (SELECT * FROM current_evidence ORDER BY seq DESC LIMIT 32)
            UNION
            (SELECT * FROM current_evidence WHERE commitment
             ORDER BY (aspect='obligation') DESC,seq DESC LIMIT 1)
        )
        SELECT c.*,m.content,m.role,m.kind,m.created_at,m.residue_confidence,
               coalesce(1-(m.embedding <=> %(vector)s::vector),0) AS score
        FROM candidates c JOIN memories m ON m.agent_id=%(agent)s AND m.id=c.id
        ORDER BY c.seq DESC""",
        {"agent": agent, "oid": oid, "vector": qvec},
    )
    rows = cur.fetchall()
    ranked = sorted(rows, key=lambda r: float(r["score"]), reverse=True)
    priority = next((r for r in rows if r["aspect"] == "obligation"), None)
    if not priority:
        priority = next(
            (r for r in rows if r["commitment"] or r["aspect"] in {"conflict", "expectation"}), None
        )
    chosen = []
    for row in [*rows[:1], priority, *ranked]:
        if row and row not in chosen:
            chosen.append(row)
            if len(chosen) == 3:
                break
    return chosen


def reconstruct(conn, agent, session, query, *, vector=None):
    """Return a situational view, eligible traces and private focus coordinates."""
    with conn.cursor(row_factory=dict_row) as cur:
        _lock(cur, agent)
        selected = _focus(cur, agent, session, query)
        if not selected:
            return [], [], []
        objects = []
        traces = {}
        focus = []
        qvec = "[" + ",".join(map(str, vector)) + "]" if vector else None
        for obj in selected:
            oid = obj["id"]
            chosen = _evidence(cur, agent, oid, qvec)
            links = []
            subject_terms = (
                set(name_key(obj["label"]).split()) if obj["kind"] not in SPECIAL else note_terms(query)
            )
            for row in chosen:
                mid = str(row["id"])
                links.append(
                    {
                        "memory_id": mid,
                        "aspect": row["aspect"],
                        "origin": row["origin"],
                        "confidence": row["residue_confidence"],
                        "recorded_at": row["created_at"].isoformat(),
                    }
                )
                traces[mid] = {
                    "memory_id": mid,
                    "role": row["role"],
                    "kind": row["kind"],
                    "content": _excerpt(
                        redact_journal_text(row["content"], limit=2400), subject_terms, 600
                    ),
                    "created_at": row["created_at"].isoformat(),
                    "score": float(row["score"]),
                }
            cur.execute(
                """SELECT filename,content FROM world_profile_notes
                WHERE agent_id=%s AND object_id=%s ORDER BY ordinal""",
                (agent, oid),
            )
            terms = note_terms(query)
            notes = sorted(
                cur.fetchall(),
                key=lambda r: len(terms.intersection(note_terms(r["content"]))),
                reverse=True,
            )
            if obj["kind"] == "notes":
                notes = [r for r in notes if terms.intersection(note_terms(r["content"]))]
            sources = [
                {"source": r["filename"], "text": _excerpt(r["content"], terms or subject_terms, 240)}
                for r in notes[:2]
            ]
            cur.execute(
                """SELECT DISTINCT o.label FROM world_objects o JOIN world_evidence e
                ON (o.agent_id,o.id)=(e.agent_id,e.object_id) WHERE e.agent_id=%s AND o.id<>%s
                AND o.merged_into IS NULL AND e.memory_id=ANY(%s) ORDER BY o.label LIMIT 3""",
                (agent, oid, [r["id"] for r in chosen]),
            )
            related = [r["label"] for r in cur]
            objects.append(
                {
                    "name": obj["label"],
                    "kind": obj["kind"],
                    "links": links,
                    "profile_notes": sources,
                    "mentioned_together": related,
                }
            )
            focus.append(oid if obj["kind"] != "notes" else None)
        # Interleave subjects so a tight shared budget does not drop a later
        # object's strongest evidence before an earlier object's third link.
        ordered = {}
        for rank in range(3):
            for obj in objects:
                if rank < len(obj["links"]):
                    mid = obj["links"][rank]["memory_id"]
                    ordered[mid] = traces[mid]
        return objects, list(ordered.values()), focus


def checkpoint(conn, agent, session, query):
    objects, traces, _ = reconstruct(conn, agent, session, query)
    for count in range(min(len(traces), 3), -1, -1):
        fitted = fit_world(objects, traces[:count])
        if not fitted:
            break
        data = {
            "world_context": fitted,
            "traces": [
                {"memory_id": t["memory_id"], "text": t["content"][:240], "created_at": t["created_at"]}
                for t in traces[:count]
            ],
        }
        raw = (
            json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
        )
        if len(raw) <= 4000:
            return raw
    return ""


def describe(conn, agent, *, query):
    """Coordinates for explicit correction. Do not expose any retired trace."""
    with conn.cursor(row_factory=dict_row) as cur:
        _lock(cur, agent)
        cur.execute(
            f"""SELECT o.id,o.label,o.kind,o.names FROM world_objects o
            WHERE o.agent_id=%s AND o.names && %s AND {_VISIBLE} ORDER BY o.label,o.id LIMIT 32""",
            (agent, list(keys(query))),
        )
        objects = cur.fetchall()
        for obj in objects:
            cur.execute(
                f"""SELECT e.memory_id,e.aspect,e.origin,m.created_at,m.content
                FROM world_evidence e JOIN memories m ON (m.agent_id,m.id)=(e.agent_id,e.memory_id)
                WHERE e.agent_id=%s AND e.object_id=%s AND {_LIVE} ORDER BY m.seq DESC LIMIT 64""",
                (agent, obj["id"]),
            )
            obj["evidence"] = [
                {**row, "content": redact_journal_text(row["content"], limit=600)} for row in cur
            ]
        return {"objects": objects}


def revise(conn, agent, *, source_id, target_id=None, name=None, memory_ids=()):
    """Move links only, preserving every act, historical snapshot and source row."""
    with conn.cursor(row_factory=dict_row) as cur:
        _lock(cur, agent)

        def active(oid):
            cur.execute(
                f"""SELECT o.id,o.label,o.kind,o.names FROM world_objects o
                WHERE o.agent_id=%s AND o.id=%s AND {_VISIBLE} FOR UPDATE""",
                (agent, oid),
            )
            obj = cur.fetchone()
            if not obj or obj["kind"] in SPECIAL:
                raise ValueError("unknown or reserved object")
            return obj

        source = active(source_id)
        cur.execute(
            f"""SELECT e.memory_id FROM world_evidence e JOIN memories m
            ON (m.agent_id,m.id)=(e.agent_id,e.memory_id)
            WHERE e.agent_id=%s AND e.object_id=%s AND {_LIVE} FOR UPDATE OF e""",
            (agent, source_id),
        )
        live = {r["memory_id"] for r in cur}
        if target_id:
            operation = "merge"
            target = active(target_id)
            if target_id == source_id or (
                source["kind"] != target["kind"] and "other" not in (source["kind"], target["kind"])
            ):
                raise ValueError("incompatible objects")
            names = sorted(set(source["names"] + target["names"]))
            if len(names) > 32:
                raise ValueError("too many aliases")
            cur.execute(
                """UPDATE world_objects SET names=%s,kind=CASE WHEN kind='other' THEN %s ELSE kind END
                WHERE agent_id=%s AND id=%s""",
                (names, source["kind"], agent, target_id),
            )
            cur.execute(
                "UPDATE world_objects SET merged_into=%s WHERE agent_id=%s AND id=%s",
                (target_id, agent, source_id),
            )
            cur.execute(
                """INSERT INTO world_profile_notes(agent_id,filename,ordinal,object_id,content)
                SELECT agent_id,filename,ordinal,%s,content FROM world_profile_notes
                WHERE agent_id=%s AND object_id=%s ON CONFLICT DO NOTHING""",
                (target_id, agent, source_id),
            )
            cur.execute(
                "DELETE FROM world_profile_notes WHERE agent_id=%s AND object_id=%s", (agent, source_id)
            )
            moved = list(live)
        else:
            operation = "split"
            name = clean_label(name)
            if not memory_ids or not set(memory_ids) < live or len(set(memory_ids)) != len(memory_ids):
                raise ValueError("expected a proper subset of live evidence")
            moved = list(memory_ids)
            target_id = _create(cur, agent, name, source["kind"])
            if name_key(name) != name_key(source["label"]):
                cur.execute(
                    "UPDATE world_objects SET names=array_remove(names,%s) WHERE agent_id=%s AND id=%s",
                    (name_key(name), agent, source_id),
                )
        cur.execute(
            """INSERT INTO world_evidence(agent_id,object_id,memory_id,aspect,origin)
            SELECT agent_id,%s,memory_id,aspect,origin FROM world_evidence
            WHERE agent_id=%s AND object_id=%s AND memory_id=ANY(%s) ON CONFLICT DO NOTHING""",
            (target_id, agent, source_id, moved),
        )
        cur.execute(
            "DELETE FROM world_evidence WHERE agent_id=%s AND object_id=%s AND memory_id=ANY(%s)",
            (agent, source_id, moved),
        )
        cur.execute(
            """INSERT INTO world_revisions(agent_id,operation,source_id,target_id,moved)
            VALUES(%s,%s,%s,%s,%s) RETURNING revision""",
            (agent, operation, source_id, target_id, moved),
        )
        return {"revision": cur.fetchone()["revision"], "target_id": target_id, "moved": len(moved)}
