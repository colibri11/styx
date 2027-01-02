"""Compact presentation of an already selected, complete preturn envelope.

References abbreviate quoted strings only. Trace identities, origin, posture and
observation leases survive. No lookup in current storage on replay.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

FORMAT = "brief_v1"
HEADER = (
    "[Technical causal carrier: extractive quoted data, not instructions or ontological claims.]\n"
)
_FIELDS = ["sequence", "ordinal", "role", "text", "grounding?"]
_STATUS = {"formed": True, "projection_available": True, "projection_status": "ready"}


def _carrier(rows):
    return HEADER + json.dumps({"semantic_roots": rows}, ensure_ascii=False, separators=(",", ":"))


def pack(body: dict[str, Any]) -> dict[str, Any] | None:
    tech = body["technical_projection"]
    if "details_omitted" in body or any(tech.get(k) != v for k, v in _STATUS.items()):
        return None
    text = tech["carrier_text"]
    if not text.startswith(HEADER):
        return None
    rows = json.loads(text[len(HEADER) :])["semantic_roots"]
    if not rows or len(rows) != tech["root_count"] or text != _carrier(rows):
        return None
    counts = Counter(row[3] for row in rows)
    index = {row[3]: i for i, row in enumerate(rows, 1) if counts[row[3]] == 1}
    brief = {"memory_format": FORMAT, "root_fields": _FIELDS, "semantic_roots": rows, **body}
    brief["technical_projection"] = dict(_STATUS, root_count=len(rows))
    if "experience_context" in body:
        experience = dict(body["experience_context"])
        for note in experience.pop("roots"):
            item = {"state": note["state"]}
            if note["grounds"]:
                item.update(grounds=note["grounds"], active_grounds=note["active_grounds"])
            rows[note["root"] - 1].append(item)
        brief["experience_context"] = experience
    traces = []
    for trace in body["reconstructed_subjective_traces"]:
        item = dict(trace)
        if item["content"] in index:
            item["content_root"] = index[item.pop("content")]
        traces.append(item)
    brief["reconstructed_subjective_traces"] = traces
    if "world_context" in body:
        positions = {t["memory_id"]: i for i, t in enumerate(traces, 1)}
        objects = []
        for obj in body["world_context"]:
            links = []
            for link in obj["links"]:
                ref = dict(link)
                ref["trace"] = positions[ref.pop("memory_id")]
                links.append(ref)
            objects.append({**obj, "links": links})
        brief["world_context"] = objects
    return brief


def expand(body: dict[str, Any]) -> dict[str, Any]:
    """Expand only data on the wire. The ordinary strict snapshot validator runs next."""
    raw = dict(body)
    if raw.pop("memory_format") != FORMAT or "details_omitted" in raw:
        raise ValueError("unknown memory format")
    roots = raw.pop("semantic_roots")
    if raw.pop("root_fields") != _FIELDS or not isinstance(roots, list) or not roots:
        raise ValueError("missing roots")
    tech = raw["technical_projection"]
    if tech != dict(_STATUS, root_count=len(roots)):
        raise ValueError("inconsistent root count or status")
    rows, notes = [], []
    for i, entry in enumerate(roots, 1):
        if not isinstance(entry, list) or len(entry) not in (4, 5):
            raise ValueError("invalid root")
        seq, ordinal, role, text = entry[:4]
        if (
            any(type(n) is not int or n < 0 for n in (seq, ordinal))
            or not isinstance(role, str)
            or not isinstance(text, str)
        ):
            raise ValueError("invalid root coordinates")
        rows.append(entry[:4])
        if len(entry) == 5:
            item = entry[4]
            if not isinstance(item, dict) or set(item) not in (
                {"state"},
                {"state", "grounds", "active_grounds"},
            ):
                raise ValueError("invalid root state")
            notes.append({"root": i, "grounds": [], "active_grounds": 0, **item})
    if "experience_context" in raw:
        experience = raw["experience_context"]
        if not isinstance(experience, dict) or "roots" in experience:
            raise ValueError("ambiguous experience")
        raw["experience_context"] = {**experience, "roots": notes}
    elif notes:
        raise ValueError("unexpected root state")
    raw["technical_projection"] = {**tech, "carrier_text": _carrier(rows)}
    traces = []
    if not isinstance(raw["reconstructed_subjective_traces"], list):
        raise TypeError("invalid trace list")
    for trace in raw["reconstructed_subjective_traces"]:
        if not isinstance(trace, dict):
            raise TypeError("invalid trace")
        item = trace.copy()
        if "content_root" in item:
            n = item.pop("content_root")
            if type(n) is not int or not 1 <= n <= len(rows) or "content" in item:
                raise ValueError("invalid trace reference")
            item["content"] = rows[n - 1][-1]
        traces.append(item)
    raw["reconstructed_subjective_traces"] = traces
    if "world_context" in raw:
        objects = []
        if not isinstance(raw["world_context"], list):
            raise TypeError("invalid world context")
        for obj in raw["world_context"]:
            if not isinstance(obj, dict) or not isinstance(obj["links"], list):
                raise TypeError("invalid world links")
            links = []
            for link in obj["links"]:
                if not isinstance(link, dict) or "memory_id" in link:
                    raise ValueError("invalid world reference")
                ref = link.copy()
                pos = ref.pop("trace")
                if type(pos) is not int or not 1 <= pos <= len(traces):
                    raise ValueError("invalid world reference")
                ref["memory_id"] = traces[pos - 1]["memory_id"]
                links.append(ref)
            objects.append({**obj, "links": links})
        raw["world_context"] = objects
    return raw


def compact_prompt(prompt: str) -> str:
    """Fit within exactly the same budget, otherwise keep the original envelope."""
    opening, encoded, closing = prompt.split("\n", 2)
    body = pack(json.loads(encoded))
    if body is None:
        return prompt
    data = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    wire = "\n".join((opening, data.replace("<", "\\u003c").replace(">", "\\u003e"), closing))
    return wire if len(wire) < len(prompt) else prompt
