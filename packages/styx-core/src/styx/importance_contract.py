"""Importance wire contract shared by the daemon and the Hermes executor."""

from __future__ import annotations

import json
from typing import Any

TASK = "importance_scoring_from_content"
RETRY = "importance_sleep_retry"
LEVELS = ("concrete", "mixed", "abstract")

_UNIT = {"type": "number", "minimum": 0, "maximum": 1}
_BOOL = {"type": "boolean"}
_NULL = {"type": "null"}
_SIGNALS = {
    "has_specific_facts": _BOOL,
    "self_reference": _BOOL,
    "emotional_weight": _UNIT,
    "declarative": _BOOL,
    "abstraction_level": {"type": "string", "enum": list(LEVELS)},
}

# Keep nullable, unused fields optional for older, abbreviated skip replies.
SCHEMA = {
    "type": "object",
    "oneOf": [
        {
            "type": "object",
            "required": ["skip", "skip_reason"],
            "properties": {
                "skip": {"type": "boolean", "const": True},
                "skip_reason": {"type": "string", "minLength": 1, "maxLength": 300},
                "importance_score": _NULL,
                "rationale": _NULL,
                "signals": _NULL,
            },
        },
        {
            "type": "object",
            "required": ["skip", "importance_score", "rationale", "signals"],
            "properties": {
                "skip": {"type": "boolean", "const": False},
                "skip_reason": _NULL,
                "importance_score": _UNIT,
                "rationale": {"type": "string", "minLength": 1, "maxLength": 1000},
                "signals": {"type": "object", "properties": _SIGNALS, "required": list(_SIGNALS)},
            },
        },
    ],
}

_TYPES = {str: "string", int: "number", float: "number", dict: "object", list: "array"}
# Only these fixed diagnostic tokens can cross the executor boundary on rejection.
REJECTIONS = frozenset(
    {
        "skip_missing",
        "skip_null",
        "skip_type_unknown",
        "skip_changed",
        "object_required",
        "invalid_fields",
        "unparsed_or_multiple",
        *("skip_type_" + name for name in _TYPES.values()),
    }
)


def skip_issue(raw: Any) -> str | None:
    if not isinstance(raw, dict):
        return "object_required"
    if "skip" not in raw:
        return "skip_missing"
    flag = raw["skip"]
    if flag is None:
        return "skip_null"
    if type(flag) is not bool:
        return "skip_type_" + _TYPES.get(type(flag), "unknown")
    return None


class InvalidReply(ValueError):
    """No untrusted text in the exception, including duplicate field names."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InvalidReply()
        result[key] = value
    return result


def single_value(text: str) -> Any:
    """Accept one JSON value, optionally fenced. Never select among competing answers."""
    if not isinstance(text, str):
        raise InvalidReply()
    body = text.strip()
    if body.startswith("```") and body.endswith("```"):
        body = body[3:-3].strip()
        if body[:4].lower() == "json":
            body = body[4:].strip()
    try:
        return json.loads(body, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise InvalidReply() from None
