"""Local descriptions of experience. A label never establishes social identity."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

Kind = Literal[
    "person", "agent", "organization", "system", "project", "place", "group", "idea", "other", "self"
]
Aspect = Literal[
    "source",
    "fact",
    "experience",
    "attitude",
    "expectation",
    "intention",
    "obligation",
    "conflict",
    "affect",
    "ability",
    "limitation",
    "change",
]
Origin = Literal["observed", "reported", "inferred", "unknown"]

SPECIAL = {"self": "Я", "user": "Профиль пользователя", "notes": "Заметки Hermes"}
_ROLE = {
    "goal": "intention",
    "choice": "experience",
    "constraint": "obligation",
    "unresolved_tension": "conflict",
    "updated_belief": "change",
    "affective_coordinate": "affect",
}
_TYPES = {
    "организация": "organization",
    "компания": "organization",
    "банк": "organization",
    "ооо": "organization",
    "пао": "organization",
    "organization": "organization",
    "агент": "agent",
    "agent": "agent",
    "система": "system",
    "system": "system",
    "проект": "project",
    "project": "project",
    "группа": "group",
    "город": "place",
    "идея": "idea",
    "человек": "person",
    "сотрудник": "person",
}
_TYPED = re.compile(
    r"(?i:\b(" + "|".join(_TYPES) + r"))\s+(?:[«“\x22]([^»”\x22\n]{2,80})[»”\x22]|([A-ZА-ЯЁ][\w.-]{1,50}))"
)
_PRODUCT = re.compile(r"(?<![\w@./:])[A-Z][a-zA-Z0-9_-]{2,45}(?![\w@./:])")
_SKIP = {
    "the",
    "and",
    "why",
    "how",
    "what",
    "when",
    "where",
    "user",
    "agent",
    "this",
    "that",
    "from",
    "for",
    "with",
    "new",
    "memory",
    "assistant",
    "system",
    "project",
    "error",
    "tool",
    "true",
    "false",
    "post",
    "get",
    "http",
    "https",
    "json",
    "sql",
    "api",
    "llm",
    "url",
    "redacted",
}
_WORD = re.compile(r"[^\W_]+(?:[-_.][^\W_]+)*", re.UNICODE)
_FOLLOW = re.compile(
    r"(?i)\b(?:он|она|оно|они|его|её|ее|ней|нём|нем|них|ним|ими|него|ему|им|там|их|тогда|продолжим|it|its|they|them|their|she|he|her|him|continue)\b"
)
_SELF = re.compile(
    r"(?i)\b(?:о себе|о тебе|кто ты|ты (?:сам|умеешь|научился|чувствуешь)|что ты можешь|тво(?:и|й|я|ё|е) (?:опыт|цель|ошибки|возможности|ограничения|чувства)|умеешь|ошибался|yourself|who are you|your (?:abilities|goals|limits|experience))\b"
)
_PROFILE = re.compile(
    r"(?i)\b(?:обо мне|кто я|мои предпочтения|как меня зовут|мой профиль|about me|my preferences)\b"
)


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").split())


def clean_label(label: str) -> str:
    from styx.storage.cognition import redact_journal_text

    label = " ".join(label.split()).strip(".,:;")
    if (
        any(unicodedata.category(c).startswith("C") for c in label)
        or not 2 <= len(label) <= 96
        or not _WORD.search(label)
        or re.search(r"[\x00-\x1f<>\\/{\[\]}=]", label)
        or redact_journal_text(label) != label
        or len(_WORD.findall(label)) > 6
    ):
        raise ValueError("invalid world object name")
    return label


def typed_names(text):
    return {name_key(m[2] or m[3]): _TYPES[m[1].casefold()] for m in _TYPED.finditer(text)}


class Hint(BaseModel):
    """Only the act reducer can classify new evidence. No free-form facts here."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=96)
    kind: Kind
    aspect: Aspect
    origin: Origin

    @field_validator("name")
    @classmethod
    def validate_name(cls, v):
        if v == "@self":
            return v
        return clean_label(v)


HINTS = TypeAdapter(list[Hint])


def hints_for(text, role, hints=None):
    """Literal grounding for new model tags. Conservative lexical fallback for old rows."""
    result = {}
    aspect = _ROLE.get(role, "experience")
    if hints == []:
        # The current reducer explicitly abstained. Only older shapes need discovery.
        return []
    if hints:
        for hint in HINTS.validate_python(hints[:4]):
            if hint.kind == "self" and hint.name == "@self":
                result["@self"] = hint
            elif hint.kind != "self" and hint.name != "@self" and contains(text, hint.name):
                result[normalize(hint.name)] = hint
    if result:
        return list(result.values())

    def add(name, kind):
        try:
            name = clean_label(name)
        except ValueError:
            return
        result.setdefault(normalize(name), Hint(name=name, kind=kind, aspect=aspect, origin="unknown"))

    for match in _TYPED.finditer(text):
        add(match[2] or match[3], _TYPES[match[1].casefold()])
        if len(result) >= 4:
            return list(result.values())
    for match in _PRODUCT.finditer(text):
        name = match[0]
        if name.casefold() not in _SKIP and not any(contains(c.name, name) for c in result.values()):
            add(name, "other")
        if len(result) >= 4:
            break
    return list(result.values())[:4]


def contains(text, name):
    return bool(re.search(r"(?<!\w)" + re.escape(normalize(name)) + r"(?!\w)", normalize(text)))


def keys(text: str) -> set[str]:
    words = _WORD.findall(normalize(text[:4096]))[:128]
    return {
        " ".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, min(i + 6, len(words)) + 1)
    }


def name_key(label):
    return " ".join(_WORD.findall(normalize(label)))


def note_terms(query):
    """Long literal words only. Avoid bringing in a profile on routine questions."""
    stop = {
        "пожалуйста",
        "расскажи",
        "который",
        "почему",
        "когда",
        "теперь",
        "помнишь",
        "нужно",
        "сделать",
        "можешь",
        "about",
        "where",
        "which",
        "these",
        "please",
        "would",
        "should",
        "could",
        "remember",
        "there",
    }
    return {w for w in _WORD.findall(normalize(query[:4096])) if len(w) >= 5 and w not in stop}


def is_continuation(text):
    return bool(_FOLLOW.search(text))


def special_focus(text):
    if _PROFILE.search(text):
        return "user"
    if _SELF.search(text):
        return "self"
    return None


class _Part(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Link(_Part):
    memory_id: str = Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    aspect: Aspect
    origin: Origin
    confidence: float | None = Field(ge=0, le=1)
    recorded_at: str = Field(min_length=10, max_length=64)


class Note(_Part):
    source: Literal["MEMORY.md", "USER.md", "SOUL.md"]
    text: str = Field(max_length=240)


class View(_Part):
    name: str = Field(min_length=1, max_length=96)
    kind: Kind | Literal["user", "notes"]
    links: list[Link] = Field(max_length=3)
    profile_notes: list[Note] = Field(max_length=2)
    mentioned_together: list[str] = Field(max_length=3)


def visible_world(objects, trace_ids):
    """A frozen view can refer only to traces actually present on the wire."""
    if not isinstance(objects, list) or not 1 <= len(objects) <= 3:
        raise ValueError("invalid world context")
    for raw in objects:
        item = View.model_validate(raw)
        if (
            not (item.links or item.profile_notes)
            or any(link.memory_id not in trace_ids for link in item.links)
            or any(len(label) > 96 for label in item.mentioned_together)
        ):
            raise ValueError("invalid evidence for object")
    return objects


def fit_world(objects, traces):
    ids = {t["memory_id"] for t in traces}
    fitted = []
    for obj in objects:
        links = [r for r in obj["links"] if r["memory_id"] in ids]
        if links or obj["profile_notes"]:
            fitted.append(
                {
                    **obj,
                    "links": links,
                    "mentioned_together": obj["mentioned_together"]
                    if len(links) == len(obj["links"])
                    else [],
                }
            )
    return fitted
