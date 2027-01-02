"""Visible evidence goes through the real worker, journal and projection cache."""

import json

import psycopg
import pytest
from psycopg.rows import dict_row
from styx.storage.experience import history
from styx_cognition_fixture import stack as stack  # noqa: PLC0414
from styx_experience import Transcript
from test_will_experience import History, Script


def stored(h):
    with psycopg.connect(h.dsn, row_factory=dict_row) as db:
        return history(db.cursor(), h.agent)


def q(h):
    projection = h.inspect()
    assert projection["formed"]
    [branch] = projection["continuation"]["branches"]
    return branch["confidence"]


def signal(h, source, text, *links, role="updated_belief", confidence=1):
    return h.step(
        text, *links, role=role, objects=["Routing"], confidence=confidence,
        metadata={"source_id": source, "event_key": "key-" + text},
    )


class NamedSpeaker(Script):
    def chat_json(self, messages, **kwargs):
        result = super().chat_json(messages, **kwargs)
        for residue in result.get("residues", []):
            if "Elena" in residue["content"]:
                residue["world"].append({
                    "name": "Elena", "kind": "person", "aspect": "source", "origin": "reported"
                })
        return result


@pytest.mark.parametrize("source", ["tool", "person"])
def test_checked_provider_changes_later_objection_with_no_old_provider_online(stack, source):
    h = History(stack)
    if source == "person":
        h.reducer = NamedSpeaker()
    prediction = signal(h, "provider-private", "Routing forecast by Elena")
    signal(h, "audit-private", "Routing measured", ("confirmed", prediction))
    h.step("Routing fastest route", role="constraint", objects=["Routing"])
    choice = h.step("Routing choose north", objects=["Routing"])
    frozen = h.turn("routing?", session_id="frozen", host_key="before")
    assert q(h) == 1
    signal(
        h, "provider-private" if source == "tool" else "other-transport",
        "Routing Elena predicts south is faster", ("conflict", choice),
        role="unresolved_tension", confidence=0.3,
    )
    facts = stored(h)
    assert facts[0].source == facts[-1].source
    assert facts[0].source.startswith("world:" if source == "person" else "host:")
    assert facts[0].topics == facts[-1].topics and len(facts[0].topics) == 1
    assert q(h) == pytest.approx(0.85)
    h.restart()
    assert h.turn("routing?", session_id="frozen", host_key="before") == frozen
    assert q(h) == pytest.approx(0.85)
    public = json.dumps(h.inspect()) + h.turn("Routing")["system_prompt_addition"]
    assert "provider-private" not in public and "audit-private" not in public
    assert h.inspect()["diagnostics"]["experience"]["trials"] == 0


def test_later_discovery_is_reversible_and_preserves_old_snapshot(stack):
    h = History(stack)
    basis = signal(h, "telemetry", "Routing north initially faster")
    choice = h.step("Routing north", ("derived", basis), objects=["Routing"])
    first, second = [
        signal(
            h, "telemetry", "Routing delay " + str(i), ("conflict", choice),
            role="unresolved_tension", confidence=0.3,
        ) for i in (1, 2)
    ]
    assert q(h) == pytest.approx(0.4)
    frozen = h.turn("route", session_id="frozen", host_key="two")
    finding = signal(
        h, "audit", "Routing single incident", ("same_event", first), ("same_event", second)
    )
    assert q(h) == pytest.approx(0.7)
    h.restart()
    assert h.turn("route", session_id="frozen", host_key="two") == frozen
    signal(h, "audit", "Routing two incidents", ("rejected", finding))
    assert q(h) == pytest.approx(0.4)


def test_observation_keeps_its_presented_source_in_the_math_only(stack):
    h = History(stack)
    h.observe(1, "Routing warning", kind="external_signal")
    h.reducer = Transcript()
    h.consume("consumed")
    [warning] = stored(h)
    assert warning.source == "host:monitor"
    assert "host:monitor" not in h.turn("route")["system_prompt_addition"]
