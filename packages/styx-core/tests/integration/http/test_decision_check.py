"""A tool completing is different from an independent assessment of the decision."""

import pytest
from styx_cognition_fixture import stack as stack  # noqa: PLC0414
from styx_experience import Transcript
from test_will_experience import History


@pytest.mark.parametrize(
    "verdict,kind,coordinate,expected",
    [
        ("confirmed", "action_result", "ordinal", 1),
        ("rejected", "action_result", "event", 1),
        (None, "action_result", "event", 0),
        ("confirmed", "action_error", "ordinal", 0),
        ("confirmed", "action_result", None, 0),
        ("confirmed", "action_result", "other", 0),
        ("invalid", "action_result", "ordinal", 0),
        ("confirmed", "action_result", "zero", 0),
        ("confirmed", "action_result", "bare", 0),
    ],
)
def test_external_check_of_own_action(stack, verdict, kind, coordinate, expected):
    h = History(stack)
    mid = h.step("Delta, first choice", objects=["Delta"])
    key = "decision"
    turn = h.turn("Delta", session_id="work", host_key=key)
    links = [] if coordinate == "bare" else [("maintained", mid)]
    h.reducer.event = ("Delta selected", "choice", links, ["Delta"], "action", 1.0)
    h.commit(
        key,
        [
            {"kind": "call", "tool_event_id": name, "name": "choose", "content": "Delta selected"}
            for name in ("one", "two")
        ],
        turn=turn,
    )
    check = h.post(
        "/cognition/observations",
        source_id="inspection",
        source_stream="test",
        source_sequence=1,
        observation_key="receipt",
        difference_kind=kind,
        content="External assessment",
        salience=0.8,
        confidence=0 if coordinate == "zero" else 1,
        reducer_name="audit",
        reducer_version="1",
        metadata={"decision_verdict": verdict} if verdict else {},
        action_ref=(
            {"host_key": key, "action_event_id": "one"}
            if coordinate == "event"
            else {"host_key": key, "action_ordinal": int(coordinate == "other")}
            if coordinate
            else None
        ),
    )
    assert check["correlation_status"] == ("resolved" if coordinate else "uncorrelated")
    assert h.inspect()["diagnostics"]["experience"]["trials"] == 0
    h.reducer = Transcript()
    h.consume("after")
    h.restart()
    h.reducer.calls = 0
    actual = h.inspect()
    assert actual["diagnostics"]["experience"]["trials"] == expected
    assert actual["diagnostics"]["evaluated_choices"] == (1 if coordinate == "bare" else expected)
    prompt = h.turn("Delta")["system_prompt_addition"]
    assert "decision_verdict" not in prompt and "evaluated_choices" not in prompt
