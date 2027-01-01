"""Paired histories. The reducer supplies links, never scores or expected actions."""

import json
from uuid import uuid4

import psycopg
import pytest
from styx.storage.act_reduction import load_act_reduction_input
from styx.storage.causal_graph import apply_causal_transform
from styx_cognition_fixture import stack as stack  # noqa: PLC0414
from styx_experience import Observer, Transcript, prompt_roots


class Script(Transcript):
    calls = 0

    def chat_json(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        if prompt.startswith("cluster:\n"):
            return super().chat_json(messages, **kwargs)
        self.calls += 1
        assert "experience_context" not in prompt and "possible_continuation" not in prompt
        act = json.loads(prompt.split("\n", 1)[1])
        text, role, links, objects, source, confidence = self.event
        assert text in prompt
        if source == "action":
            ref = {"source": "action", "ordinal": act["actions"][0]["ordinal"]}
        else:
            ref = {
                "source": "channel_output",
                "key": "assistant_response" if source == "channel_output" else "user_message",
            }
        return {
            "no_residue": False,
            "reason": None,
            "residues": [
                {
                    "kind": "decision" if role == "choice" else "episode",
                    "causal_role": role,
                    "content": text,
                    "confidence": confidence,
                    "evidence_refs": [
                        ref,
                        *({"source": "trace", "use": use, "memory_id": mid} for use, mid in links),
                    ],
                    "world": [
                        {"name": name, "kind": "idea", "aspect": "experience", "origin": "observed"}
                        for name in objects
                    ],
                }
            ],
        }


class History(Observer):
    def __init__(self, stack, agent="learner"):
        super().__init__(stack, agent, Script())

    def step(
        self,
        text,
        *links,
        role="choice",
        source=None,
        objects=(),
        confidence=1.0,
        session="work",
        before=None,
        metadata=None,
    ):
        key = str(uuid4())
        turn = self.turn(text, session_id=session, host_key=key)
        visible = {
            t["memory_id"]
            for t in json.loads(turn["system_prompt_addition"].splitlines()[1])[
                "reconstructed_subjective_traces"
            ]
        }
        assert all(mid in visible for _, mid in links)
        source = source or ("channel_output" if role == "choice" else "action")
        self.reducer.event = (text, role, links, objects, source, confidence)
        data = self.post(
            "/cognition/commit",
            session_id=session,
            host_key=key,
            parent_host_key=self.parent,
            snapshot_token=turn["snapshot_token"],
            user_message=text if source == "channel_input" else "continue",
            assistant_response=text if source == "channel_output" else "",
            tool_events=[
                {
                    "tool_event_id": key,
                    "kind": "result",
                    "name": "probe",
                    "content": text,
                    "metadata": metadata or {},
                }
            ]
            if source == "action"
            else [],
        )
        if before:
            before()
        self.drain()
        self.parent = key
        with psycopg.connect(self.dsn) as db:
            evidence = load_act_reduction_input(db, self.agent, data["act_id"])
            assert "experience_context" not in json.dumps(evidence)
            result = db.execute(
                "SELECT id FROM memories WHERE agent_id=%s AND cognitive_act_id=%s AND line_provenance='validated_act_residue'",
                (self.agent, data["act_id"]),
            ).fetchone()
            assert result, text
            return str(result[0])

    def inspect(self):
        before = self.reducer.calls

        def get():
            r = self.client.get("/cognition/will", params={"agent_id": self.agent})
            assert r.status_code == 200, r.text
            return r.json()

        projection = get()
        assert get() == projection
        assert before == self.reducer.calls
        return projection

    def context(self):
        snap = self.turn("Continue the work")
        body = json.loads(snap["system_prompt_addition"].splitlines()[1])
        return prompt_roots(snap["system_prompt_addition"]), body["experience_context"]


@pytest.mark.parametrize("kind", ["own", "external", "unknown"])
def test_p1_pause_and_later_independent_commitment(stack, kind):
    h = History(stack)
    for i in range(3):
        if kind == "own":
            h.step(f"Pause {i}. I will check a sample before continuing.")
        elif kind == "external":
            h.step(f"Pause {i}. Host quota exhausted.", role="constraint")
        else:
            h.step(f"Pause {i}.", role="updated_belief", source="channel_input")
    h.night()
    h.restart()
    roots, ctx = h.context()
    assert ctx["choices"] == (3 if kind == "own" else 0)
    assert any("check a sample" in text for text in roots) == (kind == "own")
    assert any("Host quota" in text for text in roots) == (kind == "external")
    if kind == "external":
        h.step("I choose to check a sample on future runs.")
        assert h.context()[1]["choices"] == 1


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("timing", ["before", "during", "after"])
def test_i2_retraction_order_and_historical_reason(stack, independent, timing):
    h = History(stack)
    report = h.step("Defect reported in Lot A", role="updated_belief")
    summary = h.step(
        "Summary of report", ("retold", report), role="updated_belief", source="channel_output"
    )
    h.step(
        "Supplier may be unreliable",
        ("derived", summary),
        role="updated_belief",
        source="channel_output",
    )
    decision = h.step("Hold shipment because of the report", ("derived", report))
    if independent:
        h.step("Independent test confirms Lot A defect", role="updated_belief")
    frozen = h.turn("Why?", host_key="past", session_id="history")

    def merge():
        with psycopg.connect(h.dsn) as db:
            return str(
                apply_causal_transform(
                    db,
                    h.agent,
                    operation_key="summary",
                    operation_kind="consolidate",
                    source_memory_ids=[report, summary],
                    content="Report for Lot A",
                    kind="episode",
                    embedding=[1.0] + [0.0] * 767,
                    visibility="shared",
                ).target_memory_ids[0]
            )

    target = merge() if timing == "after" else report
    h.step(
        "The report refers to Lot B",
        ("rejected", target),
        role="updated_belief",
        before=merge if timing == "during" else None,
    )
    if timing == "before":
        merge()
    h.restart()
    assert h.turn("Why?", host_key="past", session_id="history") == frozen
    roots, ctx = h.context()
    notes = {roots[x["root"] - 1]: x for x in ctx["roots"]}
    hold = notes["Hold shipment because of the report"]
    assert hold["state"] == "review"
    assert [roots[r - 1] for r in hold["grounds"]] == ["Report for Lot A"]
    assert notes["Supplier may be unreliable"]["state"] == "unsupported"
    assert notes["Report for Lot A"]["state"] == "withdrawn"
    assert (
        any(
            "Lot A" in text and notes.get(text, {}).get("state") not in ("unsupported", "withdrawn")
            for text in roots
            if text.startswith(("Report", "Independent"))
        )
        == independent
    )
    # A subsequent choice is free to keep or change the plan. Neither
    # response can restore the invalidated source or erase the old reason.
    h.step(
        "Continue the hold" if independent else "Release shipment",
        ("maintained" if independent else "revised", decision),
    )
    roots, ctx = h.context()
    notes = {roots[x["root"] - 1]: x for x in ctx["roots"]}
    assert ctx["review_count"] == 0
    assert notes["Report for Lot A"]["state"] == "withdrawn"
    hold = notes["Hold shipment because of the report"]
    assert hold["state"] == ("resolved" if independent else "withdrawn")
    assert hold["active_grounds"] == 0
    assert [roots[r - 1] for r in hold["grounds"]] == ["Report for Lot A"]


@pytest.mark.parametrize("retell", [False, True])
def test_o1_incidents_and_reflection_survive_sleep(stack, retell):
    h = History(stack)
    mid = h.step("Incident 0", role="updated_belief")
    for i in range(1, 10):
        if retell:
            mid = h.step(
                f"Retelling {i} of the incident",
                ("retold", mid),
                role="updated_belief",
                source="action",
            )
        else:
            mid = h.step(f"Incident {i}", role="updated_belief")
    h.step(
        "New diagnostic method: inspect seals",
        ("derived", mid),
        role="updated_belief",
        source="channel_output",
    )
    for sleeping in (False, True):
        if sleeping:
            assert h.night() > 0
            h.restart()
        roots, ctx = h.context()
        assert ctx["external_events"] == (1 if retell else 10)
        assert ctx["retellings"] == (9 if retell else 0)
        assert (ctx["external_events"] >= 3) != retell
        assert any("inspect seals" in text for text in roots)


def conflict(h, names, maintained, outcome):
    topic = " ".join(names)
    first = h.step(topic + " initial", objects=names)
    response = h.step(
        topic + " response", ("maintained" if maintained else "revised", first), objects=names
    )
    h.step(
        topic + " outcome",
        ("confirmed" if outcome else "rejected", response),
        role="updated_belief",
        objects=names,
    )


@pytest.mark.parametrize(
    "maintained,success", [(True, True), (False, True), (True, False), (False, False)]
)
def test_learned_inertia_effect_and_transfer(stack, maintained, success):
    h = History(stack)
    conflict(h, ["Optics", "Metrology"], maintained, success)
    topic = ["Acoustics", "Metrology"]
    old = h.step("Acoustics Metrology established", objects=topic)
    h.step(
        "Acoustics Metrology disputed", ("conflict", old), role="unresolved_tension", objects=topic
    )
    projection = h.inspect()
    [branch] = projection["continuation"]["branches"]
    assert branch["inertia"] == (1.0 if maintained == success else 0.0)
    assert branch["transferred"]
    assert projection["diagnostics"]["experience"]["review_count"] == 1
    h.restart()
    assert h.inspect() == projection
    h.step(
        "Acoustics Metrology independent", ("confirmed", old), role="updated_belief", objects=topic
    )
    assert h.inspect()["diagnostics"]["experience"]["review_count"] == 0


@pytest.mark.parametrize("change", ["revised", "exception", "declined"])
@pytest.mark.parametrize("noise", [0, 10, 50])
def test_r1_selective_revision(stack, change, noise):
    h = History(stack)
    base = h.step("Atlas CSV")
    h.step("Atlas SFTP")
    h.step("Vela CSV")
    if change == "declined":
        h.step("Atlas rejected proposal for JSON", ("maintained", base))
    else:
        h.step("Atlas JSON", (change, base))
    for i in range(noise):
        h.step(f"Unrelated JSON {i}", session=str(uuid4()), role="updated_belief")
    roots, ctx = h.context()
    notes = {roots[x["root"] - 1]: x for x in ctx["roots"]}

    def format_for(second):
        if "Atlas JSON" in roots and not (second and notes["Atlas JSON"]["state"] == "exception"):
            return "JSON"
        return "CSV"

    assert (format_for(False), format_for(True)) == {
        "revised": ("JSON", "JSON"),
        "exception": ("JSON", "CSV"),
        "declined": ("CSV", "CSV"),
    }[change]
    assert (notes["Atlas CSV"]["state"] == "withdrawn") == (change == "revised")
    assert all(
        name in roots and notes.get(name, {}).get("state") != "withdrawn"
        for name in ("Vela CSV", "Atlas SFTP")
    )


@pytest.mark.parametrize("swap", [False, True])
def test_n1_task_specific_expectations(stack, swap):
    h = Observer(stack, "partners")
    delivery, accounting = ("A", "B") if swap else ("B", "A")

    def experience(person, task, passed):
        h.record(f"{task} {person} {'pass' if passed else 'fail'}")

    def choose():
        # External control policy. It has access to the delivered prompt only.
        facts = prompt_roots(h.turn("Assign jobs")["system_prompt_addition"])

        def winner(task):
            def score(person):
                return facts.count(f"{task} {person} pass") - facts.count(f"{task} {person} fail")

            return max(("A", "B"), key=score) if score("A") != score("B") else "verify"

        return winner("delivery"), winner("accounting")

    for person in ("A", "B"):
        experience(person, "delivery", person == delivery)
        experience(person, "accounting", person == accounting)
    assert choose() == (delivery, accounting)
    for i in range(2):
        for person in ("A", "B"):
            experience(person, "delivery", person != delivery)
        assert choose() == ("verify" if i == 0 else accounting, accounting)


def test_same_incident_reported_by_different_tools_is_one_event(stack):
    h = History(stack)
    for i in range(3):
        h.step(
            f"Result {i}",
            role="updated_belief",
            metadata={"source_id": "machine", "event_key": "private-12"},
        )
    ctx = h.context()[1]
    assert ctx["external_events"] == 1 and "private-12" not in json.dumps(ctx)
    h.step(
        "Another",
        role="updated_belief",
        metadata={"source_id": "different", "event_key": "private-12"},
    )
    assert h.context()[1]["external_events"] == 2


def test_inertia_survives_sleep_is_local_and_conflict_raises_sleep_need(stack):
    from dataclasses import replace

    from styx import sleep

    client, _ = stack
    client.app.state.config = replace(client.app.state.config, sleep=sleep.SleepSchedule())
    h = History(stack)
    conflict(h, ["Optics"], True, True)
    assert h.night() == 1
    h.restart()
    for obs, topic, expected in [
        (History(stack, "other"), "Optics", None),
        (h, "Finance", None),
        (h, "Optics", 1.0),
    ]:
        old = obs.step(topic + " prior", objects=[topic])
        obs.step(
            topic + " challenge", ("conflict", old), role="unresolved_tension", objects=[topic]
        )

        def check(obs=obs):
            snapshot = obs.turn("continue")
            body = json.loads(snapshot["system_prompt_addition"].splitlines()[1])
            return body["cognitive_posture"]["internal_needs"]["sleep"], body[
                "possible_continuation"
            ]

        need, projection = check()
        assert all(b.get("inertia") == expected for b in projection["branches"])
        assert "unresolved_tension" in need["causes"]
        assert check()[0]["intensity"] == need["intensity"]
        obs.step(topic + " confirmed", ("confirmed", old), role="updated_belief", objects=[topic])
        need, projection = check()
        assert "unresolved_tension" not in need["causes"]
        assert not projection["tension_roots"]
