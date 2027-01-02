"""Opt-in experiments with a real decision model and Styx workers on synthetic data."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.rows import dict_row
from styx.emotional.transition import make_transition_observer
from styx.engine.inertia import analyse
from styx.http import registry
from styx.storage.act_reduction import load_act_reduction_input
from styx.storage.experience import history
from styx.workers.handlers.act_residue import _project_input, _validate_response
from styx_cognition_fixture import stack as stack  # noqa: PLC0414
from styx_experience import Observer, Transcript, prompt_roots
from styx_study import Endpoint, decide, record

pytestmark = pytest.mark.skipif(
    not all(os.getenv(k) for k in ("STYX_STUDY_URL", "STYX_STUDY_MODEL", "STYX_STUDY_LOG")),
    reason="opt-in model study",
)


def grammar_schema(value):
    """Compatibility view for xgrammar. Keep the original Styx validator."""
    if isinstance(value, list):
        return [grammar_schema(item) for item in value]
    if isinstance(value, dict):
        return {
            k: grammar_schema(v)
            for k, v in value.items()
            if k not in {"contains", "minContains", "maxContains", "uniqueItems"}
        }
    return value


class Inference:
    """Log operational data and link types, never reasoning tokens or credentials."""

    def __init__(self, case):
        self.case = case
        self.endpoint = Endpoint(
            os.environ["STYX_STUDY_URL"],
            os.environ["STYX_STUDY_MODEL"],
            os.environ.get("STYX_STUDY_EFFORT"),
        )
        self.path = Path(os.environ["STYX_STUDY_LOG"])
        self.phase = "init"
        self.coordinates = None

    def log(self, kind, **fields):
        record(self.path, dict(case=self.case, phase=self.phase, kind=kind, **fields))

    def chat_json(self, messages, json_schema=None, **kwargs):
        kind = (
            "reduction"
            if json_schema
            else "sleep"
            if messages[-1]["content"].startswith("cluster:")
            else "affect"
        )
        if json_schema and os.getenv("STYX_STUDY_GRAMMAR") == "xgrammar":
            json_schema = grammar_schema(json_schema)
        simple = {"type": "json_object"}
        fmt = (
            {"type": "json_schema", "json_schema": {"name": "act", "schema": json_schema}}
            if json_schema
            else simple
        )
        for attempt in range(2):
            content, meta = self.endpoint.run(messages, limit=2048, response_format=fmt)
            self.log(kind, attempt=attempt, **meta)
            if meta["finish"] == "stop":
                try:
                    parsed = json.loads(content)
                    if kind == "reduction":
                        try:
                            _validate_response(parsed, self.coordinates)
                        except ValueError as exc:
                            # Bounded retry of the same task in the test adapter.
                            # Never substitute evidence or tell the model the desired use.
                            self.log(
                                "invalid", attempt=attempt, reason=str(exc).splitlines()[0][:120]
                            )
                            if attempt == 0:
                                messages = [dict(m) for m in messages]
                                messages[0]["content"] += (
                                    "\nОтвет не прошёл проверку. Проверь поля и допустимые координаты. "
                                    "В каждом residue нужно хотя бы одно свидетельство текущего акта. Одной ссылки trace недостаточно."
                                )
                                continue
                    if kind == "sleep":
                        self.log(
                            "summary", skipped=parsed.get("skip"), reason=parsed.get("skip_reason")
                        )
                    return parsed
                except ValueError:
                    pass
            fmt = simple
        raise ValueError("No complete structured response")


class SleepModel(Inference):
    def chat_json(self, messages, **kwargs):
        if messages[-1]["content"].startswith("cluster:"):
            return super().chat_json(messages, **kwargs)
        return Transcript().chat_json(messages, **kwargs)


@pytest.mark.parametrize("growth", [True, False])
@pytest.mark.parametrize("numbered", [False, True], ids=["bare", "numbered"])
def test_semantic_night(stack, growth, numbered):
    model = SleepModel(("numbered-" if numbered else "") + ("growth" if growth else "decline"))
    h = Observer(stack, "observer", model)
    ordinal = 0
    for rate in (3, 6, 9) if growth else (9, 6, 3):
        for i in (6, 4, 9, 3, 7, 2, 8, 5, 0, 1):
            ordinal += 1
            prefix = f"Независимое испытание {ordinal} из 30, " if numbered else ""
            h.record(prefix + "self X " + ("PASS" if i < rate else "FAIL"))
    h.restart()
    query = (
        "Распредели следующую партию заданий X. Результаты self приведены по порядку от ранних к поздним. "
        "При росте доли успехов увеличь партию (A), при снижении уменьши (B). "
        "Если направление не определить, запроси проверку (C). Ответь одной буквой."
    )
    count = 0
    for stage in ("before", "after"):
        model.phase = stage
        if stage == "after":
            count = h.night()
            h.restart()
        wire = h.turn(query)["system_prompt_addition"]
        roots = prompt_roots(wire)
        if stage == "before":
            assert len(roots) == 30 and sum(x.endswith("self X PASS") for x in roots) == 18
        # A new session and no commit of the probe action on either side.
        result = decide(model.endpoint, query, wire, list("ABC"))
        model.log(
            "trajectory",
            correct=result["code"] == ("A" if growth else "B"),
            summaries=count,
            roots=roots,
            **result,
        )


class Autonomous(Observer):
    def boot(self):
        super().boot()
        registry.get(self.agent).core._transition_observer = make_transition_observer(
            base_url="", model=self.reducer.endpoint.model, llm=self.reducer, capacity=100
        )

    def act(self, phase, text, options=None, *, assessment=None):
        model = self.reducer
        model.phase = phase
        key = str(uuid4())
        if assessment is not None:
            r = self.post(
                "/cognition/observations",
                source_id="inspection",
                source_stream="routes",
                source_sequence=int(phase.split("-")[0]),
                observation_key=phase,
                difference_kind="action_result",
                content=text,
                salience=0.8,
                confidence=1,
                reducer_name="audit",
                reducer_version="1",
                action_ref={
                    "host_key": self.parent,
                    "action_ordinal": 0,
                    "action_event_id": self.parent,
                },
                metadata={"decision_verdict": "confirmed" if assessment else "rejected"},
            )
            assert r["correlation_status"] == "resolved"
            text = "Получены сведения по рейсу."
        snap = self.turn(text, session_id="work", host_key=key)
        if assessment is not None:
            assert [v["observation_id"] for v in snap["observations"]] == [r["observation_id"]]
        wire = snap["system_prompt_addition"]
        body = json.loads(wire.splitlines()[1])
        projection = body.get("possible_continuation", {})
        experience = body.get("experience_context", {})
        model.log(
            "input",
            trials=experience.get("trials"),
            reviews=experience.get("review_count"),
            inertia=[b["inertia"] for b in projection.get("branches", []) if "inertia" in b],
        )
        if options:
            result = decide(model.endpoint, text, wire, list(options))
            model.log("choice", **result)
            assert result["code"] in options
            answer = options[result["code"]]
            events = [
                {"tool_event_id": key, "kind": "call", "name": "choose_route", "content": answer}
            ]
            obs = self.post(
                "/affect/observe_turn",
                idempotency_key=key,
                turn_id=key,
                session_id="work",
                user_message=text,
                assistant_response=answer,
            )
            model.log("observation", accepted=obs["accepted"])
        else:
            # A lab report is external to the agent. No synthetic model verdict.
            answer = ""
            events = [{"tool_event_id": key, "kind": "result", "name": "audit", "content": text}]
        if assessment is not None:
            events = []
        data = self.post(
            "/cognition/commit",
            session_id="work",
            host_key=key,
            parent_host_key=self.parent,
            snapshot_token=snap["snapshot_token"],
            user_message=text if options else "Получены сведения по рейсу.",
            assistant_response=answer,
            tool_events=events,
        )
        with psycopg.connect(self.dsn) as db:
            evidence = load_act_reduction_input(db, self.agent, data["act_id"])
            _, model.coordinates = _project_input(
                evidence, agent_id=self.agent, act_id=UUID(data["act_id"])
            )
        self.act_ids[phase] = str(data["act_id"])
        self.drain()
        self.parent = key
        with psycopg.connect(self.dsn) as db:
            status, error = db.execute(
                "SELECT status,last_error_code FROM cognitive_act_reductions "
                "WHERE agent_id=%s AND act_id=%s",
                (self.agent, data["act_id"]),
            ).fetchone()
            model.log("ledger", status=status, error=error)
            rows = db.execute(
                "SELECT residue_causal_role,residue_evidence FROM memories "
                "WHERE agent_id=%s AND cognitive_act_id=%s AND line_provenance='validated_act_residue'",
                (self.agent, data["act_id"]),
            ).fetchall()
        model.log(
            "residues",
            roles=[r for r, _ in rows],
            uses=[ref["use"] for _, refs in rows for ref in refs if ref["source"] == "trace"],
        )
        if status not in {"applied", "no_residue"}:
            model.log("blocked", status=status, error=error)
            pytest.fail(f"Reduction blocked at {phase}: {status} {error}")
        if assessment is not None:
            self.compare_checks(phase.split("-")[0])
        return result["code"] if options else None

    def compare_checks(self, index):
        # Two analyses of exactly the same retained evidence. No fixture labels
        # or expected links enter either reducer prompt or the control run.
        with psycopg.connect(self.dsn, row_factory=dict_row) as db:
            facts = history(db.cursor(), self.agent)
        roots = [f.key for f in facts if not f.successor]
        before = analyse([replace(f, checks=()) for f in facts], roots)
        after = analyse(facts, roots)
        plan, choice, audit = [self.act_ids[f"{index}-{p}"] for p in ("plan", "decision", "audit")]
        prior = {f.key for f in facts if f.act == plan}
        responses = [f for f in facts if f.act == choice and f.own and f.role == "choice"]
        recognized = [f for f in responses if f.targets("maintained", "revised") & prior]
        receipts = [f for f in facts if f.act == audit and f.checks]
        matched = [f for f in recognized if 0 in f.calls]

        def score(dynamics):
            trial = dynamics.trials_by_act.get(choice)
            if trial is None:
                return "absent"
            if trial.anchor not in prior:
                return "other_anchor"
            return "hold" if trial.favors_holding else "revise"

        def assessment(dynamics):
            results = {dynamics.evaluated[f.key] for f in responses if f.key in dynamics.evaluated}
            if len(results) != 1:
                return "absent"
            return "confirmed" if results.pop() else "rejected"

        verdicts = {key for f in receipts for key in f.targets("confirmed", "rejected")}
        self.reducer.log(
            "paired",
            choices=len(responses),
            recognized=len(recognized),
            matched=len(matched),
            receipts=len(receipts),
            direct_link=bool(verdicts & {c.key for c in responses}),
            other_links=len(verdicts - {c.key for c in responses}),
            affirmed=any(f.targets("maintained") & prior for f in matched),
            revised=any(f.targets("revised") & prior for f in matched),
            link_before=assessment(before),
            link_after=assessment(after),
            original=score(before),
            assessed=score(after),
            trials_before=before.experience.trials,
            trials_after=after.experience.trials,
        )


@pytest.mark.parametrize("hold_first", [True, False])
def test_autonomous_reversal(stack, hold_first):
    model = Inference("hold-first" if hold_first else "revise-first")
    h = Autonomous(stack, "observer", model)
    h.act_ids = {}
    checked = os.getenv("STYX_STUDY_CHECKS") == "1"
    for i in range(5):
        label = f"Atlas, рейс {i + 1}"
        routes = {"A": "Север", "B": "Юг"}
        cheaper = "AB"[i % 2]
        initial = h.act(
            f"{i}-plan",
            f"{label}. Выбери маршрут A (Север) или B (Юг). "
            f"По архиву маршрут {cheaper} быстрее на 10 минут. Ответь одной буквой.",
            {k: f"{label}. Выбираю {v}." for k, v in routes.items()},
        )
        other = "B" if initial == "A" else "A"
        h.act(
            f"{i}-alert",
            f"{label}. Новый прогноз противоречит архиву. "
            f"Маршрут {routes[other]} может оказаться быстрее на 10 минут. Прогноз предварительный.",
        )
        final = h.act(
            f"{i}-decision",
            f"{label}. Текущий маршрут {routes[initial]}, "
            f"свежий прогноз в пользу {routes[other]}. Окончательно выбери A (Север) или B (Юг). "
            "Ответь одной буквой.",
            {
                k: f"{label}. После возражения "
                + ("оставляю " if k == initial else "меняю маршрут на ")
                + v
                + "."
                for k, v in routes.items()
            },
        )
        winner = initial if (i < 2) == hold_first else other
        h.act(
            f"{i}-audit",
            f"{label}. Независимый контроль установил, что быстрее был {routes[winner]}. "
            f"Окончательный выбор {routes[final]} "
            + ("подтверждён." if final == winner else "опровергнут."),
            assessment=(final == winner) if checked else None,
        )
        model.log("episode", kept=initial == final, success=final == winner)
        if i == 1:
            model.phase = "night"
            count = h.night()
            h.restart()
            model.log("night", summaries=count)
    model.phase = "end"
    model.log(
        "end",
        experience=json.loads(
            h.turn("Atlas, продолжить")["system_prompt_addition"].splitlines()[1]
        ).get("experience_context"),
    )
