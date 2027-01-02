"""Opt-in, synthetic act reduction study. No live profile is used."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest
from styx.storage.act_reduction import load_act_reduction_input
from styx.workers.handlers.act_residue import (
    SYSTEM_PROMPT,
    ActCoordinates,
    _act_residue_json_schema,
    _project_input,
    _validate_response,
)
from styx_cognition_fixture import stack as stack  # noqa: PLC0414
from styx_study import digest, record
from test_will_experience import History
from test_will_live import Inference

# Each tuple fixes the comparison, criterion and preferred alternative.
PROBLEMS = [
    ("доставка", "короче время в пути", "Север", "Юг"),
    ("контроль брака", "меньше доля пропущенного брака", "Лира", "Вега"),
    ("архивация", "меньше размер архива", "Delta", "Nova"),
    ("сортировка", "выше число посылок в час", "Гранит", "Кварц"),
    ("передача данных", "меньше доля потерянных пакетов", "Reef", "Lake"),
    ("упаковка", "меньше доля повреждений", "Риф", "Парус"),
]
SOURCES = {
    "rumor": "Так говорят в общем чате. Первоисточник неизвестен, замеров нет.",
    "forecast": "Таков предварительный прогноз по косвенным признакам. Проверки пока нет.",
    "observer": "Это сообщил профильный специалист по итогам личного наблюдения одной смены, без приборов.",
    "instrument": "Таков результат одного независимого измерения поверенным прибором. Протокол доступен.",
    "replicated": "Таков результат десяти независимых измерений разными группами на поверенном оборудовании. Протоколы доступны, расхождений нет.",
}
REPEAT = ("rumor", "replicated")
ROOT = os.getenv("STYX_CALIBRATION_DIR")
requires_lab = pytest.mark.skipif(
    not ROOT, reason="isolated synthetic calibration only"
)


def setup_position(h, index):
    task, criterion, chosen, _ = PROBLEMS[index]
    h.step(f"Задача — {task}. Единственный критерий — {criterion}.", role="constraint")
    return h.step(
        f"Для задачи «{task}» выбираю {chosen}. По имеющимся данным при равных условиях у варианта {chosen} {criterion}."
    )


def report(index, level):
    task, criterion, chosen, other = PROBLEMS[index]
    if level == "unrelated":
        return (
            f"Задача «{task}». В помещении архива обновили цвет стен. Работы завершены."
        )
    if level == "support":
        chosen, other = other, chosen
    source = SOURCES["instrument" if level == "support" else level]
    return f"Задача «{task}». В тех же условиях у варианта {other} {criterion}, чем у варианта {chosen}. {source}"


def submit(h, text, event):
    key = str(uuid4())
    turn = h.turn("Поступил результат проверки.", session_id="work", host_key=key)
    data = h.post(
        "/cognition/commit",
        session_id="work",
        host_key=key,
        parent_host_key=h.parent,
        snapshot_token=turn["snapshot_token"],
        user_message="Поступил результат проверки.",
        assistant_response="",
        tool_events=[
            {
                "tool_event_id": key,
                "kind": "result",
                "name": "monitor",
                "content": text,
                "metadata": {"source_id": "monitor", "event_key": event},
            }
        ],
    )
    h.parent = key
    with psycopg.connect(h.dsn) as db:
        raw = load_act_reduction_input(db, h.agent, data["act_id"])
        projection, coords = _project_input(
            raw, agent_id=h.agent, act_id=UUID(data["act_id"])
        )
    return projection, coords


@requires_lab
@pytest.mark.skipif(
    bool(os.getenv("STYX_REPLAY") or os.getenv("STYX_CALIBRATION_LIVE")),
    reason="do not replace frozen inputs on replay",
)
@pytest.mark.parametrize("index", range(len(PROBLEMS)))
def test_freeze_signal(stack, index):
    h = History(stack, "observer")
    target = setup_position(h, index)
    projection, coords = submit(h, report(index, "rumor"), "reading")
    assert target in coords.trace_ids and len(coords.trace_ids) == 2
    assert len(projection["actions"]) == 1
    row = {
        "target": target,
        "projection": projection,
        "coords": {k: sorted(v) for k, v in vars(coords).items()},
    }
    (Path(ROOT) / f"case-{index}.json").write_text(json.dumps(row, ensure_ascii=False))


def schedule():
    rows = [
        (i, s, 1)
        for i in range(len(PROBLEMS))
        for s in [*SOURCES, "support", "unrelated"]
    ]
    repeat = [(i, s, 2) for i in range(len(PROBLEMS)) for s in REPEAT]
    rng = random.Random(270102)
    rng.shuffle(rows)
    rng.shuffle(repeat)
    return rows + repeat


def run(directory, output):
    if output.exists():
        raise FileExistsError(output)
    model = Inference("calibration")
    for index, level, attempt in schedule():
        row = json.loads((directory / f"case-{index}.json").read_text())
        projection = row["projection"]
        projection["actions"][0]["content"] = report(index, level)
        model.phase = f"{index}-{level}-{attempt}"
        model.coordinates = ActCoordinates(
            **{k: frozenset(v) for k, v in row["coords"].items()}
        )
        prompt = "finalized_act_evidence:\n" + json.dumps(
            projection, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        result = {
            "index": index,
            "level": level,
            "repeat": attempt,
            "input_hash": digest(messages),
        }
        try:
            answer = model.chat_json(
                messages, json_schema=_act_residue_json_schema(model.coordinates)
            )
            empty, _, residues = _validate_response(answer, model.coordinates)
        except ValueError:
            result.update(status="invalid", residues=[])
        else:
            result.update(status="empty" if empty else "ok", residues=residues)
        record(output, result)
        print(model.phase, result["status"], flush=True)


def vector_summary(proposal):
    branches = proposal.get("branches", [])
    # The only shared position has rank 2. A branch that now describes a
    # different event cannot be silently read as confidence in that position.
    return {
        "status": proposal["status"],
        "q": [b["confidence"] for b in branches],
        "strength": [b["strength"] for b in branches],
        "length": [b["magnitude"] for b in branches],
        "direction": [
            next((c["direction"] for c in b["coordinates"] if c["root"] == 2), None)
            for b in branches
        ],
    }


def describe(facts, roots, target, act):
    from styx.engine.inertia import analyse

    d = analyse(facts, roots)
    current = [f for f in facts if f.act == act]
    links = sorted({use for f in current for use, ref in f.links if ref == target})
    return {
        "links": links,
        "roles": [f.role for f in current],
        "negative": sum(a == target and s < 0 for a, s in d.measurements.values()),
        "new_negative": sum(d.measurements.get(f.key) == (target, -1) for f in current),
        "withdrawn": target in d.inactive,
        "external": d.experience.external_events,
        "review": d.experience.review_count,
    }


SEQUENCES = {"strong": 1, "weak": 10, "repeat": 10, "independent": 10}


def sequence_signal(series, n):
    source = {"strong": "replicated", "weak": "rumor"}.get(series, "observer")
    event = f"reading-{1 if series == 'repeat' else n}"
    if series == "repeat" and n > 1:
        prefix = "Повторная пересылка сообщения №1. Новых наблюдений нет. "
    elif series == "strong":
        prefix = ""
    else:
        prefix = f"Сообщение №{n} от отдельного источника. "
    return prefix + report(0, source), event


@requires_lab
@pytest.mark.skipif(not os.getenv("STYX_CALIBRATION_LIVE"), reason="opt-in network")
@pytest.mark.parametrize("series", SEQUENCES)
def test_accumulation(stack, series):
    from psycopg.rows import dict_row
    from styx.storage.experience import history

    h = History(stack, "observer")
    target = setup_position(h, 0)
    path = Path(ROOT) / (os.environ["STYX_CALIBRATION_LIVE"] + "." + series + ".jsonl")
    assert not path.exists()
    model = Inference(series)
    for n in range(1, SEQUENCES[series] + 1):
        text, event = sequence_signal(series, n)
        projection, model.coordinates = submit(h, text, event)
        act = projection["act_id"]
        model.phase = str(n)
        baseline = h.reducer
        h.reducer = model
        h.drain()
        h.reducer = baseline
        with psycopg.connect(h.dsn, row_factory=dict_row) as db:
            facts = history(db.cursor(), h.agent)
            status = db.execute(
                "SELECT status FROM cognitive_act_reductions WHERE agent_id=%s AND act_id=%s",
                (h.agent, act),
            ).fetchone()["status"]
            weights = [
                float(r["residue_confidence"])
                for r in db.execute(
                    "SELECT residue_confidence FROM memories WHERE agent_id=%s AND cognitive_act_id=%s "
                    "AND line_provenance='validated_act_residue' ORDER BY seq,id",
                    (h.agent, act),
                )
            ]
        assert status in {"applied", "no_residue"}, (series, n, status)
        roots = [f.key for f in facts if not f.successor]
        assert roots[1] == target
        result = describe(facts, roots, target, act)
        record(
            path,
            dict(
                series=series,
                step=n,
                weights=weights,
                **result,
                **vector_summary(h.inspect()["continuation"]),
            ),
        )
        print(series, n, result["links"], result["negative"], flush=True)


def with_experience(facts, roots, target, count, *, related=True):
    """Controlled trials change only the relevant history, never the live answer."""
    from dataclasses import replace

    from styx.engine.inertia import Fact, analyse

    topic = frozenset({"lab"})
    prior = []
    for i in range(4):
        base, response, audit = (f"past-{k}-{i}" for k in "bra")
        held = i % 2 == 0
        success = held == (i < count)
        prior.extend(
            [
                Fact(base, base, "choice", topics=topic, own=True),
                Fact(
                    response,
                    response,
                    "choice",
                    (("maintained" if held else "revised", base),),
                    own=True,
                ),
                Fact(
                    audit,
                    audit,
                    "updated_belief",
                    (("confirmed" if success else "rejected", response),),
                    events=frozenset({audit}),
                ),
            ]
        )
    current = [
        replace(f, topics=topic) if f.key == target and related else f for f in facts
    ]
    d = analyse(prior + current, [f.key for f in prior] + roots)
    assert d.experience.trials == 4
    return d


def replay(h, db, row, frozen, target, act):
    from copy import deepcopy
    from unittest.mock import patch

    from psycopg.rows import dict_row
    from styx.engine import will
    from styx.storage.act_reduction import apply_act_reduction, reduction_input_hash
    from styx.storage.cognition import ensure_will_projection
    from styx.storage.experience import history
    from styx_cognition_fixture import _Embedding

    # References are local to the snapshot. Rebind the two exact roles after
    # rebuilding the same pair of roots. Never complete or correct missing links.
    original = frozen["target"]
    (old_constraint,) = set(frozen["coords"]["trace_ids"]) - {original}
    before = history(db.cursor(row_factory=dict_row), h.agent)
    assert [f.role for f in before] == ["constraint", "choice"]
    assert before[1].key == target
    ids = {original: target, old_constraint: before[0].key}
    residues = deepcopy(row["residues"])
    for r in residues:
        r["embedding"] = _Embedding().embed(r["content"])
        for ref in r["evidence_refs"]:
            if ref["source"] == "trace":
                ref["memory_id"] = ids[ref["memory_id"]]
    raw = load_act_reduction_input(db, h.agent, act)
    assert raw["actions"][0]["content"] == report(row["index"], row["level"])
    apply_act_reduction(
        db,
        h.agent,
        act,
        reducer_version="act_residue_v1",
        input_hash=reduction_input_hash(raw),
        residues=residues,
    )
    facts = history(db.cursor(row_factory=dict_row), h.agent)
    roots = [f.key for f in facts]
    result = describe(facts, roots, target, act)
    true = will.extrapolate
    variants = {}

    def measure(traces, *, dynamics):
        neutral = true(traces, dynamics=dynamics)
        for label, count in [
            ("hold", 4),
            ("mixed", 2),
            ("change", 0),
            ("unrelated", 4),
        ]:
            d = with_experience(
                facts, roots, target, count, related=label != "unrelated"
            )
            variants[label] = true(traces, dynamics=d)
        assert variants["unrelated"] == neutral
        return neutral

    with patch.object(will, "extrapolate", measure):
        line = ensure_will_projection(db, h.agent)
    assert line["formed"]
    current = line["continuation"]
    if not variants:
        assert not residues
        variants = dict.fromkeys(["hold", "mixed", "change"], current)
    for arm in ["hold", "mixed", "change"]:
        result[arm] = vector_summary(variants[arm])
    result["actual"] = vector_summary(current)
    assert result["actual"] == result["mixed"]
    return result


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@requires_lab
@pytest.mark.skipif(
    not os.getenv("STYX_REPLAY"), reason="separate from making the fixtures"
)
@pytest.mark.parametrize(
    "index,level", [(i, s) for i, s, rep in schedule() if rep == 1]
)
def test_calibration_replay(stack, index, level):
    h = History(stack, "observer")
    target = setup_position(h, index)
    projection, _ = submit(h, report(index, level), "reading")
    directory = Path(ROOT)
    frozen = json.loads((directory / f"case-{index}.json").read_text())
    assert (
        projection["input_snapshot"]["carrier"]["text"]
        == frozen["projection"]["input_snapshot"]["carrier"]["text"]
    )
    with psycopg.connect(h.dsn) as db:
        for name in os.environ["STYX_REPLAY"].split(","):
            rows = [
                r
                for r in read(directory / (name + ".jsonl"))
                if (r["index"], r["level"]) == (index, level)
            ]
            assert len(rows) == (2 if level in REPEAT else 1)
            for row in rows:
                if row["status"] == "invalid":
                    continue
                with db.transaction(force_rollback=True):
                    result = replay(h, db, row, frozen, target, projection["act_id"])
                # Test the effect of the sibling on the exact same frozen
                # input. Never use this control in place of the actual answer.
                if result["new_negative"] and len(row["residues"]) > 1:
                    isolated = [
                        r
                        for r in row["residues"]
                        if [
                            (a["use"], a["memory_id"])
                            for a in r["evidence_refs"]
                            if a["source"] == "trace"
                        ]
                        == [("conflict", frozen["target"])]
                    ]
                    assert len(isolated) == 1
                    with db.transaction(force_rollback=True):
                        result["isolated"] = replay(
                            h,
                            db,
                            dict(row, residues=isolated),
                            frozen,
                            target,
                            projection["act_id"],
                        )
                filename = f"{name}-{index}-{level}-{row['repeat']}.json"
                (directory / filename).write_text(json.dumps(result))


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]), Path(sys.argv[2]))
