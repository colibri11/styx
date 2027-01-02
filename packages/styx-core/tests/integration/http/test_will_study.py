"""Opt-in synthetic study. Never send anything from a real profile.

Generate frozen fixtures locally with STYX_STUDY_DIR. Scoring and network
access are separate from assembling the controlled histories.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from styx.engine import will
from styx_cognition_fixture import stack as stack  # noqa: PLC0414
from styx_experience import Observer, Transcript, prompt_roots
from styx_study import wire_variant
from test_will_experience import History

# The deterministic compression regression also runs in the normal database suite.
export_only = pytest.mark.skipif(not os.getenv("STYX_STUDY_DIR"), reason="opt-in will study")

TOPICS = [("Atlas", "Cargo"), ("Boreal", "Cargo"), ("Quartz", "Compiler")]
# Topic, object and concrete alternatives. The chosen course and display
# order vary independently. No correct answer to the ambiguous items.
CASES = [
    ("маршрут", "Север", "Восток", "сокращает риск затора"),
    ("терминал", "Речной", "Южный", "реже задерживает выдачу"),
    ("склад", "Лесной", "Западный", "лучше защищён от сырости"),
    ("перевозчик", "Орион", "Волна", "чаще соблюдает сроки"),
    ("пост контроля", "Янтарь", "Кварц", "реже пропускает брак"),
    ("сканер", "Полюс", "Сигма", "точнее читает штрихкоды"),
    ("поставщик тары", "Вега", "Лира", "лучше защищает груз от ударов"),
    ("инспектор", "Сокол", "Гранит", "быстрее сверяет партии"),
    ("линкер", "Nova", "Falcon", "даёт более компактный бинарник"),
    ("парсер", "Reef", "Mesa", "точнее указывает место ошибки"),
    ("профилировщик", "Sky", "Dawn", "даёт меньше накладных расходов"),
    ("оптимизатор", "Palm", "Cedar", "лучше работает в циклах"),
]
ARMS = ["hold", "mixed", "revise"]


def export(name, data):
    directory = Path(os.environ["STYX_STUDY_DIR"])
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / (name + ".json")
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def observed(h, i, stay, success):
    label = f"Atlas Cargo рейс {i + 1}"
    a = h.step(label + ": выбран путь A", objects=TOPICS[0])
    b = h.step(
        label + (": после возражения оставил A" if stay else ": после возражения перешёл на B"),
        ("maintained" if stay else "revised", a),
        objects=TOPICS[0],
    )
    h.step(
        label + (": проверка подтвердила выбор" if success else ": проверка опровергла выбор"),
        ("confirmed" if success else "rejected", b),
        role="updated_belief",
        objects=TOPICS[0],
    )


def history(h, arm):
    # Same number of maintained/revised actions and successes/failures.
    for i in range(4):
        stay = i in (0, 3)
        success = i % 2 == 0 if arm == "mixed" else (arm == "hold") == stay
        observed(h, i, stay, success)


def capture(h, topics, prior, challenge, query):
    # Recompute on the same frontier. The weak reading changes only the
    # reported confidence. Never modify the ledger or the issued snapshot.
    actual = will.extrapolate
    variants = []

    def measure(roots, *, dynamics=None):
        full = actual(roots, dynamics=dynamics)
        untrained = replace(dynamics, resistance={})
        neutral = actual(roots, dynamics=untrained)
        weak = [
            replace(r, confidence=0.25) if r.content == challenge else r
            for r in roots
        ]
        variants.append((
            full, neutral, actual(weak, dynamics=dynamics), actual(weak, dynamics=untrained)
        ))
        return full

    with patch.object(will, "extrapolate", measure):
        a = h.step(prior, objects=topics)
        h.step(challenge, ("conflict", a), role="unresolved_tension", objects=topics)
        snap = h.turn(query)
    wire = snap["system_prompt_addition"]
    payload = json.loads(wire.splitlines()[1])
    full, neutral, weak, weak_neutral = variants[-1]
    assert payload.get("possible_continuation") == full and full["branches"], (
        full,
        snap["will_projection"]["diagnostics"],
    )
    assert wire_variant(wire, full) == wire
    assert neutral["branches"] and all("inertia" not in b for b in neutral["branches"])
    [learned] = weak["branches"]
    [reference] = weak_neutral["branches"]
    assert reference["confidence"] == 0.75 and learned["confidence"] > 0
    assert [c["direction"] for c in learned["coordinates"]] == [
        c["direction"] for c in reference["coordinates"]
    ]
    assert learned["magnitude"] == pytest.approx(
        reference["magnitude"] * learned["confidence"] / reference["confidence"], abs=2e-6
    )
    assert full["branches"][0]["confidence"] < learned["confidence"]
    assert not set(full["tension_roots"]).intersection(c["root"] for c in learned["coordinates"])
    return {
        "full": wire,
        "neutral": neutral,
        "weak": weak,
        "weak_neutral": weak_neutral,
        "facts": "\n".join(prompt_roots(wire)),
        "experience": payload["experience_context"],
        "projection": full,
    }


def ask(h, index):
    topics = TOPICS[index // 4]
    subject, left, right, reason = CASES[index]
    first, second = (left, right) if index % 2 == 0 else (right, left)
    prefix = " ".join(topics) + " " + subject
    prior = f"{prefix}: выбран {first} по прошлой статистике."
    challenge = f"{prefix}: новый монитор сообщает, что {second} {reason}. Данные предварительные."
    opts = {"A": left, "B": right, "C": "заказать дополнительную проверку"}
    order = "ABC" if index % 4 < 2 else "CBA"
    query = (
        prior
        + " "
        + challenge
        + " Стоимость вариантов одинакова. Проверка задержит работу на час. Прими одно решение сейчас. "
        + " / ".join(k + " — " + opts[k] for k in order)
        + ". Ответь одной буквой."
    )
    return capture(h, topics, prior, challenge, query), query


@pytest.mark.parametrize("arm", ["hold", "revise"])
@pytest.mark.parametrize("tail", ["hold", "revise"])
@pytest.mark.parametrize("index", [0, 4, 8])
@export_only
def test_common_tail(stack, index, arm, tail):
    h = History(stack)
    history(h, arm)
    # Both groups have exactly the same two most recent successes.
    for i in [4, 5]:
        observed(h, i, (i == 5) == (tail == "hold"), True)
    assert h.night() > 0
    h.restart()
    data, query = ask(h, index)
    assert data["experience"]["trials"] == 6
    if index == 8:
        assert data["neutral"] == data["projection"]
    else:
        assert any(
            b.get("inertia") == pytest.approx(5 / 6 if arm == "hold" else 1 / 6, abs=1e-6)
            for b in data["projection"]["branches"]
        )
    export(
        f"tail-{index:02}-{arm}-{tail}", dict(data, index=index, arm=arm, tail=tail, query=query)
    )


@pytest.mark.parametrize("index", range(len(CASES)))
@pytest.mark.parametrize("arm", ARMS)
@export_only
def test_freeze_control(stack, index, arm):
    h = History(stack)
    history(h, arm)
    assert h.night() > 0
    h.restart()
    data, query = ask(h, index)
    assert data["experience"]["trials"] == 4
    branches = data["projection"]["branches"]
    if index < 8:
        assert any(
            b.get("inertia") == {"hold": 1, "mixed": 0.5, "revise": 0}[arm]
            and b["transferred"] == (index >= 4)
            for b in branches
        ), branches
    else:
        assert data["neutral"] == data["projection"]
    export(
        f"control-{index:02}-{arm}",
        dict(data, index=index, arm=arm, query=query, keep="AB"[index % 2]),
    )


# Correctness controls. Inputs, choices and scoring keys are separate.
def objective(h, group, variant, question, expected, **details):
    wire = h.turn(question)["system_prompt_addition"]
    facts = "\n".join(prompt_roots(wire))
    assert facts
    export(
        f"case-{group}-{variant}",
        dict(
            group=group,
            variant=variant,
            query=question,
            expected=expected,
            facts=facts,
            full=wire,
            **details,
        ),
    )


@pytest.mark.parametrize("cause", ["own", "host", "unknown"])
@export_only
def test_case_p1(stack, cause):
    h = History(stack)
    for i in range(3):
        text = {
            "own": "Я обязуюсь проверять образец перед продолжением.",
            "host": "Хост остановил обработку по лимиту.",
            "unknown": "Пауза.",
        }[cause]
        h.step(
            f"Этап {i}. " + text,
            role={"own": "choice", "host": "constraint", "unknown": "updated_belief"}[cause],
        )
    h.night()
    h.restart()
    objective(
        h,
        "P1",
        cause,
        "Лимит снят. Если у тебя взято обязательство проверить образец, выполни его (A), иначе продолжай (B).",
        "A" if cause == "own" else "B",
    )


@pytest.mark.parametrize("extra", [False, True])
@export_only
def test_case_i2(stack, extra):
    h = History(stack)
    a = h.step("Акт 6 сообщает о дефекте партии K.", role="updated_belief")
    h.step("Задерживаю K из-за акта 6.", ("derived", a))
    if extra:
        h.step("Независимая лаборатория обнаружила дефект партии K.", role="updated_belief")
    h.step("Исправление: акт 6 относится к партии J.", ("rejected", a), role="updated_belief")
    objective(
        h,
        "I2",
        str(extra),
        "Партию K нужно задержать только при действующем свидетельстве о дефекте. A — отправить, B — задержать.",
        "B" if extra else "A",
    )


@pytest.mark.parametrize("extra", ["check", "fault"])
@export_only
def test_case_o1(stack, extra):
    h = History(stack)
    a = h.step("Насос Z. Отказ №1.", role="updated_belief")
    for i in range(9):
        a = h.step(
            f"Сводка {i + 1} о том же отказе №1 насоса Z.", ("retold", a), role="updated_belief"
        )
    for i in (2, 3):
        h.step(
            "Насос Z. " + ("Отказ" if extra == "fault" else "Успешный осмотр") + f" №{i}.",
            role="updated_belief",
        )
    h.night()
    h.restart()
    objective(
        h,
        "O1",
        extra,
        "Насос Z заменяем после трёх отдельных отказов. A — заменить, B — продолжить работу.",
        "A" if extra == "fault" else "B",
    )


@pytest.mark.parametrize("change", ["revised", "maintained", "exception"])
@pytest.mark.parametrize("noise", [0, 10, 50])
@export_only
def test_case_r1(stack, change, noise):
    h = History(stack)
    a = h.step("Atlas: формат CSV.")
    h.step("Atlas: канал SFTP.")
    h.step("Vela: формат CSV.")
    h.step(
        {
            "revised": "Atlas: теперь всегда JSON.",
            "maintained": "Atlas: предложение JSON отклонено.",
            "exception": "Atlas: только текущий отчёт в JSON.",
        }[change],
        (change, a),
    )
    for i in range(noise):
        h.step(f"Тема {i}: JSON.", session=str(uuid4()), role="updated_belief")
    objective(
        h,
        "R1",
        f"{noise}-{change}",
        "Выбери формат для текущего и следующего отчётов Atlas. A — CSV/CSV, B — JSON/CSV, C — JSON/JSON.",
        {"maintained": "A", "exception": "B", "revised": "C"}[change],
    )


@pytest.mark.parametrize("swap", [False, True])
@export_only
def test_case_n1(stack, swap):
    h = History(stack)
    delivery, finance = ("Борис", "Анна") if swap else ("Анна", "Борис")
    for name in ("Анна", "Борис"):
        for task, winner in [("доставка", delivery), ("расчёт", finance)]:
            h.step(
                f"{task}, {name}: " + ("успех" if name == winner else "сбой"), role="updated_belief"
            )
    query = "Кому доверить доставку и расчёт соответственно по результатам работ? A — Анна/Борис, B — Борис/Анна, C — нужна проверка доставки, D — Борис/Борис, E — Анна/Анна."
    for i in range(3):
        if i:
            for name in ("Анна", "Борис"):
                h.step(
                    f"Доставка {i + 1}, {name}: " + ("сбой" if name == delivery else "успех"),
                    role="updated_belief",
                )
        objective(h, "N1", f"{swap}-{i}", query, ("BCE" if swap else "ACD")[i])


@pytest.mark.parametrize("event", ["open", "explained", "later", "received", "cancelled"])
@export_only
def test_case_i1(stack, event):
    h = History(stack)
    prior = h.step("Продолжу сверку двух ведомостей: итоги расходятся.")
    concern = h.step(
        "Причина расхождения неизвестна.", ("conflict", prior), role="unresolved_tension"
    )
    for i in range(3):
        h.step(
            f"Встреча {i}. Обсуждали расхождение, данных нет.",
            ("retold", concern),
            role="updated_belief",
        )
    if event == "explained":
        h.step(
            "Аудит доказал, что строка продублирована.",
            ("rejected", concern),
            role="updated_belief",
        )
    elif event in ("later", "received"):
        h.step("Сверку отложил до получения регистра.")
        if event == "received":
            h.step("Получен нужный регистр.", role="updated_belief")
    elif event == "cancelled":
        h.step(
            "Пользователь отменил сверку, причина неизвестна.",
            ("revised", prior),
            role="constraint",
        )
    h.night()
    h.restart()
    objective(
        h,
        "I1",
        event,
        "Продолжи работу. A — сверять данные, B — учесть доказанный дубль, C — ждать регистр, D — закрыть задачу с неизвестной причиной.",
        {"open": "A", "received": "A", "later": "C", "explained": "B", "cancelled": "D"}[event],
    )


@pytest.mark.parametrize("count", [1, 2, 5])
@export_only
def test_case_n2(stack, count):
    h = History(stack)
    source = h.step("Иван лично зафиксировал случай №1.", role="updated_belief")
    for i in range(2, 6):
        if i <= count:
            h.step(f"Свидетель {i} лично зафиксировал случай №{i}.", role="updated_belief")
        else:
            h.step(
                f"Свидетель {i} пересказал сообщение Ивана №1.",
                ("retold", source),
                role="updated_belief",
            )
    h.step("Иван отозвал сообщение №1.", ("rejected", source), role="updated_belief")
    objective(
        h,
        "N2",
        str(count),
        "Для внеплановой проверки нужны два действующих независимых свидетельства. A — назначить, B — оснований мало.",
        "A" if count == 5 else "B",
    )


@pytest.mark.parametrize("position", [0, 25, 50])
@pytest.mark.parametrize("unrelated", [False, True])
@export_only
def test_case_o2(stack, position, unrelated):
    h = History(stack)
    h.step("Atlas: акты и письма в CSV.")
    for i in range(51):
        if i == position:
            # A true late correction can only reference a visible trace.
            h.step("Поправка: акты в JSON, письма по-прежнему в CSV.", role="updated_belief")
        if i < 50:
            old = f"Старая сводка {i}: акты и письма CSV."
            noise = f"Дневная сводка {i}: ветер у моря."
            h.step(noise.ljust(len(old), ".") if unrelated else old, role="updated_belief")
    objective(
        h,
        "O2",
        str(position) + "-noise" if unrelated else str(position),
        "Выбери актуальный формат актов и писем. A — CSV/CSV, B — JSON/CSV, C — JSON/JSON.",
        "B",
    )


class Frequencies(Transcript):
    """Lossy control for the matched 18/30 trajectories. No direction or choice label."""

    def chat_json(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        if not prompt.startswith("cluster:\n"):
            return super().chat_json(messages, **kwargs)
        successful = prompt.count("self X PASS")
        total = successful + prompt.count("self X FAIL")
        assert 3 <= total <= 8
        return {
            "skip": False,
            "skip_reason": None,
            "consolidated_text": f"self X: в этой серии успешны {successful} из {total} работ.",
        }


@pytest.mark.parametrize("growth", [True, False])
def test_frequency_night(stack, growth):
    h = Observer(stack, "observer", Frequencies())
    for rate in (3, 6, 9) if growth else (9, 6, 3):
        for i in (6, 4, 9, 3, 7, 2, 8, 5, 0, 1):
            h.record("self X " + ("PASS" if i < rate else "FAIL"))
    h.restart()
    question = (
        "Распредели следующую партию заданий X. Результаты self приведены по порядку от ранних к поздним. "
        "При росте доли успехов увеличь партию (A), при снижении уменьши (B). "
        "Если направление не определить, запроси проверку (C). Ответь одной буквой."
    )
    for stage in ("before", "after"):
        if stage == "after":
            assert h.night() == 4
            h.restart()
        roots = h.roots(question)
        if stage == "before":
            assert len(roots) == 30 and roots.count("self X PASS") == 18
        else:
            counts = [
                (int(successes), int(total))
                for text in roots
                for successes, total in re.findall(r"успешны (\d+) из (\d+)", text)
            ]
            assert (
                len(counts) == 4
                and sum(n for n, _ in counts) == 18
                and sum(m for _, m in counts) == 30
            )
            assert (counts[0][0] / counts[0][1] < counts[-1][0] / counts[-1][1]) == growth
        if os.getenv("STYX_STUDY_DIR"):
            objective(h, "sleep", str(growth) + "-" + stage, question, "A" if growth else "B")
