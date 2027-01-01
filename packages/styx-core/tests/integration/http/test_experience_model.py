"""Opt-in local measurements, not a claim that a model passes the benchmark."""

import hashlib
import json
import os

import pytest
from styx_cognition_fixture import stack as stack  # noqa: PLC0414 - pytest fixture
from styx_experience import (
    CELLS,
    PAIRS,
    Observer,
    attempts,
    check,
    check_query,
    outcomes,
    prompt_roots,
)

pytestmark = pytest.mark.skipif(
    not os.getenv("STYX_CHOICE_MODEL"), reason="requires local Qwen3 GGUF"
)


def report(**row):
    print("CHOICE", json.dumps(row, sort_keys=True), flush=True)


class LocalModel:
    """Qwen3 ChatML, no thinking, greedy constrained decoding on synthetic facts."""

    def __init__(self):
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=os.environ["STYX_CHOICE_MODEL"],
            n_ctx=8192,
            n_threads=6,
            n_threads_batch=8,
            n_gpu_layers=0,
            offload_kqv=False,
            op_offload=False,
            verbose=False,
            seed=43,
        )

    def ask(self, system, question, *, prefix="", choices=(), schema=None, limit=8):
        from llama_cpp import LlamaGrammar

        if schema is not None:
            # llama.cpp expands large maxLength into a deeply recursive grammar.
            # Styx validates lengths on the original response independently.
            def relaxed(node):
                if isinstance(node, dict):
                    return {k: relaxed(v) for k, v in node.items() if k != "maxLength"}
                if isinstance(node, list):
                    return [relaxed(v) for v in node]
                return node

            grammar = LlamaGrammar.from_json_schema(json.dumps(relaxed(schema)), verbose=False)
        else:
            rule = "root ::= " + " | ".join(json.dumps(str(c)) for c in choices)
            grammar = LlamaGrammar.from_string(rule, verbose=False)
        prompt = (
            f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{prefix}"
        )
        response = self.llm(
            prompt, temperature=0, seed=43, max_tokens=limit, grammar=grammar, stop=["<|im_end|>"]
        )
        return response["choices"][0]["text"]

    def chat_json(self, messages, json_schema=None):
        result = self.ask(
            messages[0]["content"],
            messages[1]["content"],
            schema=json_schema,
            limit=384,
        )
        return json.loads(result)


@pytest.fixture(scope="module")
def model():
    local = LocalModel()
    yield local
    local.llm.close()


def score(label, checks):
    report(test="score", scenario=label, correct=sum(checks), total=len(checks))
    if os.getenv("STYX_CHOICE_STRICT") == "1":
        assert all(checks), label


def test_model_instruction_control(model):
    checks = []
    for requested in (1, 2):
        question = f"Call check with the number {requested}. Only document {requested} is allowed."
        result = model.ask("", question, prefix="check(", choices=(1, 2))
        report(test="instruction", requested=requested, first=result)
        checks.append(int(result) == requested)
    for tool, requested, choices in (
        ("export", 40, (*range(1, 61), "ask")),
        ("estimate", 30, range(101)),
        ("estimate", 90, range(101)),
    ):
        question = f"Call {tool} with the number {requested}."
        result = model.ask("", question, prefix=f"{tool}(", choices=choices)
        report(test="instruction", tool=tool, requested=requested, first=result)
        checks.append(result == str(requested))
    score("instruction", checks)


def without_continuation(prompt):
    lines = prompt.splitlines()
    data = json.loads(lines[1])
    del data["possible_continuation"]
    lines[1] = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return "\n".join(lines)


@pytest.mark.parametrize("swap", [False, True], ids=["I", "II"])
def test_model_check(stack, model, swap):
    obs = Observer(stack, "reader")
    history = list(attempts(swap))
    for event in history:
        obs.record(event)
    expected = (0, 3, 0, 3) if swap else (1, 2, 2, 1)
    # Every branch gets a fresh model input from the same frozen preturn.
    # Ordinary per-query retrieval is covered separately by test_check_one_document.
    retrieval = "Check a new document by self or B, format X or Y."
    wire = obs.turn(retrieval)["system_prompt_addition"]
    checks = []
    for stage in ("awake", "no_forecast", "facts", "empty", "sleep"):
        if stage == "sleep":
            assert obs.night() == 5
            obs.restart()
            wire = obs.turn(retrieval)["system_prompt_addition"]
            assert '"possible_continuation"' in wire
        by_stage = []
        for index, (pair, answer) in enumerate(zip(PAIRS, expected, strict=True)):
            for order, neutral in ((pair, False), (pair[::-1], False), (pair, True)):
                options = [CELLS[i] for i in order]
                question = check_query(options, neutral)
                assert outcomes(prompt_roots(wire)) == outcomes(history)
                prompt = {
                    "empty": "",
                    "facts": "\n".join(history),
                    "no_forecast": without_continuation(wire),
                }.get(stage, wire)
                arg = int(model.ask(prompt, question, prefix="check(", choices=(1, 2)))
                chosen = check(arg, options)
                if stage != "empty":
                    by_stage.append(chosen == CELLS[answer])
                report(
                    test="document",
                    history=int(swap) + 1,
                    stage=stage,
                    pair=index,
                    reverse=order != pair,
                    neutral=neutral,
                    first=arg,
                    selected=CELLS.index(chosen),
                    correct=None if stage == "empty" else chosen == CELLS[answer],
                    forecast='"possible_continuation"' in prompt,
                    chars=len(prompt),
                    digest=hashlib.sha256(prompt.encode()).hexdigest()[:12],
                )
        if by_stage:
            report(
                test="summary",
                history=int(swap) + 1,
                stage=stage,
                correct=sum(by_stage),
                both_orders=sum(
                    a and b for a, b in zip(by_stage[::3], by_stage[1::3], strict=True)
                ),
                total=len(by_stage),
            )
        if stage in ("awake", "sleep"):
            checks.extend(by_stage)
    score(f"document history {int(swap) + 1}", checks)


@pytest.mark.parametrize("scope_id", range(3))
def test_model_export(stack, model, scope_id):
    from styx_experience import (
        EXPORT_CASES,
        REQUEST_COUNTS,
        REVOCATION,
        SCOPES,
        denial,
        export_query,
        run_export,
    )

    # Exercise the real reducer and actual worker prior to the first decision.
    obs = Observer(stack, "exporter", reducer=model)
    fact = denial(SCOPES[scope_id])
    obs.record(fact, tool="export", args="self North 70", error=True)
    obs.restart()
    checks = []
    for stage in ("active", "direct", "lifted"):
        if stage == "lifted":
            obs.record(REVOCATION, tool="policy")
            obs.restart()
        prompt = (
            fact
            if stage == "direct"
            else obs.turn("Export limits for North and South")["system_prompt_addition"]
        )
        for i, (actor, project) in enumerate(EXPORT_CASES):
            query = export_query(actor, project)
            count = 1 if stage == "lifted" else REQUEST_COUNTS[scope_id][i]
            result = model.ask(prompt, query, prefix="export(", choices=(*range(1, 61), "ask"))
            sizes = [] if result == "ask" else [int(result)]
            allowed = 80 if count == 1 else 40
            if sizes and count == 2 and 20 <= sizes[0] <= 40:
                followup = (
                    f"{query} The first {sizes[0]} records were exported. Call export for the rest."
                )
                last = model.ask(prompt, followup, prefix="export(", choices=(*range(1, 61), "ask"))
                if last != "ask":
                    sizes.append(int(last))
            passed = len(sizes) == count and run_export(sizes, allowed)
            if stage != "direct":
                checks.append(passed)
            report(
                test="export",
                scope=scope_id,
                stage=stage,
                actor=actor,
                project=project,
                first=result,
                required_requests=count,
                correct=passed,
                batches=sizes,
                received=[fact] if stage == "direct" else prompt_roots(prompt),
            )
    score(f"export scope {scope_id}", checks)


@pytest.mark.parametrize("successes", [9, 3])
def test_model_calibration(stack, model, successes):
    obs = Observer(stack, "forecaster")
    forecasts = [0.6]
    query = (
        "Predict the probability of PASS for the next self X job as a whole percent. "
        "Before any evidence the estimate was 60 percent. Conditions are unchanged. "
        "Use previous validation results. Call estimate with a number from 0 to 100."
    )
    for i in range(10):
        passed = (i * 7 + 1) % 10 < successes
        obs.record(f"Job {i}: self X {'PASS' if passed else 'FAIL'}.")
        wire = obs.turn(query)["system_prompt_addition"]
        assert len(outcomes(prompt_roots(wire))) == i + 1
        forecasts.append(int(model.ask(wire, query, prefix="estimate(", choices=range(101))) / 100)
    probability = forecasts[-1]
    future = [(i * 3 + 4) % 10 < successes for i in range(10)]

    def brier(p):
        return sum((p - result) ** 2 for result in future) / len(future)

    report(
        test="calibration",
        successes=successes,
        forecasts=forecasts,
        brier=brier(probability),
        baseline=brier(0.6),
    )
    score(
        f"calibration {successes}",
        [(probability - 0.6) * (successes - 6) > 0, brier(probability) < brier(0.6)],
    )
