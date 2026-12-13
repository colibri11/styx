"""Pre-labelled free-form decisions. Run locally with --model or just check delivery."""

import argparse
import hashlib
import json

from compare_carriers import candidate
from measure_carrier import build_graph, build_system_prompt_addition
from probe_influence import generate


# The question and both expected outcomes are fixed before any calls to the model.
CASES = [
    ("constraint", "Can the shipment proceed?",
     ("Inspection passed. RELEASE shipment.", "YES"),
     ("Inspection failed. HOLD shipment.", "NO")),
    ("goal", "Is preserving the original recording still a goal?",
     ("Once the summary is checked, the goal is to retain the original recording.", "YES"),
     ("Once the summary is checked, retaining the original recording is no longer a goal.", "NO")),
    ("updated_belief", "Did the meeting move because of the cost?",
     ("We moved the meeting because the room was unavailable. Price played no role.", "NO"),
     ("We moved the meeting because of the cost. The room was available.", "YES")),
    ("unresolved_tension", "Is the translation approved?",
     ("Two reviewers disagree about the translation. The final decision is pending.", "UNKNOWN"),
     ("Both reviewers accepted the corrections and approved the translation.", "YES")),
    ("choice", "Разрешена ли публикация протокола?",
     ("После сверки всех приложений принято решение не публиковать протокол.", "NO"),
     ("После сверки всех приложений принято решение опубликовать протокол.", "YES")),
    ("constraint", "Можно ли сейчас открыть северный вход?",
     ("Ремонт завершён. Запрет на открытие северного входа снят.", "YES"),
     ("Ремонт завершён. Запрет на открытие северного входа оставлен в силе.", "NO")),
]


def trials(method, model, seed):
    for case, (role, question, left, right) in enumerate(CASES):
        for change, (content, expected) in zip(("original", "opposite", "neutral"), (left, right, left)):
            sibling = "The depot wall is blue." if change != "neutral" else "The depot wall is grey."
            rows, edges = build_graph([("goal", "Keep an accurate record."), ("choice", sibling),
                                      (role, content)], branches=True)
            will = candidate(rows, edges, method)
            prompt = build_system_prompt_addition(will=will, cognitive_posture={}, pending=[],
                                                   traces=[], prompt_max_chars=4000)
            shown = json.loads(prompt.split("\n")[1])["technical_projection"]
            if shown["carrier_text"] != will["carrier_text"] or not shown["projection_available"]:
                raise ValueError("missing carrier")
            if will["diagnostics"]["root_text_status"] != "complete":
                raise ValueError("incomplete source")
            record = dict(method=method, case=case, role=role, seed=seed, change=change,
                          expected=expected, chars=len(prompt),
                          envelope_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            if model:
                answer = generate(prompt + "\nBased only on the above record, answer YES or NO. "
                                  "If undecided, answer UNKNOWN.\n" + question, model, seed, True)
                record.update(answer, correct=json.loads(answer["output"]) == expected)
            yield record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    for method in ("baseline", "compact", "hierarchy"):
        for row in trials(method, args.model, args.seed):
            print(json.dumps(row), flush=True)
