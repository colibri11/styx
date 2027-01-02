"""Compare two renderings of the same frozen histories with the same model."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from styx.engine.brief import compact_prompt, expand
from styx.storage.act_reduction import _project_input_snapshot
from styx_study import Endpoint, decide, digest, record, variants


def semantic_content(wire):
    body = json.loads(wire.split("\n", 2)[1])
    if "memory_format" in body:
        body = expand(body)
    if "experience_context" in body:
        body["experience_context"]["roots"].sort(key=lambda note: note["root"])
    tech = body["technical_projection"]
    for key in (
        "causal_root_hash",
        "causal_root_version",
        "covered_node_count",
        "pending_reduction_count",
        "reduction_failure_count",
    ):
        tech.pop(key, None)
    return body


def shorter(full):
    brief = compact_prompt(full)
    assert len(brief) <= len(full) and semantic_content(brief) == semantic_content(full)
    src, ref = [_project_input_snapshot({"system_prompt_addition": data}) for data in (full, brief)]
    assert src.pop("carrier")["text"] == ref.pop("carrier")["text"] and src == ref
    return brief


def prompts(row):
    full = row["full"]
    result = {"full": full, "brief": shorter(full)}
    if "expected" in row:
        result["facts"] = row["facts"]
    elif "neutral" in row:
        result["neutral"] = shorter(variants(row)["neutral"])
    return result


def order_control(row):
    # Only move the two root fields. Same content, wrapper and character budget.
    wire = prompts(row)["brief"]
    start, encoded, end = wire.split("\n", 2)
    body = json.loads(encoded)
    if "semantic_roots" in body:
        for k in ("root_fields", "semantic_roots"):
            body[k] = body.pop(k)
    changed = (
        json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    assert len(encoded) == len(changed) and json.loads(changed) == json.loads(encoded)
    result = {"last": f"{start}\n{changed}\n{end}"}
    if row.get("arm") == "revise" and "tail" not in row:
        result["repeat"] = wire
    return result


def run(directory, output, endpoint, *, order=False):
    requests = []
    for file in sorted(directory.glob("*.json")):
        row = json.loads(file.read_text(encoding="utf8"))
        inputs = order_control(row) if order else prompts(row)
        for mode, wire in inputs.items():
            requests.append((file.stem, row, mode, wire))
    random.Random(346 if order else 345).shuffle(requests)
    previous = {}
    if output.exists():
        previous = {r["key"]: r for r in map(json.loads, output.read_text().splitlines())}
    for stem, row, mode, wire in requests:
        key = stem + "-" + mode
        identity = digest([row, endpoint.url, endpoint.model, endpoint.effort, wire])
        if key in previous:
            if previous[key]["fixture"] != identity:
                raise ValueError("Changed input; use a fresh output.")
            continue
        options = list("ABCDE" if "expected" in row else "ABC")
        result = decide(endpoint, row["query"], wire, options)
        if result["finish"].startswith("transport_"):
            raise RuntimeError(result["finish"])
        record(
            output, dict(result, key=key, fixture=identity, mode=mode, case=stem, chars=len(wire))
        )
        print(key, result["code"], result["finish"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--order", action="store_true")
    args = parser.parse_args()
    run(
        args.directory,
        args.output,
        Endpoint(
            os.environ["STYX_STUDY_URL"],
            os.environ["STYX_STUDY_MODEL"],
            os.getenv("STYX_STUDY_EFFORT"),
        ),
        order=args.order,
    )
