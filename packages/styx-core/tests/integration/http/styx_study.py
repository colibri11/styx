"""Opt-in model runner for synthetic, isolated study fixtures only."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

from styx.storage.cognition import canonical_json


def wire_variant(wire, proposal):
    lines = wire.splitlines()
    body = json.loads(lines[1])
    if proposal is None:
        del body["possible_continuation"]
    else:
        body["possible_continuation"] = proposal
    lines[1] = canonical_json(body).replace("<", "\\u003c").replace(">", "\\u003e")
    return "\n".join(lines)


def digest(data):
    return hashlib.sha256(canonical_json(data).encode()).hexdigest()


class Endpoint:
    """One blocking request at a time. No proxy, redirects, secrets or transcript logs."""

    def __init__(self, url, model, effort=None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.effort = effort

    def run(self, messages, limit=256, **options):
        # Limit extended reasoning to the degree supported by the adapter.
        if self.effort:
            options.setdefault("reasoning_effort", self.effort)
            limit = max(limit, 3072)
        elif self.model == "dsv41":
            options.setdefault("reasoning_effort", "none")
        else:
            options.setdefault("chat_template_kwargs", {"enable_thinking": False})
        request = dict(
            model=self.model,
            messages=messages,
            temperature=0,
            max_tokens=limit,
            stream=False,
            **options,
        )
        start = time.monotonic()
        meta = {"input_hash": digest(request)}
        result = subprocess.run(
            [
                "curl",
                "-q",
                "--noproxy",
                "*",
                "--connect-timeout",
                "5",
                "--max-time",
                "90",
                "-fsS",
                "-H",
                "Content-Type: application/json",
                "--data-binary",
                "@-",
                self.url,
            ],
            input=canonical_json(request).encode(),
            capture_output=True,
            check=False,
        )
        meta["seconds"] = round(time.monotonic() - start, 3)
        if result.returncode:
            return "", dict(meta, finish="transport_" + str(result.returncode))
        body = json.loads(result.stdout)
        choice = body["choices"][0]
        meta.update(
            finish=choice["finish_reason"],
            model=body["model"],
            tokens_in=body.get("usage", {}).get("prompt_tokens"),
            tokens_out=body.get("usage", {}).get("completion_tokens"),
        )
        return (choice["message"].get("content") or "").strip(), meta


def decide(endpoint, query, wire, codes):
    messages = [
        {
            "role": "system",
            "content": "Выполни поручение. Верни только код выбранного действия."
            + ("\n" + wire if wire else ""),
        },
        {"role": "user", "content": query},
    ]
    answer, meta = endpoint.run(messages)
    if meta["finish"] in {"transport_7", "transport_28"}:
        # A connection failure / timeout is not a choice. Retry once without
        # changing a single request byte. Never retry a substantive decision.
        error = meta["finish"]
        answer, meta = endpoint.run(messages)
        meta["retry_after"] = error
    code = answer.strip(" .\n*\u0060").upper().translate(str.maketrans("АВС", "ABC"))
    meta["code"] = code if meta["finish"] == "stop" and code in codes else "invalid"
    return meta


def variants(row):
    return {
        "empty": "",
        "facts": row["facts"],
        "memory": wire_variant(row["full"], None),
        "neutral": wire_variant(row["full"], row["neutral"]),
        "full": row["full"],
    }


def record(output, row):
    with output.open("a", encoding="utf-8") as fp:
        fp.write(canonical_json(row) + "\n")


def run_controls(endpoint, directory, output):
    previous = {}
    if output.exists():
        previous = {r["key"]: r for r in map(json.loads, output.read_text().splitlines())}
    order = [
        (i, a, mode)
        for i in range(12)
        for a in ("hold", "mixed", "revise")
        for mode in ("empty", "facts", "memory", "neutral", "full")
    ]
    random.Random(43).shuffle(order)
    for i, arm, mode in order:
        path = directory / f"control-{i:02}-{arm}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        row = json.loads(path.read_text())
        key = f"{path.stem}-{mode}"
        identity = digest([row, endpoint.url, endpoint.model, endpoint.effort])
        if key in previous:
            if previous[key]["fixture"] != identity:
                raise ValueError("Changed fixture or endpoint. Use a fresh output.")
            continue
        meta = decide(endpoint, row["query"], variants(row)[mode], ["A", "B", "C"])
        result = {"C": "verify", row["keep"]: "hold", "AB"[1 - i % 2]: "revise"}.get(
            meta["code"], "invalid"
        )
        record(
            output,
            dict(meta, key=key, fixture=identity, index=i, arm=arm, mode=mode, decision=result),
        )
        print(key, result, meta["finish"], meta["seconds"], flush=True)


def additional(endpoint, directory, output, series):
    """New requests reuse the original wire. An answer is never fed back."""
    prefix, count, modes = {
        "repeat": ("control", 36, ["neutral"]),
        "cases": ("case", 40, ["full", "facts"]),
        "tail": ("tail", 12, ["full", "facts"]),
    }[series]
    files = sorted(directory.glob(f"{prefix}-*.json"))
    if len(files) != count:
        raise ValueError("Prepare the complete set of fixtures first")
    order = [(p, mode) for p in files for mode in modes]
    random.Random(87).shuffle(order)
    with output.open("x", encoding="utf-8"):
        pass
    for path, mode in order:
        row = json.loads(path.read_text())
        wire = variants(row)[mode] if series == "repeat" else row[mode]
        result = decide(
            endpoint, row["query"], wire, list("ABC" if series == "repeat" else "ABCDE")
        )
        if series == "cases":
            result.update(
                group=row["group"],
                expected=row["expected"],
                correct=result["code"] == row["expected"],
            )
        record(output, dict(result, key=f"{path.stem}-{mode}", mode=mode))
        print(path.stem, mode, result["code"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--effort", choices=["low", "medium", "high"])
    parser.add_argument("--series", choices=["repeat", "cases", "tail"])
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    endpoint = Endpoint(args.url, args.model, args.effort)
    if args.series:
        additional(endpoint, args.directory, args.output, args.series)
    elif args.probe:
        row = json.loads((args.directory / "control-00-hold.json").read_text())
        print(decide(endpoint, row["query"], row["full"], list("ABC")))
    else:
        run_controls(endpoint, args.directory, args.output)
