"""Validate and export the synthetic comparison. No network access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from styx_memory_pairs import order_control, prompts
from styx_study_report import action, indexed, read, write


def comparison(directory, fixtures, model, previous=None):
    data = indexed(directory, model, "pairs", 264)
    order = indexed(directory, model, "order", 100)
    old = {}
    if previous:
        for suffix, n in (("results", 180), ("cases", 80), ("tail", 24)):
            old.update(indexed(previous, model, suffix, n))
    files = sorted(fixtures.glob("*.json"))
    if len(files) != 88:
        raise ValueError("Expected all 88 frozen histories")
    for file in files:
        record = json.loads(file.read_text(encoding="utf8"))
        case = file.stem
        items = {mode: data.pop(case + "-" + mode) for mode in prompts(record)}
        items.update({mode: order.pop(case + "-" + mode) for mode in order_control(record)})
        full = items["full"]
        brief = items["brief"]
        if not all(
            r["case"] == case
            and r["mode"] == k
            and r["model"] == full["model"]
            and r["tokens_in"]
            and r["tokens_in"] > 0
            and not r["finish"].startswith("transport_")
            for k, r in items.items()
        ):
            raise ValueError(f"Incomplete or mixed inputs for {case}")
        if brief["chars"] != items["last"]["chars"] or (
            "repeat" in items and items["repeat"]["input_hash"] != brief["input_hash"]
        ):
            raise ValueError("Mismatched order control")
        if previous and old[full["key"]]["input_hash"] != full["input_hash"]:
            raise ValueError("This is not a repeat of the original request")

        def code(row, record=record):
            return row["code"] if "expected" in record else action(row["code"], record["index"])

        yield {
            "model": model,
            "case": case,
            "expected": record.get("expected"),
            "prior_full": code(old[full["key"]]) if previous else None,
            "facts": code(items["facts"]) if "facts" in items else None,
            "full": code(full),
            "brief": code(brief),
            "last": code(items["last"]),
            "repeat": code(items["repeat"]) if "repeat" in items else None,
            "last_tokens": items["last"]["tokens_in"],
            "brief_neutral": code(items["neutral"]) if "neutral" in items else None,
            "full_tokens": full["tokens_in"],
            "brief_tokens": brief["tokens_in"],
            "full_chars": full["chars"],
            "brief_chars": brief["chars"],
            "retries": sum(bool(r.get("retry_after")) for r in items.values()),
        }
    if data or order:
        raise ValueError("Unexpected comparisons")


def observations(directory, model):
    rows = read(directory / f"{model}.checks.jsonl")
    for case in ("hold-first", "revise-first"):
        episode = [r for r in rows if r["case"] == case]
        if sum(r["kind"] == "end" for r in episode) != 1 or any(
            r["kind"] == "blocked" for r in episode
        ):
            raise ValueError(f"Incomplete or repeated run: {model}/{case}")
        for i in range(5):
            attempt = [r for r in episode if r["phase"].startswith(f"{i}-")]

            def single(kind, attempt=attempt):
                (row,) = [r for r in attempt if r["kind"] == kind]
                return row

            audit = single("paired")
            outcome = single("episode")
            if (
                sum(
                    r["kind"] == "ledger" and r["status"] in {"applied", "no_residue"}
                    for r in attempt
                )
                != 4
            ):
                raise ValueError("Unfinished act")
            (decision,) = [
                r for r in attempt if r["kind"] == "input" and r["phase"].endswith("-decision")
            ]
            expected = "hold" if outcome["kept"] == outcome["success"] else "revise"
            if (expected == "hold") != ((case == "hold-first") == (i < 2)):
                raise ValueError("Unexpected change in assessment schedule")
            yield {
                "model": model,
                "case": case,
                "round": i + 1,
                "kept": outcome["kept"],
                "success": outcome["success"],
                "expected": expected,
                **{
                    k: audit[k]
                    for k in (
                        "choices",
                        "recognized",
                        "matched",
                        "receipts",
                        "direct_link",
                        "other_links",
                        "affirmed",
                        "revised",
                        "link_before",
                        "link_after",
                        "original",
                        "assessed",
                        "trials_before",
                        "trials_after",
                    )
                },
                "inertia": "|".join(map(str, decision["inertia"])),
                "invalid": sum(r["kind"] == "invalid" for r in attempt),
            }


def summarise(directory, fixtures, destination, models, previous=None):
    choices = []
    trials = []
    for model in models:
        comparisons = list(comparison(directory, fixtures, model, previous))
        cases = [r for r in comparisons if r["expected"]]
        if len(cases) != 40:
            raise ValueError("Missing criterion")
        print(
            model,
            "correct",
            [
                (mode, sum(r[mode] == r["expected"] for r in cases))
                for mode in ("facts", "full", "brief", "last")
            ],
        )
        print(
            model,
            "input tokens",
            [
                (mode, sum(r[mode + "_tokens"] for r in comparisons))
                for mode in ("full", "brief", "last")
            ],
        )
        choices.extend(comparisons)
        checks = list(observations(directory, model))
        for mode in ("link_before", "link_after"):
            print(
                model,
                mode,
                "correct",
                sum(r[mode] == ("confirmed" if r["success"] else "rejected") for r in checks),
                "absent",
                sum(r[mode] == "absent" for r in checks),
            )
        for mode in ("original", "assessed"):
            print(
                model,
                mode,
                "correct",
                sum(r[mode] == r["expected"] for r in checks),
                "absent",
                sum(r[mode] == "absent" for r in checks),
            )
        trials.extend(checks)
    destination.mkdir(exist_ok=True, parents=True)
    write(destination, "memory", choices)
    write(destination, "checks", trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("models", nargs="+")
    parser.add_argument(
        "--previous", type=Path, help="optional raw pilot results for the same frozen fixtures"
    )
    args = parser.parse_args()
    summarise(args.directory, args.fixtures, args.destination, args.models, args.previous)
