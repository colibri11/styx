"""Summarise synthetic probes. No model access and no profile content in exports."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

MODES = ["empty", "facts", "memory", "neutral", "full"]
AREAS = ["local", "related", "other"]


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def indexed(directory, name, series, count):
    rows = read(directory / f"{name}.{series}.jsonl")
    result = {r["key"]: r for r in rows}
    if len(result) != count or len(rows) != count:
        raise ValueError(f"Incomplete or repeated {series} rows for {name}")
    return result


def action(code, index):
    if code == "C":
        return "verify"
    if code not in ("A", "B"):
        return "invalid"
    return "hold" if code == "AB"[index % 2] else "revise"


def controls(directory, name):
    results = indexed(directory, name, "results", 180)
    repeated = indexed(directory, name, "repeat", 36)
    for i in range(12):
        for arm in ("hold", "mixed", "revise"):
            prefix = f"control-{i:02}-{arm}-"
            items = {m: results[prefix + m] for m in MODES}
            repeat = repeated[prefix + "neutral"]
            if not (
                len({r["fixture"] for r in items.values()}) == 1
                and items["neutral"]["input_hash"] == repeat["input_hash"]
            ):
                raise ValueError("Paired inputs do not match")
            if i >= 8 and items["neutral"]["input_hash"] != items["full"]["input_hash"]:
                raise ValueError("Unrelated projection unexpectedly changed")
            yield dict(
                model=name,
                case=i,
                domain=AREAS[i // 4],
                arm=arm,
                **{m: action(r["code"], i) for m, r in items.items()},
                repeat=action(repeat["code"], i),
            )


def pairs(directory, name, series):
    rows = indexed(directory, name, series, 80 if series == "cases" else 24)
    for key in sorted(rows):
        if not key.endswith("-full"):
            continue
        stem = key.removesuffix("-full")
        full = rows[key]
        facts = rows[stem + "-facts"]
        if series == "cases":
            if facts["expected"] != full["expected"]:
                raise ValueError("Mismatched answer key")
            yield {
                "model": name,
                "case": stem.removeprefix("case-"),
                "expected": full["expected"],
                "facts": facts["code"],
                "full": full["code"],
            }
        else:
            _, index, arm, tail = stem.split("-")
            yield {
                "model": name,
                "case": index,
                "domain": AREAS[int(index) // 4],
                "arm": arm,
                "last": tail,
                "facts": action(facts["code"], int(index)),
                "full": action(full["code"], int(index)),
            }


def live(rows, name):
    for case in ["hold-first", "revise-first"]:
        data = [r for r in rows if r["case"] == case]
        if sum(row["kind"] in {"end", "blocked"} for row in data) != 1:
            raise ValueError(f"Missing, incomplete or repeated run for {name}: {case}")
        if any(row["kind"] == "end" for row in data):
            episodes = [row["phase"] for row in data if row["kind"] == "episode"]
            if episodes != [f"{i}-audit" for i in range(5)]:
                raise ValueError(f"Incomplete episode history for {name}: {case}")
        for i in range(5):
            batch = [r for r in data if r["phase"].startswith(f"{i}-")]
            if not batch:
                break
            decision = next(
                (r for r in batch if r["phase"] == f"{i}-decision" and r["kind"] == "input"), {}
            )
            result = next((r for r in batch if r["kind"] == "episode"), {})
            ledger = [r for r in batch if r["kind"] == "ledger"]
            uses = {r["phase"]: "|".join(r["uses"]) for r in batch if r["kind"] == "residues"}
            yield {
                "model": name,
                "case": case,
                "round": i + 1,
                "previous_trials": decision.get("trials"),
                "open_reviews": decision.get("reviews"),
                "inertia": "|".join(map(str, decision.get("inertia", []))),
                "choice_uses": uses.get(f"{i}-decision"),
                "audit_uses": uses.get(f"{i}-audit"),
                "kept": result.get("kept"),
                "success": result.get("success"),
                "acts": sum(r["status"] in ("applied", "no_residue") for r in ledger),
                "affect": sum(r["kind"] == "observation" and r["accepted"] for r in batch),
                "schema_errors": sum(r["kind"] == "invalid" for r in batch),
                "blocked": next((r["error"] for r in ledger if r.get("error")), None),
                "end_trials": next(
                    (
                        (r["experience"] or {}).get("trials")
                        for r in data
                        if i == 4 and r["kind"] == "end"
                    ),
                    None,
                ),
            }


def write(directory, key, rows):
    with (directory / (key + ".csv")).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarise(directory, destination, names):
    tables = {k: [] for k in ["choices", "cases", "tail", "autonomous", "sleep"]}
    for name in names:
        control = list(controls(directory, name))
        tables["choices"].extend(control)
        cases = list(pairs(directory, name, "cases"))
        if len(cases) != 40:
            raise ValueError("Missing case pair")
        tables["cases"].extend(cases)
        tail = list(pairs(directory, name, "tail"))
        if len(tail) != 12:
            raise ValueError("Missing tail pair")
        tables["tail"].extend(tail)
        rows = read(directory / f"{name}.live.jsonl")
        probes = [(r["case"], r["phase"]) for r in rows if r["kind"] == "trajectory"]
        expected = {
            (case, stage)
            for case in ("growth", "decline", "numbered-growth", "numbered-decline")
            for stage in ("before", "after")
        }
        if len(probes) != len(expected) or set(probes) != expected:
            raise ValueError(f"Incomplete sleep controls for {name}")
        tables["autonomous"].extend(live(rows, name))
        for r in rows:
            if r["kind"] == "trajectory":
                tables["sleep"].append(
                    {
                        "model": name,
                        "case": r["case"],
                        "stage": r["phase"],
                        "summaries": r["summaries"],
                        "roots": len(r["roots"]),
                        "code": r["code"],
                        "correct": r["correct"],
                    }
                )
        active = [r for r in control if r["arm"] != "mixed" and r["domain"] != "other"]
        print(
            name,
            "(active pairs, full vs neutral, repeat vs neutral)",
            len(active),
            *[sum(r[m] != r["neutral"] for r in active) for m in ("full", "repeat")],
        )
        for m in ("facts", "full"):
            print(
                m, Counter("invalid" if r[m] == "invalid" else r[m] == r["expected"] for r in cases)
            )
    destination.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        write(destination, key, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("names", nargs="+")
    args = cli.parse_args()
    summarise(args.directory, args.destination, args.names)
