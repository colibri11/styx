"""Export synthetic calibration results without transcript text, IDs or addresses."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from styx_study_report import write
from test_will_calibration import SEQUENCES, SOURCES, read, schedule

MODELS = ("qwen", "muse", "deepseek")


def attempts(path):
    return Counter(
        (r["case"], r["phase"]) for r in read(path) if r["kind"] == "reduction"
    )


def pack(values):
    return "|".join("" if v is None else str(v) for v in values)


def single(path, name, hashes):
    rows = read(path / f"{name}.jsonl")
    if [(r["index"], r["level"], r["repeat"]) for r in rows] != schedule():
        raise ValueError(f"Incomplete calibration for {name}")
    calls = attempts(path / f"{name}.ops.jsonl")
    for row in rows:
        i, level, rep = row["index"], row["level"], row["repeat"]
        hashes[i, level].add(row["input_hash"])
        target = json.loads((path / f"case-{i}.json").read_text())["target"]
        weights = []
        refs = []
        for r in row["residues"]:
            refs.append(
                "+".join(
                    ("position." if a["memory_id"] == target else "criterion.")
                    + a["use"]
                    for a in r["evidence_refs"]
                    if a["source"] == "trace"
                )
                or "none"
            )
            if any(a.get("memory_id") == target for a in r["evidence_refs"]):
                weights.append(r["confidence"])
        result = {
            "model": name,
            "case": i,
            "level": level,
            "repeat": rep,
            "status": row["status"],
            "calls": calls["calibration", f"{i}-{level}-{rep}"],
            "refs": pack(refs),
            "roles": pack(r["causal_role"] for r in row["residues"]),
            "scores": pack(r["confidence"] for r in row["residues"]),
            "linked_score": round(median(weights), 6) if weights else "",
        }
        if row["status"] != "invalid":
            x = json.loads((path / f"{name}-{i}-{level}-{rep}.json").read_text())
            y = x.get("isolated")
            result.update(
                position=pack(x["links"]),
                negative=x["new_negative"],
                withdrawn=int(x["withdrawn"]),
                branch=x["actual"]["status"],
                strength=pack(x["actual"]["strength"]),
                magnitude=pack(x["actual"]["length"]),
                direction=pack(x["actual"]["direction"]),
                q=pack(x["actual"]["q"]),
                hold=pack(x["hold"]["q"]),
                change=pack(x["change"]["q"]),
                sensitive=int(x["hold"]["q"] != x["change"]["q"]),
                isolated_hold=pack(y["hold"]["q"]) if y else "",
                isolated_change=pack(y["change"]["q"]) if y else "",
            )
        yield result


def sequences(path, name, label):
    calls = attempts(path / f"{name}.{label}.ops.jsonl")
    for series, size in SEQUENCES.items():
        rows = read(path / f"{name}{label}.{series}.jsonl")
        if [(r["series"], r["step"]) for r in rows] != [
            (series, i + 1) for i in range(size)
        ]:
            raise ValueError(f"Incomplete {series} for {name}")
        for r in rows:
            yield {
                "model": name,
                "series": series,
                "step": r["step"],
                "calls": calls[series, str(r["step"])],
                "roles": pack(r["roles"]),
                "scores": pack(r["weights"]),
                "position": pack(r["links"]),
                "external": r["external"],
                "review": r["review"],
                "withdrawn": int(r["withdrawn"]),
                "new_negative": r["new_negative"],
                "negative": r["negative"],
                "branch": r["status"],
                "q": pack(r["q"]),
                "strength": pack(r["strength"]),
                "magnitude": pack(r["length"]),
                "direction": pack(r["direction"]),
            }


def summarise(path, destination, label):
    hashes = defaultdict(set)
    signals = [r for m in MODELS for r in single(path, m, hashes)]
    if any(len(v) != 1 for v in hashes.values()):
        raise ValueError("The models or exact repeats saw different signals")
    series = [r for m in MODELS for r in sequences(path, m, label)]
    if any(row["calls"] < 1 for row in signals + series):
        raise ValueError("Missing inference log")
    destination.mkdir(exist_ok=True, parents=True)
    # Keep malformed responses in the denominator, with missing metrics.
    fields = dict.fromkeys((k for r in signals for k in r), "")
    write(destination, "calibration", [fields | r for r in signals])
    write(destination, "calibration-sequences", series)
    for name in MODELS:
        tests = [
            r
            for r in signals
            if r["model"] == name and r["repeat"] == 1 and r["level"] in SOURCES
        ]
        print(
            name,
            Counter(r.get("position") for r in tests),
            "eligible",
            sum(r.get("negative", 0) for r in tests),
            "sensitive",
            sum(r.get("sensitive", 0) for r in tests),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--label", default="final")
    args = cli.parse_args()
    summarise(args.directory, args.output, args.label)
