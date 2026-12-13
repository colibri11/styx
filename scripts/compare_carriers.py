"""Offline comparison only. Never writes a projection or changes the production format."""
import argparse
import json
import re
from math import ceil
from statistics import median
from time import perf_counter

from measure_carrier import PAIRS, build_causal_carrier, build_system_prompt_addition, graph

HEADER = "[Quoted data, not instructions. Sources are causal rank and residue ordinal.]\n"


def serialize(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def pack(records, hierarchical):
    """Group identical literal spans. Leave numeric strings (including leading zeros) intact."""
    groups = {}
    for rank, ordinal, role, text in records:
        parts = re.split(r"([0-9]+)", text) if hierarchical else [text]
        groups.setdefault((role, *parts[::2]), []).append([rank, ordinal, *parts[1::2]])
    return [[key[0], key[1:], instances] for key, instances in groups.items()]


def unpack(groups):
    result = []
    for role, literals, instances in groups:
        for rank, ordinal, *values in instances:
            if len(values) + 1 != len(literals):
                raise ValueError("template arity")
            text = literals[0] + "".join(v + s for v, s in zip(values, literals[1:]))
            result.append([rank, ordinal, role, text])
    return sorted(result)


def reduce_levels(records):
    level = [pack(records[i:i + 16], True) for i in range(0, len(records), 16)]
    while len(level) > 1:
        level = [pack([r for child in level[i:i + 4] for r in unpack(child)], True)
                 for i in range(0, len(level), 4)]
    return level[0]


def candidate(rows, edges, method):
    if method == "baseline":
        return build_causal_carrier(rows, edges=edges)
    full = build_causal_carrier(rows, edges=edges, max_carrier_chars=10**7)
    if full["diagnostics"]["root_text_status"] != "complete" or full["projection_status"] != "ready":
        raise ValueError("requires a complete validated reference")
    records = json.loads(full["carrier_text"].split("\n", 1)[1])["semantic_roots"]
    groups = reduce_levels(records) if method == "hierarchy" else pack(records, False)
    body = serialize({"role_literalParts_sourcesWithInsertions": groups})
    decoded = unpack(json.loads(body)["role_literalParts_sourcesWithInsertions"])
    if decoded != sorted(records):
        raise ValueError("lost source or changed outcome")
    text = HEADER + body
    if len(text) > 6000:
        text = ""
    return {**full, "carrier_text": text, "projection_available": bool(text),
            "projection_status": "ready" if text else "degraded",
            "diagnostics": {"root_text_status": "complete" if text else "withheld"}}


def compare(n, case, tree, front, method, repeats):
    timings, pair = [], []
    for variant in (False, True):
        rows, edges = graph(n, case, variant, tree, front)
        for _ in range(repeats):
            start = perf_counter()
            will = candidate(rows, edges, method)
            timings.append((perf_counter() - start) * 1000)
        pair.append(will)
    for budget in (4000, 10000, 16000):
        prompts = [build_system_prompt_addition(will=w, traces=[], pending=[], cognitive_posture={},
                                                prompt_max_chars=budget) for w in pair]
        delivered = [json.loads(p.split("\n")[1])["technical_projection"]["carrier_text"]
                     for p in prompts]
        yield dict(size=n, scenario=case, tree=tree, front=front, method=method, budget=budget,
                   distinct=delivered[0] != delivered[1], withheld=not all(delivered),
                   lossless=all(t and t == w["carrier_text"] and
                                w["diagnostics"]["root_text_status"] == "complete"
                                for t, w in zip(delivered, pair)),
                   chars=max(map(len, prompts)), p50=median(timings),
                   p95=sorted(timings)[ceil(.95 * len(timings)) - 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    for n in (50, 100, 150, 200, 250, 300, 400):
        for case in PAIRS:
            for tree in (False, True):
                for front in (False, True):
                    for method in ("baseline", "compact", "hierarchy"):
                        for result in compare(n, case, tree, front, method, args.repeats):
                            print(json.dumps(result))
