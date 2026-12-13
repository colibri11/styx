"""Synthetic paired probes of carrier text and the core prompt, without a model or DB."""

import argparse
import json
from math import ceil
from statistics import median
from time import perf_counter
from uuid import UUID

from styx.engine.causal_carrier import build_causal_carrier
from styx.engine.causal_graph import causal_edge_hash, causal_node_hash
from styx.storage.cognition import build_system_prompt_addition


PAIRS = {
    "decision": ("принято", "отменено"),
    "restriction": ("ограничение действует", "ограничение снято"),
    "reason": ("причина — срок", "причина — цена"),
    "conflict": ("противоречие разрешено", "противоречие остаётся"),
    "unknown": ("исход неизвестен", "исход подтверждён"),
    "english": ("approved", "not approved"),
}


def graph(size, scenario, variant, branches, prefix, *, background=None):
    records = []
    for index in range(size):
        outcome = PAIRS[scenario][(index % 2) ^ (variant and index == size - 1)]
        label = (f"Considering alternative {index + 1}, decision" if scenario == "english"
                 else f"При выборе варианта {index + 1} решение")
        content = f"{outcome} {label}" if prefix else f"{label} {outcome}"
        records.append(("choice", background if background and not index else content))
    return build_graph(records, branches)


def build_graph(records, branches):
    rows, edges = [], []
    size = len(records)
    for index, (role, content) in enumerate(records):
        parent = (index - 1) // 2 if branches else index - 1
        source = rows[parent] if index else None
        digest = causal_node_hash(
            node_kind="act_residue", content=content, causal_role=role,
            predecessor_hashes=[source["causal_node_hash"]] if source else [],
        )
        mid = str(UUID(int=index + 1))
        rows.append(dict(
            id=mid, seq=index + 1, content=content, cognitive_act_id=str(UUID(int=size + index + 1)),
            line_provenance="validated_act_residue", line_status="active",
            causal_node_kind="act_residue", causal_node_hash=digest,
            residue_ordinal=0, residue_causal_role=role, created_at="2026-09-01T00:00:00Z",
        ))
        if source:
            previous = source["causal_node_hash"]
            edges.append(dict(
                source_memory_id=source["id"], target_memory_id=mid, transform="incorporated",
                source_node_hash=previous, target_node_hash=digest,
                edge_hash=causal_edge_hash(source_hash=previous, target_hash=digest,
                                           relation="incorporated"),
            ))
    return rows, edges


def measure(size, scenario, branches, prefix, repeats):
    variants, timings = [], []
    for variant in (False, True):
        rows, edges = graph(size, scenario, variant, branches, prefix)
        for _ in range(repeats):
            start = perf_counter()
            carrier = build_causal_carrier(rows, edges=edges)
            timings.append((perf_counter() - start) * 1000)
        variants.append((carrier, rows[-1]))
    timings.sort()
    first = variants[0][0]
    for budget in (4000, 10000, 16000):
        for mode in ("none", "carrier", "retrieved", "both"):
            prompts = []
            for carrier, target in variants:
                traces = []
                if mode in ("retrieved", "both"):
                    # Isolate delivery given a perfect retrieval of the changed trace.
                    traces.append(dict(memory_id=target["id"], kind="decision", role="summary",
                                       content=target["content"], score=1.0))
                prompts.append(build_system_prompt_addition(
                    will=carrier if mode in ("carrier", "both") else {},
                    cognitive_posture={}, pending=[], traces=traces, prompt_max_chars=budget,
                ))
            yield dict(
                size=size, scenario=scenario, branches=branches, prefix=prefix, budget=budget,
                mode=mode, covered=first["covered_node_count"], roots=first["root_count"],
                status=first["projection_status"], text_status=first["diagnostics"]["root_text_status"],
                carrier_chars=len(first["carrier_text"]), prompt_chars=max(map(len, prompts)),
                distinct_prompt=prompts[0] != prompts[1],
                full_target_delivered=all(t["content"] in p for (_, t), p in zip(variants, prompts)),
                build_ms_p50=round(median(timings), 3),
                build_ms_p95=round(timings[ceil(len(timings) * .95) - 1], 3),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for n in (50, 100, 150, 200, 250, 300, 400):
        for case in PAIRS:
            for tree in (False, True):
                for front in (False, True):
                    for result in measure(n, case, tree, front, args.repeats):
                        print(json.dumps(result))
