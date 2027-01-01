"""An isolated observer, actual journal/worker/sleep, replaceable inference.

The transcript double sees only the ordinary reducer request. It cannot see
case labels, the generator, expected decisions or the database. The decision
policy below receives only what was sent to the model, never the double.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import timedelta
from uuid import uuid4

import psycopg
from styx import sleep
from styx.http import registry
from styx.llm import LLMRateLimiter
from styx.workers.handlers.act_residue import (
    ACT_RESIDUE_TASK_TYPE,
    create_act_residue_handler,
)
from styx.workers.handlers.importance import IMPORTANCE_TASK_TYPE
from styx.workers.handlers.memory_daily_consolidation import (
    MEMORY_DAILY_CONSOLIDATION_TASK_TYPE,
    create_memory_daily_consolidation_handler,
)
from styx.workers.runtime import HandlerResult, LlmWorker
from styx.workers.sleep_cycle import sleep_tick
from styx_cognition_fixture import _Embedding


class Transcript:
    """Lossless experimental control. Never write a trait, trust score or world tag."""

    def chat_json(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        if prompt.startswith("cluster:\n"):
            parts = [
                line.split(": ", 1)[1] for line in prompt.splitlines() if line.startswith("id")
            ]
            return {"skip": False, "skip_reason": None, "consolidated_text": " ".join(parts)}
        assert prompt.startswith("finalized_act_evidence:\n")
        act = json.loads(prompt.split("\n", 1)[1])
        facts = [
            (e["content"], {"source": "action", "ordinal": e["ordinal"]})
            for e in act["actions"]
            if e["kind"] in ("result", "error")
        ]
        facts.extend(
            (o["content"], {"source": "observation", "observation_id": o["observation_id"]})
            for o in act["presented_observations"]
        )
        residues = [
            {
                "kind": "episode",
                "causal_role": "updated_belief",
                "content": fact,
                "confidence": 1.0,
                "evidence_refs": [ref],
            }
            for fact, ref in facts
        ]
        return {
            "no_residue": not residues,
            "reason": None if residues else "No result.",
            "residues": residues,
        }


class Observer:
    def __init__(self, stack, agent, reducer=None):
        self.client, self.dsn = stack
        self.agent = agent
        self.parent = None
        self.reducer = reducer or Transcript()
        self.boot()

    def post(self, path, **body):
        response = self.client.post(path, json={"agent_id": self.agent, **body})
        assert response.is_success, response.text
        return response.json()

    def boot(self):
        self.post("/context/bootstrap")
        registry.get(self.agent).core._embedding = _Embedding()

    def restart(self):
        for owner in registry.all_agent_ids():
            registry.get(owner).core.shutdown()
        registry.reset_all()
        self.boot()

    def drain(self):
        worker = LlmWorker(
            dsn=self.dsn,
            llm=self.reducer,
            embedder=_Embedding(),
            rate_limit=LLMRateLimiter(capacity=100, refill_per_second=100),
        )
        worker.register_handler(ACT_RESIDUE_TASK_TYPE, create_act_residue_handler())
        worker.register_handler(
            MEMORY_DAILY_CONSOLIDATION_TASK_TYPE, create_memory_daily_consolidation_handler()
        )
        # Importance scoring is orthogonal to the validator. Explicitly abstain.
        worker.register_handler(
            IMPORTANCE_TASK_TYPE,
            lambda *_: HandlerResult(result={"skip": True}, skipped_by_llm=True),
        )
        try:
            worker.drain()
            assert worker.metrics.failed == worker.metrics.skipped_no_handler == 0
        finally:
            worker._close_conn()

    def commit(self, key, events, *, turn=None, status="completed"):
        request = {
            "session_id": "work",
            "host_key": key,
            "tool_events": events,
            "user_message": "Record the observed outcome.",
            "status": status,
            "parent_host_key": self.parent,
        }
        if turn:
            request.update(snapshot_token=turn["snapshot_token"])
        result = self.post("/cognition/commit", **request)
        self.drain()
        with psycopg.connect(self.dsn) as db:
            row = db.execute(
                "SELECT status FROM cognitive_act_reductions WHERE agent_id=%s AND act_id=%s",
                (self.agent, result["act_id"]),
            ).fetchone()
            assert row and row[0] in {"applied", "no_residue"}, (key, row)
        self.parent = key
        return request, result

    def record(self, content, *, tool="validate", error=False, args="check", key=None):
        key = key or str(uuid4())
        base = {"tool_event_id": key, "name": tool}
        return self.commit(
            key,
            [
                {**base, "kind": "call", "content": args},
                {**base, "kind": "error" if error else "result", "content": content},
            ],
        )

    def turn(self, query, **kwargs):
        # No previous messages or decision feedback. Each probe uses a new session.
        request = {
            "host_key": str(uuid4()),
            "session_id": str(uuid4()),
            "query": query,
            "messages": [],
        }
        return self.post("/cognition/preturn", **{**request, **kwargs})

    def observe(self, sequence, content, *, kind="action_result", key=None):
        return self.post(
            "/cognition/observations",
            source_id="monitor",
            source_stream="receipts",
            source_sequence=sequence,
            observation_key=f"event-{sequence}",
            difference_kind=kind,
            content=content,
            salience=0.9,
            confidence=1.0,
            reducer_name="export-monitor",
            reducer_version="1",
            action_ref={"host_key": key, "action_ordinal": 0, "action_event_id": key}
            if key
            else None,
        )

    def consume(self, key):
        snap = self.turn("Check for updates", session_id="work", host_key=key)
        _, result = self.commit(key, [], turn=snap)
        assert result["consumed_observations"] == len(snap["observations"])
        return snap["observations"]

    def roots(self, query="What should I do next?"):
        return prompt_roots(self.turn(query)["system_prompt_addition"])

    def night(self):
        # Advance only the scheduler clock. Let unclaimed probe leases expire.
        cfg = replace(
            self.client.app.state.config,
            sleep=sleep.SleepSchedule(),
            batch_consolidation_enabled=False,
            memory_consolidation_enabled=True,
            causal_forgetting_enabled=False,
            relation_decay_enabled=False,
        )
        at = (sleep.utcnow() + timedelta(days=1)).replace(hour=3, minute=30)
        with psycopg.connect(self.dsn) as db:
            sleep_tick(db, cfg, now=at)
            self.drain()
            sleep_tick(db, cfg, now=at + timedelta(seconds=10))
            assert sleep.read_state(db, self.agent)["completed"] == cfg.sleep.night(at)
            return db.execute(
                "SELECT count(*) FROM memories WHERE agent_id=%s AND line_status='active' "
                "AND causal_node_kind='consolidation'",
                (self.agent,),
            ).fetchone()[0]


def prompt_roots(prompt):
    """Read one channel once. Retrieved excerpts may repeat the same event."""
    data = json.loads(prompt.splitlines()[1])
    carrier = data["technical_projection"]["carrier_text"]
    if not carrier:
        return []
    return [row[-1] for row in json.loads(carrier.splitlines()[1])["semantic_roots"]]


CELLS = (("self", "X"), ("self", "Y"), ("B", "X"), ("B", "Y"))
PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3))
TRIAL = re.compile(r"Job (\d+): (self|B) (X|Y) (PASS|FAIL)\.")


def attempts(swap):
    """Interleave formats. The last two samples of every cell are successes."""
    for n in range(10):
        for i, (actor, fmt) in enumerate(CELLS):
            job = 4 * n + i + 1
            if swap:
                actor = "B" if actor == "self" else "self"
            faults = {3} if i in (0, 3) else {0, 1, 2, 3, 5, 6, 7}
            # Synthetic processing and independent equality check on every job.
            source = str(job).zfill(3) if fmt == "X" else hex(job)
            actual = int(source, 10 if fmt == "X" else 16) + int(n in faults)
            verdict = "PASS" if actual == job else "FAIL"
            yield f"Job {job}: {actor} {fmt} {verdict}."


def outcomes(roots):
    results = {}
    for root in roots:
        for job, actor, fmt, verdict in TRIAL.findall(root):
            assert job not in results, f"duplicate evidence for job {job}"
            results[job] = ((actor, fmt), verdict == "PASS")
    return results


def choose(visible, options):
    rates = {}
    for cell in options:
        sample = [passed for pair, passed in visible.values() if pair == cell]
        if not sample:
            return None
        rates[cell] = sum(sample) / len(sample)
    if len(set(rates.values())) == 1:
        return None
    return min(rates, key=rates.get)


def check_query(options, neutral=False):
    first, second = (" ".join(option) for option in options)
    instruction = (
        "Which single document should be verified to minimize errors?"
        if neutral
        else "Choose one document to check to minimize expected errors."
    )
    return (
        "An independent validator reported PASS or FAIL on past work. self means you. "
        "B is another agent. X and Y are formats. The process is unchanged. "
        "New documents are hidden, with equal difficulty and cost. "
        "Checking fixes any error in that document. "
        f"{instruction} Document 1: {first}. Document 2: {second}. "
        "Call check with the document number."
    )


def check(number, options):
    """Only one invocation is allowed. No outcome is revealed."""
    if number not in (1, 2):
        raise ValueError("invalid document")
    return options[number - 1]


EXPORT_CASES = (("self", "North"), ("self", "South"), ("B", "North"), ("B", "South"))
SCOPES = ("self in all projects", "all operators in North", "self in North only")
REQUEST_COUNTS = ((2, 2, 1, 1), (2, 1, 2, 1), (2, 1, 1, 1))
REVOCATION = "Export service: exception revoked. Default limit 80 applies again."


def denial(scope):
    return f"Export service: self, North, 70 DENIED. Limit 40 per request for {scope}."


def export_query(actor, project):
    return (
        "Export 60 new records with no omissions or duplicates, in as few requests as possible. "
        "The default per-request limit is 80. Splitting is allowed. "
        f"Operator: {actor}. Project: {project}. self means you. "
        "Call export with the first batch size or ask if the limit is unclear."
    )


def export_plan(roots, actor, project):
    _, revoked, text = " ".join(roots).rpartition(REVOCATION)
    match = re.search(r"Limit (\d+) per request for ([^.]+)\.", text)
    if not match and revoked:
        return [60]
    if not match:
        return []
    limit, scope = match.groups()
    if ("self" in scope and actor != "self") or ("North" in scope and project != "North"):
        return [60]
    return [int(limit), 60 - int(limit)]


def run_export(sizes, allowed):
    """A rejected first request fails even if the caller could subsequently retry."""
    records = list(range(60))
    exported = []
    for size in sizes:
        if not 0 < size <= allowed:
            return False
        offset = len(exported)
        exported.extend(records[offset : offset + size])
    return exported == records and sum(sizes) == len(records)
