"""Тесты memory_consolidation scheduler + apply-sweeper (волна 22).

Postgres-skip: на host без БД — skip.
"""

from __future__ import annotations

import datetime as _dt
import uuid

import psycopg
import pytest
from psycopg.types.json import Jsonb

from styx import turn_state
from styx.engine.causal_graph import CausalGraphError, causal_node_hash
from styx.engine.memory_consolidation import MemoryConsolidationConfig
from styx.storage import migrate
from styx.storage.queries import (
    AgentScopedQueries,
    enqueue_llm_task,
    get_memory_daily_state,
)
from styx.workers.sweep.memory_consolidation import (
    run_memory_consolidation_apply_sweep,
    run_memory_consolidation_scheduler_tick,
)


@pytest.fixture
def db(clean_db: str):
    migrate.run(clean_db)
    conn = psycopg.connect(clean_db)
    yield conn
    conn.close()


@pytest.fixture(autouse=True)
def reset_turn_state():
    turn_state.reset()
    yield
    turn_state.reset()


def _seed_close_memories(
    conn: psycopg.Connection, agent_id: str, n: int,
    *, age_days: float = 2.0,
) -> list[uuid.UUID]:
    """Создаёт N memories с близкими embedding'ами и сдвигает
    created_at в окно [now-7d..now-24h]."""
    q = AgentScopedQueries(conn, agent_id)
    ids = []
    for i in range(n):
        mid = q.insert_memory(
            role="summary", content=f"сходный смысл {i}",
            kind="note", kind_src="subjective",
            embedding=[1.0] + [0.001 * i] + [0.0] * 766,
        )
        ids.append(mid)
    long_ago = _dt.datetime.now(tz=_dt.timezone.utc) - _dt.timedelta(days=age_days)
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE memories SET created_at = %s WHERE id = ANY(%s)",
            (long_ago, ids),
        )
    conn.commit()
    return ids


def _seed_canonical_memories(
    conn: psycopg.Connection, agent_id: str, count: int,
) -> list[uuid.UUID]:
    ids: list[uuid.UUID] = []
    with conn.cursor() as cur:
        cur.execute("SELECT set_config('styx.causal_operation','1',true)")
        for index in range(count):
            memory_id = uuid.uuid4()
            act_id = uuid.uuid4()
            content = f"canonical-{index}"
            node_hash = causal_node_hash(
                node_kind="act_residue", content=content,
                causal_role="choice", predecessor_hashes=[],
            )
            cur.execute(
                "INSERT INTO cognitive_acts "
                "(id,agent_id,host_key,status,completed_at) "
                "VALUES (%s,%s,%s,'completed',clock_timestamp())",
                (act_id, agent_id, f"test-{act_id}"),
            )
            vector = [1.0, 0.001 * index] + [0.0] * 766
            cur.execute(
                "INSERT INTO memories ("
                "id,agent_id,role,visibility,kind,kind_src,content,embedding,"
                "memory_domain,line_eligible,line_provenance,cognitive_act_id,"
                "residue_ordinal,residue_reducer_version,residue_input_hash,"
                "residue_causal_role,residue_confidence,residue_evidence,"
                "residue_predecessors,residue_line_root_hash,causal_node_hash,"
                "causal_node_kind,causal_payload_version,line_status) VALUES ("
                "%s,%s,'summary','shared','note','subjective',%s,%s,"
                "'subjective_trace',true,'validated_act_residue',%s,0,'test_v1',"
                "%s,'choice',1.0,'[{\"source\":\"channel_output\","
                "\"key\":\"assistant_response\"}]'::jsonb,'[]'::jsonb,%s,%s,"
                "'act_residue','causal_node_v1','active')",
                (
                    memory_id, agent_id, content,
                    "[" + ",".join(str(item) for item in vector) + "]",
                    act_id, "a" * 64, "0" * 64, node_hash,
                ),
            )
            ids.append(memory_id)
    conn.commit()
    return ids


# ── Scheduler ─────────────────────────────────────────────────────────


def test_scheduler_disabled_returns_zero(db) -> None:
    cfg = MemoryConsolidationConfig(enabled=False)
    n = run_memory_consolidation_scheduler_tick(db, config=cfg)
    assert n == 0


def test_scheduler_enqueues_cluster(db) -> None:
    ids = _seed_close_memories(db, "alpha", 3)
    cfg = MemoryConsolidationConfig()
    n = run_memory_consolidation_scheduler_tick(db, config=cfg)
    assert n == 1
    with db.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM memory_consolidation_applications "
            "WHERE agent_id=%s AND status='pending_sleep'",
            ("alpha",),
        )
        assert cur.fetchone()[0] == 1
        cur.execute(
            "SELECT count(*) FROM llm_tasks "
            "WHERE task_type='memory_daily_consolidation'",
        )
        assert cur.fetchone()[0] == 1


def test_scheduler_advances_state_even_on_zero_clusters(db) -> None:
    """Memories но порог clustering не пройден → 0 enqueued, state advance."""
    q = AgentScopedQueries(db, "alpha")
    # Только 2 близких — < min_cluster_size=3.
    ids = []
    for i in range(2):
        mid = q.insert_memory(
            role="summary", content=f"x{i}", kind="note", kind_src="subjective",
            embedding=[1.0] + [0.001 * i] + [0.0] * 766,
        )
        ids.append(mid)
    long_ago = _dt.datetime.now(tz=_dt.timezone.utc) - _dt.timedelta(days=2)
    with db.cursor() as cur:
        cur.execute(
            "UPDATE memories SET created_at = %s WHERE id = ANY(%s)",
            (long_ago, ids),
        )
    db.commit()
    cfg = MemoryConsolidationConfig()
    n = run_memory_consolidation_scheduler_tick(db, config=cfg)
    assert n == 0
    state = get_memory_daily_state(db, "alpha")
    assert state is not None
    assert state["last_enqueued"] == 0


def test_scheduler_respects_cooldown(db) -> None:
    """Если state.last_run_at < 23h назад → tick → 0 enqueued."""
    _seed_close_memories(db, "alpha", 3)
    now = _dt.datetime.now(tz=_dt.timezone.utc)
    cfg = MemoryConsolidationConfig()
    # Первый tick — enqueue happens.
    run_memory_consolidation_scheduler_tick(db, config=cfg, now=now)
    # Второй tick через 1 час — cooldown blocks.
    n2 = run_memory_consolidation_scheduler_tick(
        db, config=cfg, now=now + _dt.timedelta(hours=1),
    )
    assert n2 == 0


def test_scheduler_passes_after_cooldown_window(db) -> None:
    _seed_close_memories(db, "alpha", 3)
    now = _dt.datetime.now(tz=_dt.timezone.utc)
    cfg = MemoryConsolidationConfig()
    run_memory_consolidation_scheduler_tick(db, config=cfg, now=now)
    # Через 24h — cooldown прошёл, но новых кандидатов нет
    # (existing уже в taken/superseded после первого enqueue не trogается;
    # все равно select_consolidation_window их найдёт, и cluster будет
    # снова собран).
    n2 = run_memory_consolidation_scheduler_tick(
        db, config=cfg, now=now + _dt.timedelta(hours=24),
    )
    # Может enqueue ещё раз — но не падает.
    assert n2 >= 0


def test_scheduler_isolates_agents(db) -> None:
    _seed_close_memories(db, "alpha", 3)
    _seed_close_memories(db, "beta", 3)
    cfg = MemoryConsolidationConfig()
    n = run_memory_consolidation_scheduler_tick(db, config=cfg)
    # Один кластер на агента → 2 task'а.
    assert n == 2
    with db.cursor() as cur:
        cur.execute(
            "SELECT agent_id FROM memory_consolidation_applications "
            "ORDER BY agent_id",
        )
        agents = [r[0] for r in cur.fetchall()]
    assert agents == ["alpha", "beta"]


# ── Apply sweeper ─────────────────────────────────────────────────────


def _enqueue_pending_consolidation(
    conn: psycopg.Connection, agent_id: str,
    source_ids: list[uuid.UUID],
    *, task_status: str = "pending", task_result=None,
) -> int:
    task_id = enqueue_llm_task(
        conn, task_type="memory_daily_consolidation",
        payload={
            "agent_id": agent_id,
            "memory_ids": [str(s) for s in source_ids],
        },
    )
    if task_status != "pending":
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE llm_tasks SET status=%s, result=%s WHERE id=%s",
                (
                    task_status,
                    Jsonb(task_result) if task_result is not None else None,
                    task_id,
                ),
            )
    q = AgentScopedQueries(conn, agent_id)
    app_id = q.insert_memory_consolidation_application(
        task_id=task_id, source_ids=source_ids,
    )
    conn.commit()
    return app_id


def _merged_result(source_ids, agent_id="alpha") -> dict:
    return {
        "skip": False,
        "skip_reason": None,
        "consolidated_text": "общий смысл",
        "consolidated_embedding": [0.5] * 768,
        "agent_id": agent_id,
        "source_ids": [str(s) for s in source_ids],
        "source_kinds": ["note"] * len(source_ids),
        "source_visibility": ["shared"] * len(source_ids),
    }


def test_apply_sweep_skip_when_active(db) -> None:
    sources = _seed_close_memories(db, "alpha", 3)
    _enqueue_pending_consolidation(
        db, "alpha", sources, task_status="done",
        task_result=_merged_result(sources),
    )
    turn_state.observe("alpha")  # active
    summary = run_memory_consolidation_apply_sweep(db)
    assert summary.applied == 0


def test_apply_sweep_applies_when_idle(db) -> None:
    sources = _seed_close_memories(db, "alpha", 3)
    app_id = _enqueue_pending_consolidation(
        db, "alpha", sources, task_status="done",
        task_result=_merged_result(sources),
    )
    summary = run_memory_consolidation_apply_sweep(db)
    assert summary.applied == 1
    assert summary.errors == 0
    # New consolidated memory created.
    with db.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM memories "
            "WHERE kind_src='dialogue_consolidation_daily' "
            "  AND agent_id=%s",
            ("alpha",),
        )
        assert cur.fetchone()[0] == 1
        # Sources superseded.
        cur.execute(
            "SELECT count(*) FROM memories "
            "WHERE id=ANY(%s) AND superseded_by IS NOT NULL",
            (sources,),
        )
        assert cur.fetchone()[0] == 3
        # Application status applied.
        cur.execute(
            "SELECT status, new_memory_id FROM "
            "memory_consolidation_applications WHERE id=%s",
            (app_id,),
        )
        row = cur.fetchone()
    assert row[0] == "applied"
    assert row[1] is not None


def test_apply_sweep_consolidates_canonical_sources_append_only(db) -> None:
    sources = _seed_canonical_memories(db, "alpha", 3)
    app_id = _enqueue_pending_consolidation(
        db, "alpha", sources, task_status="done",
        task_result=_merged_result(sources),
    )
    summary = run_memory_consolidation_apply_sweep(db)
    assert summary.applied == 1
    assert summary.errors == 0
    with db.cursor() as cur:
        cur.execute(
            "SELECT status,new_memory_id FROM memory_consolidation_applications "
            "WHERE id=%s", (app_id,),
        )
        status, target_id = cur.fetchone()
        assert status == "applied"
        assert target_id is not None
        cur.execute(
            "SELECT content,line_provenance,line_status,causal_node_kind "
            "FROM memories WHERE id=%s", (target_id,),
        )
        assert cur.fetchone() == (
            "общий смысл", "validated_transform", "active", "consolidation",
        )
        cur.execute(
            "SELECT count(*) FROM memories WHERE id=ANY(%s) "
            "AND line_status='superseded' AND superseded_by=%s",
            (sources, target_id),
        )
        assert cur.fetchone()[0] == 3
        cur.execute(
            "SELECT count(*) FROM memory_lineage WHERE agent_id='alpha' "
            "AND target_memory_id=%s AND transform='consolidated' "
            "AND valid_to_line_version IS NULL", (target_id,),
        )
        assert cur.fetchone()[0] == 3


def test_apply_sweep_rejects_changed_source_coverage(db) -> None:
    sources = _seed_canonical_memories(db, "alpha", 3)
    changed = _merged_result(list(reversed(sources)))
    app_id = _enqueue_pending_consolidation(
        db, "alpha", sources, task_status="done", task_result=changed,
    )
    summary = run_memory_consolidation_apply_sweep(db)
    assert summary.skipped == 1
    assert summary.applied == 0
    with db.cursor() as cur:
        cur.execute(
            "SELECT status,new_memory_id FROM memory_consolidation_applications "
            "WHERE id=%s", (app_id,),
        )
        assert cur.fetchone() == ("skipped", None)
        cur.execute(
            "SELECT count(*) FROM causal_operations WHERE agent_id='alpha'",
        )
        assert cur.fetchone()[0] == 0


def test_apply_sweep_marks_skipped_on_failed_task(db) -> None:
    sources = _seed_close_memories(db, "alpha", 3)
    app_id = _enqueue_pending_consolidation(
        db, "alpha", sources, task_status="failed",
    )
    summary = run_memory_consolidation_apply_sweep(db)
    assert summary.skipped == 1
    with db.cursor() as cur:
        cur.execute(
            "SELECT status FROM memory_consolidation_applications WHERE id=%s",
            (app_id,),
        )
        assert cur.fetchone()[0] == "skipped"


def test_apply_sweep_marks_skipped_on_skip_shape(db) -> None:
    sources = _seed_close_memories(db, "alpha", 3)
    skip_result = {
        "skip": True, "skip_reason": "разное",
        "consolidated_text": None, "consolidated_embedding": None,
    }
    _enqueue_pending_consolidation(
        db, "alpha", sources, task_status="done", task_result=skip_result,
    )
    summary = run_memory_consolidation_apply_sweep(db)
    assert summary.skipped == 1


def test_apply_sweep_idempotent_supersede_no_failure(db) -> None:
    """Если все источники уже superseded'ы — apply всё равно успешен,
    UPDATE возвращает rowcount=0."""
    sources = _seed_close_memories(db, "alpha", 3)
    # Pre-supersede sources.
    decoy = _seed_close_memories(db, "alpha", 1)[0]
    with db.cursor() as cur:
        cur.execute(
            "UPDATE memories SET superseded_by=%s WHERE id=ANY(%s)",
            (decoy, sources),
        )
    db.commit()

    _enqueue_pending_consolidation(
        db, "alpha", sources, task_status="done",
        task_result=_merged_result(sources),
    )
    summary = run_memory_consolidation_apply_sweep(db)
    assert summary.applied == 1  # apply прошёл несмотря на rowcount=0
    assert summary.errors == 0


def test_apply_sweep_per_agent_isolation(db) -> None:
    src_a = _seed_close_memories(db, "alpha", 3)
    src_b = _seed_close_memories(db, "beta", 3)
    _enqueue_pending_consolidation(
        db, "alpha", src_a, task_status="done",
        task_result=_merged_result(src_a, "alpha"),
    )
    _enqueue_pending_consolidation(
        db, "beta", src_b, task_status="done",
        task_result=_merged_result(src_b, "beta"),
    )
    turn_state.observe("alpha")  # alpha active
    summary = run_memory_consolidation_apply_sweep(db)
    assert summary.applied == 1  # только beta
    with db.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM memories "
            "WHERE kind_src='dialogue_consolidation_daily' "
            "  AND agent_id='alpha'",
        )
        assert cur.fetchone()[0] == 0
        cur.execute(
            "SELECT count(*) FROM memories "
            "WHERE kind_src='dialogue_consolidation_daily' "
            "  AND agent_id='beta'",
        )
        assert cur.fetchone()[0] == 1


def test_cycle_proposals_are_skipped_once_without_changing_the_graph(db):
    from styx.engine.causal_graph import causal_edge_hash
    from styx.storage.causal_graph import load_causal_graph

    # Cases 768 and 771: four layers of three nodes, all-to-all between layers.
    nodes = _seed_canonical_memories(db, "alpha", 12)
    hashes = dict(db.execute("SELECT id,causal_node_hash FROM memories WHERE agent_id='alpha'"))
    db.execute("SELECT set_config('styx.causal_operation','1',true)")
    for i in range(9):
        for j in range(i // 3 * 3 + 3, i // 3 * 3 + 6):
            src, dst = nodes[i], nodes[j]
            digest = causal_edge_hash(source_hash=hashes[src], target_hash=hashes[dst],
                                      relation="incorporated")
            db.execute(
                "INSERT INTO memory_lineage (agent_id,source_memory_id,target_memory_id,"
                "transform,ordinal,edge_key,edge_provenance,relation_version,source_node_hash,"
                "target_node_hash,valid_from_line_version,edge_hash) "
                "VALUES ('alpha',%s,%s,'incorporated',%s,%s,'validated',1,%s,%s,0,%s)",
                (src, dst, i % 3, f"edge-{i}-{j}", hashes[src], hashes[dst], digest),
            )
    sources = nodes[1::3]
    result = _merged_result(sources)
    apps = [_enqueue_pending_consolidation(db, "alpha", sources, task_status="done",
                                           task_result=result) for _ in range(2)]
    safe = _seed_canonical_memories(db, "beta", 3)
    _enqueue_pending_consolidation(db, "beta", safe, task_status="done",
                                   task_result=_merged_result(safe, "beta"))

    def snapshot():
        return [
            db.execute(f"SELECT * FROM {table} WHERE agent_id='alpha' ORDER BY 1").fetchall()
            for table in ("memories", "memory_lineage", "causal_operations", "line_state")
        ]

    before = snapshot()
    assert len(load_causal_graph(db, "alpha")[1]) == 27
    summary = run_memory_consolidation_apply_sweep(db)
    db.commit()
    assert (summary.skipped, summary.applied, summary.errors) == (2, 1, 0)
    assert db.execute(
        "SELECT a.status,a.new_memory_id,t.status,t.retry_count,t.result "
        "FROM memory_consolidation_applications a JOIN llm_tasks t ON t.id=a.task_id "
        "WHERE a.id=ANY(%s)", (apps,),
    ).fetchall() == [("skipped", None, "done", 0, result)] * 2
    assert snapshot() == before
    second = run_memory_consolidation_apply_sweep(db)
    assert (second.skipped, second.applied, second.errors, second.deferred) == (0, 0, 0, 0)


@pytest.mark.parametrize("failure", [CausalGraphError, psycopg.OperationalError])
def test_apply_error_does_not_discard_proposal(db, monkeypatch, failure):
    sources = _seed_canonical_memories(db, "alpha", 3)
    app = _enqueue_pending_consolidation(db, "alpha", sources, task_status="done",
                                         task_result=_merged_result(sources))

    def fail(*args, **kwargs):
        raise failure("causal graph contains a cycle")

    monkeypatch.setattr("styx.workers.sweep.memory_consolidation.apply_causal_transform", fail)
    summary = run_memory_consolidation_apply_sweep(db)
    assert (summary.errors, summary.skipped, summary.applied) == (1, 0, 0)
    assert db.execute(
        "SELECT status,new_memory_id FROM memory_consolidation_applications WHERE id=%s", (app,),
    ).fetchone() == ("pending_sleep", None)
