"""Shared HTTP stack for isolated cognitive journal scenarios."""
import pytest
from fastapi.testclient import TestClient

from styx.config import StyxConfig
from styx.http import registry
from styx.http.app import create_app
from styx.storage import migrate
from styx.storage.act_reduction import load_act_reduction_input, reduction_input_hash


class _Embedding:
    def embed(self, text: str) -> list[float]:
        del text
        return [1.0, *([0.0] * 767)]


class _FailingEmbedding:
    def embed(self, text: str) -> list[float]:
        del text
        raise RuntimeError("embed unavailable")


def _reduction_input_hash(conn, agent_id: str, act_id: str) -> str:
    evidence = load_act_reduction_input(conn, agent_id, act_id)
    assert evidence is not None
    return reduction_input_hash(evidence)


@pytest.fixture
def stack(clean_db: str, monkeypatch):
    migrate.run(clean_db)
    monkeypatch.setenv("STYX_DATABASE_URL", clean_db)
    monkeypatch.setenv("STYX_SENTIMENT_ENABLED", "false")
    monkeypatch.setenv("STYX_AFFECTIVE_TRANSITION_ENABLED", "false")
    monkeypatch.setenv("STYX_WORKING_SET_PERSISTENCE_ENABLED", "false")
    monkeypatch.setenv("STYX_COGNITION_REDUCTION_WAIT_S", "0.01")
    config = StyxConfig(
        database_url=clean_db,
        sentiment_enabled=False,
        affective_transition_enabled=False,
        working_set_persistence_enabled=False,
        cognition_reduction_wait_s=0.01,
    )
    registry.reset_all()
    client = TestClient(create_app(config))
    yield client, clean_db
    for agent_id in registry.all_agent_ids():
        session = registry.get(agent_id)
        session.core.shutdown()
    registry.reset_all()
