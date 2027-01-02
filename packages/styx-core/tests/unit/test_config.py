"""Unit-тесты styx.config — валидация параметров при загрузке.

Не требуют Postgres: ``config.load`` собирает StyxConfig из env/json
и валидирует инварианты до любого обращения к БД.
"""

from __future__ import annotations

import pytest

from styx import config


def test_load_rejects_split_part_chars_over_content_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """m2: message_split_part_chars >= MEMORIES_CONTENT_LIMIT — fail-fast.

    Сплиттер режет реплику на части ≤ part_chars; если part_chars не
    меньше CHECK-лимита memories.content — каждый длинный turn упадёт
    с ContentTooLongError. load() должен отказать на старте, не
    молчаливо clamp'ить.
    """
    from styx.storage.queries import MEMORIES_CONTENT_LIMIT

    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql://u:p@h:5432/styx")
    monkeypatch.setenv(
        "STYX_MESSAGE_SPLIT_PART_CHARS", str(MEMORIES_CONTENT_LIMIT)
    )
    with pytest.raises(ValueError, match="message_split_part_chars"):
        config.load()


def test_load_rejects_split_part_chars_above_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Значение строго больше лимита — также отвергается."""
    from styx.storage.queries import MEMORIES_CONTENT_LIMIT

    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql://u:p@h:5432/styx")
    monkeypatch.setenv(
        "STYX_MESSAGE_SPLIT_PART_CHARS", str(MEMORIES_CONTENT_LIMIT + 500)
    )
    with pytest.raises(ValueError, match="message_split_part_chars"):
        config.load()


def test_load_accepts_split_part_chars_below_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Значение строго меньше лимита проходит — конфиг собирается."""
    from styx.storage.queries import MEMORIES_CONTENT_LIMIT

    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql://u:p@h:5432/styx")
    monkeypatch.setenv(
        "STYX_MESSAGE_SPLIT_PART_CHARS", str(MEMORIES_CONTENT_LIMIT - 1)
    )
    cfg = config.load()
    assert cfg.message_split_part_chars == MEMORIES_CONTENT_LIMIT - 1


def test_load_accepts_default_split_part_chars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Дефолт (2000) валиден — load без override не падает."""
    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql://u:p@h:5432/styx")
    monkeypatch.delenv("STYX_MESSAGE_SPLIT_PART_CHARS", raising=False)
    cfg = config.load()
    assert cfg.message_split_part_chars == 2000


def test_load_reads_causal_affect_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql://u:p@h:5432/styx")
    monkeypatch.setenv("STYX_AFFECTIVE_TRANSITION_ENABLED", "false")
    monkeypatch.setenv("STYX_AFFECTIVE_TRANSITION_TIMEOUT_S", "3.25")

    cfg = config.load()

    assert cfg.affective_transition_enabled is False
    assert cfg.affective_transition_timeout_s == pytest.approx(3.25)


def test_load_reads_bounded_cognition_reduction_and_residue_retry_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql://u:p@h:5432/styx")
    monkeypatch.setenv("STYX_COGNITION_REDUCTION_WAIT_S", "0.6")
    monkeypatch.setenv("STYX_ACT_RESIDUE_RETRY_TICK_S", "12.5")
    monkeypatch.setenv("STYX_ACT_RESIDUE_MAX_ATTEMPTS", "4")
    monkeypatch.setenv("STYX_COGNITION_OBSERVATION_PENDING_CAP", "2048")

    cfg = config.load()

    assert cfg.cognition_reduction_wait_s == pytest.approx(0.6)
    assert cfg.act_residue_retry_tick_s == pytest.approx(12.5)
    assert cfg.act_residue_max_attempts == 4
    assert cfg.cognition_observation_pending_cap == 2048


def test_load_clamps_cognition_reduction_wait_and_retry_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql://u:p@h:5432/styx")
    monkeypatch.setenv("STYX_COGNITION_REDUCTION_WAIT_S", "99")
    monkeypatch.setenv("STYX_ACT_RESIDUE_RETRY_TICK_S", "0")
    monkeypatch.setenv("STYX_ACT_RESIDUE_MAX_ATTEMPTS", "99")
    monkeypatch.setenv("STYX_COGNITION_OBSERVATION_PENDING_CAP", "999999")

    cfg = config.load()

    assert cfg.cognition_reduction_wait_s == pytest.approx(5.0)
    assert cfg.act_residue_retry_tick_s == pytest.approx(1.0)
    assert cfg.act_residue_max_attempts == 20
    assert cfg.cognition_observation_pending_cap == 100_000


def test_load_reads_and_bounds_causal_forgetting_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql://u:p@h:5432/styx")
    monkeypatch.setenv("STYX_CAUSAL_FORGETTING_ENABLED", "true")
    monkeypatch.setenv("STYX_CAUSAL_FORGETTING_TICK_S", "0")
    monkeypatch.setenv("STYX_CAUSAL_FORGETTING_MIN_AGE_DAYS", "0")
    monkeypatch.setenv("STYX_CAUSAL_FORGETTING_MIN_IDLE_DAYS", "14")
    monkeypatch.setenv("STYX_CAUSAL_FORGETTING_RELEVANCE_CEILING", "9")
    monkeypatch.setenv("STYX_CAUSAL_FORGETTING_MAX_BATCH", "99")

    cfg = config.load()

    assert cfg.causal_forgetting_enabled is True
    assert cfg.causal_forgetting_tick_s == 1.0
    assert cfg.causal_forgetting_min_age_days == 1
    assert cfg.causal_forgetting_min_idle_days == 14
    assert cfg.causal_forgetting_relevance_ceiling == 1.0
    assert cfg.causal_forgetting_max_batch == 16


def test_memory_format_defaults_and_override(monkeypatch, tmp_path):
    monkeypatch.setenv("STYX_DATABASE_URL", "postgresql://localhost/test")
    monkeypatch.delenv("STYX_COGNITION_MEMORY_FORMAT", raising=False)
    assert config.load(tmp_path).cognition_memory_format == "full"
    (tmp_path / "styx.json").write_text('{"cognition_memory_format":"brief_v1"}')
    assert config.load(tmp_path).cognition_memory_format == "brief_v1"
    monkeypatch.setenv("STYX_COGNITION_MEMORY_FORMAT", "full")
    assert config.load(tmp_path).cognition_memory_format == "full"
    monkeypatch.setenv("STYX_COGNITION_MEMORY_FORMAT", "unknown")
    with pytest.raises(ValueError, match="cognition_memory_format"):
        config.load(tmp_path)
