"""Short-lived inference handoff. The worker's PostgreSQL job stays authoritative."""

from __future__ import annotations

import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

from styx import importance_contract as importance
from styx import sleep
from styx.llm import OllamaTerminalError, _tolerant_json_extract


class HostOutputRejected(OllamaTerminalError):
    """The host executor reported invalid output."""


class HostOutputNotJson(OllamaTerminalError):
    """The broker could not extract JSON from a successful reply."""


class HostModelUnavailable(RuntimeError):
    """Release the queue claim without consuming a reduction attempt."""


@dataclass
class _Request:
    id: str
    messages: list[dict[str, str]]
    schema: dict[str, Any] | None
    deadline: float
    task_type: str | None = None
    claimed: bool = False
    cancelled: bool = False
    result: tuple[str, str | None] | None = None


class HostModelBroker:
    def __init__(self, tokens: dict[str, str]) -> None:
        self.tokens = dict(tokens)
        self._condition = threading.Condition()
        self._requests: dict[str, _Request] = {}
        self._last_poll: dict[str, float] = {}
        self._deferred_until: dict[str, float] = {}
        self._closed = False
        self._wakes: dict[str, int] = {}

    def authorize(self, agent_id: str, token: str) -> bool:
        expected = self.tokens.get(agent_id)
        return expected is not None and token.isascii() and secrets.compare_digest(expected, token)

    def _blocked(self, agent: str, now: float) -> str | None:
        if self._closed:
            return "closed"
        if now < self._deferred_until.get(agent, 0):
            return "deferred"
        if agent in self._requests:
            return "busy"
        if now - self._last_poll.get(agent, float("-inf")) > 5:
            return "stale"
        return None

    def available_agents(self) -> list[str]:
        """Free slots only. An accepted completion is also a fresh contact."""
        with self._condition:
            now = time.monotonic()
            return [a for a in self._last_poll if not self._blocked(a, now)]

    def ready_agents(self) -> list[str]:
        """Readiness includes busy executors, but never an expired lease."""
        with self._condition:
            if self._closed:
                return []
            now = time.monotonic()
            ready = []
            for agent, last in self._last_poll.items():
                if now < self._deferred_until.get(agent, 0):
                    continue
                req = self._requests.get(agent)
                if req and req.result is None and req.claimed:
                    if now < req.deadline:
                        ready.append(agent)
                elif now - last <= 5:
                    ready.append(agent)
            return ready

    def contact_age(self, agent: str) -> float | None:
        with self._condition:
            last = self._last_poll.get(agent)
            return None if last is None else round(time.monotonic() - last, 3)

    def revision(self, agent_id: str) -> int:
        with self._condition:
            return self._wakes.get(agent_id, 0)

    def wake(self, agent_id: str) -> None:
        """Do not dispatch queued maintenance. Let paid inference finish."""
        with self._condition:
            if agent_id not in self.tokens:
                return
            self._wakes[agent_id] = self.revision(agent_id) + 1
            req = self._requests.get(agent_id)
            if req and not req.claimed and req.task_type in sleep.NIGHT + sleep.REST:
                req.cancelled = True
                self._condition.notify_all()

    def claim(self, agent_id: str) -> dict[str, Any] | None:
        with self._condition:
            now = time.monotonic()
            if self._closed or agent_id not in self.tokens:
                return None
            self._last_poll[agent_id] = now
            request = self._requests.get(agent_id)
            if request is None or request.claimed or request.cancelled or request.deadline <= now:
                return None
            request.claimed = True
            return {
                "task_type": importance.TASK if request.task_type == importance.RETRY else request.task_type,
                "request_id": request.id, "messages": request.messages,
                "json_schema": request.schema, "timeout_s": request.deadline - now,
            }

    def complete(self, agent_id: str, request_id: str, status: str, text: str | None) -> bool:
        with self._condition:
            request = self._requests.get(agent_id)
            now = time.monotonic()
            if (self._closed or request is None or request.id != request_id or not request.claimed
                    or request.deadline <= now or request.result is not None
                    or status not in ("ok", "invalid", "retry")):
                return False
            self._last_poll[agent_id] = now
            if status == "retry":
                self._deferred_until[agent_id] = now + 5
            request.result = status, text
            self._condition.notify_all()
            return True

    def generate(self, agent_id: str, messages: list[dict[str, str]],
                 json_schema: dict[str, Any] | None, timeout_s: float,
                 task_type: str | None = None, revision: int | None = None) -> Any:
        with self._condition:
            now = time.monotonic()
            if revision is not None and revision != self.revision(agent_id):
                raise HostModelUnavailable("interrupted")
            reason = self._blocked(agent_id, now)
            if reason:
                raise HostModelUnavailable(reason)
            request = _Request(uuid.uuid4().hex, messages, json_schema, now + timeout_s, task_type)
            self._requests[agent_id] = request
            try:
                self._condition.wait_for(
                    lambda: request.result is not None or request.cancelled or self._closed, timeout_s,
                )
                if request.cancelled:
                    raise HostModelUnavailable("interrupted")
                if request.result is None:
                    if self._closed:
                        raise HostModelUnavailable("closed")
                    self._deferred_until[agent_id] = time.monotonic() + 5
                    raise HostModelUnavailable("deadline")
                status, content = request.result
                if status == "retry":
                    raise HostModelUnavailable("retry")
                scoring = task_type in (importance.TASK, importance.RETRY)
                if status == "invalid":
                    if scoring and content in importance.REJECTIONS:
                        raise HostOutputRejected(f"schema_mismatch: {content} stage=hermes")
                    raise HostOutputRejected("Host model rejected structured output")
                if scoring:
                    try:
                        return importance.single_value(content or "")
                    except importance.InvalidReply:
                        raise HostOutputRejected("schema_mismatch: unparsed_or_multiple stage=broker") from None
                result = _tolerant_json_extract(content or "")
                if result is None:
                    raise HostOutputNotJson("Host model did not return JSON")
                return result
            finally:
                del self._requests[agent_id]

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


@dataclass(frozen=True)
class HostChatClient:
    broker: HostModelBroker
    agent_id: str
    default_timeout_s: float
    task_type: str | None = None
    revision: int | None = None

    def chat_json(self, messages: list[dict[str, str]], *,
                  json_schema: dict[str, Any] | None = None,
                  timeout_s: float | None = None, max_attempts: int | None = None) -> Any:
        timeout = self.default_timeout_s if timeout_s is None else timeout_s
        return self.broker.generate(
            self.agent_id, messages, json_schema, timeout, self.task_type, self.revision,
        )
