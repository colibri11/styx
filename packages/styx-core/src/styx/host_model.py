"""Short-lived inference handoff. The worker's PostgreSQL job stays authoritative."""

from __future__ import annotations

import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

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
    claimed: bool = False
    result: tuple[str, str | None] | None = None


class HostModelBroker:
    def __init__(self, tokens: dict[str, str]) -> None:
        self.tokens = dict(tokens)
        self._condition = threading.Condition()
        self._requests: dict[str, _Request] = {}
        self._last_poll: dict[str, float] = {}
        self._deferred_until: dict[str, float] = {}
        self._closed = False

    def authorize(self, agent_id: str, token: str) -> bool:
        expected = self.tokens.get(agent_id)
        return expected is not None and token.isascii() and secrets.compare_digest(expected, token)

    def available_agents(self) -> list[str]:
        with self._condition:
            now = time.monotonic()
            return [agent for agent, last in self._last_poll.items()
                    if now - last <= 5 and now >= self._deferred_until.get(agent, 0)]

    def claim(self, agent_id: str) -> dict[str, Any] | None:
        with self._condition:
            now = time.monotonic()
            self._last_poll[agent_id] = now
            request = self._requests.get(agent_id)
            if request is None or request.claimed or request.deadline <= now:
                return None
            request.claimed = True
            return {
                "request_id": request.id, "messages": request.messages,
                "json_schema": request.schema, "timeout_s": request.deadline - now,
            }

    def complete(self, agent_id: str, request_id: str, status: str, text: str | None) -> bool:
        with self._condition:
            request = self._requests.get(agent_id)
            if (request is None or request.id != request_id or not request.claimed
                    or request.deadline <= time.monotonic() or request.result is not None):
                return False
            request.result = status, text
            self._condition.notify_all()
            return True

    def generate(self, agent_id: str, messages: list[dict[str, str]],
                 json_schema: dict[str, Any] | None, timeout_s: float) -> Any:
        with self._condition:
            if self._closed or agent_id not in self.available_agents() or agent_id in self._requests:
                raise HostModelUnavailable("Host model executor is unavailable")
            request = _Request(uuid.uuid4().hex, messages, json_schema, time.monotonic() + timeout_s)
            self._requests[agent_id] = request
            try:
                self._condition.wait_for(lambda: request.result is not None or self._closed, timeout_s)
                status, content = request.result or ("retry", None)
                if status == "retry":
                    self._deferred_until[agent_id] = time.monotonic() + 5
                    raise HostModelUnavailable("Host model did not complete the request")
                if status == "invalid":
                    raise HostOutputRejected("Host model rejected structured output")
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

    def chat_json(self, messages: list[dict[str, str]], *,
                  json_schema: dict[str, Any] | None = None,
                  timeout_s: float | None = None, max_attempts: int | None = None) -> Any:
        timeout = self.default_timeout_s if timeout_s is None else timeout_s
        return self.broker.generate(self.agent_id, messages, json_schema, timeout)
