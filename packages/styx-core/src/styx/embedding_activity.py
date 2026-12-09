"""Give foreground inference priority over the optional embedding backfill."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from time import monotonic
from typing import Iterator


class InferenceActivity:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = 0
        self._last_finished = monotonic()

    @contextmanager
    def foreground(self) -> Iterator[None]:
        with self._lock:
            self._running += 1
        try:
            yield
        finally:
            with self._lock:
                self._running -= 1
                self._last_finished = monotonic()

    def allows_backfill(self, load_limit: float) -> bool:
        with self._lock:
            if self._running or monotonic() - self._last_finished < 2.0:
                return False
        try:
            load = os.getloadavg()[0]
        except (AttributeError, OSError):
            return True
        cores = os.cpu_count() or 1
        if hasattr(os, "sched_getaffinity"):
            try:
                cores = len(os.sched_getaffinity(0)) or cores
            except OSError:
                pass
        return load / cores <= load_limit
