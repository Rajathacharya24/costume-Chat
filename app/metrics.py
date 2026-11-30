"""Lightweight in-process metrics for health and observability."""

from __future__ import annotations

import threading
import time
from collections import defaultdict


class Metrics:
    """A minimal counter registry with an uptime clock."""

    def __init__(self) -> None:
        self.started_at = time.time()
        self._counters: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def incr(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def snapshot(self) -> dict:
        with self._lock:
            counters = dict(self._counters)
        return {
            "uptime_seconds": round(time.time() - self.started_at, 3),
            "counters": counters,
        }


metrics = Metrics()
