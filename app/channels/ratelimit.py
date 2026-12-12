"""A small in-memory sliding-window rate limiter.

Every message costs an LLM call, so one runaway client (a stuck retry loop, a
script, a curious tester holding Enter) can burn the budget or occupy the CPU the
other testers share. This bounds that, per key, without a dependency or a store:
state is per process, which is right for the single-worker server and resets on
restart, which is fine for a limit measured in a minute.
"""

from __future__ import annotations

import threading
import time
from collections import deque


class RateLimiter:
    """Allow at most ``limit`` events per ``window`` seconds for each key.

    ``limit <= 0`` turns the limiter off. The key table is bounded: when it is
    full, keys with no recent events are dropped first, then the oldest.
    """

    def __init__(
        self, limit: int, window: float = 60.0, max_keys: int = 10_000
    ) -> None:
        self.limit = limit
        self.window = window
        self.max_keys = max_keys
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, now: float | None = None) -> float:
        """Record an event for ``key``. Returns 0 if allowed, else seconds to wait.

        A refused event is not recorded, so waiting out the returned time is enough.
        """
        if self.limit <= 0:
            return 0.0
        now = time.monotonic() if now is None else now
        with self._lock:
            events = self._events.setdefault(key, deque())
            cutoff = now - self.window
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                return max(events[0] + self.window - now, 0.001)
            events.append(now)
            if len(self._events) > self.max_keys:
                self._prune(cutoff)
            return 0.0

    def _prune(self, cutoff: float) -> None:
        for key in [k for k, e in self._events.items() if not e or e[-1] <= cutoff]:
            del self._events[key]
        while len(self._events) > self.max_keys:
            del self._events[next(iter(self._events))]
