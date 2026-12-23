"""A tiny sliding-window rate limiter, so a public demo can't burn through the API quota."""

from __future__ import annotations

import time
from collections import deque
from threading import Lock


class RateLimiter:
    def __init__(self, max_calls: int, period_seconds: float = 60.0) -> None:
        self.max_calls = max_calls
        self.period = period_seconds
        self._calls: dict[str, deque[float]] = {}
        self._lock = Lock()

    def allow(self, key: str = "global", now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            calls = self._calls.setdefault(key, deque())
            while calls and now - calls[0] >= self.period:
                calls.popleft()
            if len(calls) >= self.max_calls:
                return False
            calls.append(now)
            return True


class QuestionLimits:
    """Per-visitor limit per minute, plus an optional daily limit shared by everyone.

    The daily limit protects the free API quota on a public demo: whoever visits,
    the app never makes more than this many answer calls in 24 hours.
    """

    def __init__(self, per_minute: int, per_day: int = 0) -> None:
        self._per_visitor = RateLimiter(per_minute, 60.0)
        self._daily = RateLimiter(per_day, 24 * 3600.0) if per_day else None

    def check(self, client: str) -> str | None:
        """Return a reason to refuse, or None if the question may go ahead."""
        if not self._per_visitor.allow(client):
            return "Too many questions. Please wait a minute."
        if self._daily is not None and not self._daily.allow("all"):
            return "The demo has used today's question budget. Please try again tomorrow."
        return None
