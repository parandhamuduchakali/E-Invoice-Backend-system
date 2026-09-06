"""In-process sliding-window rate limiter (used to throttle login attempts).

State lives in memory, so each worker process has its own counters — fine
for a single-process deployment and for slowing down credential stuffing.
For multi-instance deployments back this with Redis instead.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from app.exceptions import RateLimitedError


class SlidingWindowLimiter:
    """Allows at most ``max_attempts`` events per ``key`` within ``window_seconds``.

    Args:
        max_attempts: Events permitted inside the window.
        window_seconds: Window length.
    """

    def __init__(self, max_attempts: int, window_seconds: int) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        events = self._events[key]
        cutoff = now - self.window_seconds
        while events and events[0] <= cutoff:
            events.popleft()
        return events

    def check(self, key: str) -> None:
        """Records an attempt and raises when the key is over its limit.

        Raises:
            RateLimitedError: With ``retry_after`` set to the seconds until the
                oldest counted attempt leaves the window.
        """
        now = time.monotonic()
        with self._lock:
            events = self._prune(key, now)
            if len(events) >= self.max_attempts:
                retry_after = int(events[0] + self.window_seconds - now) + 1
                raise RateLimitedError(
                    f"Too many attempts. Try again in {retry_after} seconds.", retry_after=retry_after
                )
            events.append(now)

    def reset(self, key: str) -> None:
        """Forgets a key (called after a successful login)."""
        with self._lock:
            self._events.pop(key, None)

    def clear(self) -> None:
        """Forgets everything (tests)."""
        with self._lock:
            self._events.clear()


_login_limiter: SlidingWindowLimiter | None = None


def login_limiter() -> SlidingWindowLimiter:
    """Process-wide limiter for ``POST /auth/login``, built from settings on first use."""
    global _login_limiter
    if _login_limiter is None:
        from app.config import get_settings

        settings = get_settings()
        _login_limiter = SlidingWindowLimiter(
            settings.login_rate_limit_attempts, settings.login_rate_limit_window_seconds
        )
    return _login_limiter
