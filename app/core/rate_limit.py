"""In-process sliding-window rate limiter (used to throttle login attempts).

State lives in memory, so each worker process has its own counters — fine
for a single-process deployment and for slowing down credential stuffing.
For multi-instance deployments back this with Redis instead.
"""

from __future__ import annotations

import inspect
import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from app.config import get_settings
from app.exceptions import RateLimitedError

logger = logging.getLogger(__name__)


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


# ── Shared limiter (Redis) ─────────────────────────────────────────────────


class RedisSlidingWindowLimiter:
    """The same sliding window, counted in Redis so every worker shares it.

    The in-memory limiter above counts per process, so N workers allow N times
    the configured attempts — the limit a deployment thinks it set is not the
    limit it has. This keeps one window per key across the whole fleet.

    Implemented with a sorted set per key, scored by timestamp: drop everything
    older than the window, count what is left, add this attempt. The four
    commands go in one pipeline so two requests cannot interleave between the
    count and the insert and both be allowed.

    Args:
        redis: An ``redis.asyncio.Redis`` client.
        max_attempts: Events permitted inside the window.
        window_seconds: Window length.
        namespace: Key prefix, so limiter keys are recognisable in Redis.
    """

    def __init__(
        self,
        redis: Any,
        max_attempts: int,
        window_seconds: int,
        namespace: str = "einvoice:ratelimit",
    ) -> None:
        self._redis = redis
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._namespace = namespace

    def _key(self, key: str) -> str:
        return f"{self._namespace}:{key}"

    async def check(self, key: str) -> None:
        """Records an attempt and raises when the key is over its limit.

        Raises:
            RateLimitedError: With ``retry_after`` set from the oldest attempt
                still inside the window.
        """
        redis_key = self._key(key)
        now = time.time()
        cutoff = now - self.window_seconds

        pipe = self._redis.pipeline()
        pipe.zremrangebyscore(redis_key, 0, cutoff)
        pipe.zcard(redis_key)
        # A unique member per attempt; two in the same microsecond must both count.
        pipe.zadd(redis_key, {f"{now}:{uuid.uuid4().hex}": now})
        # Expire the key on its own so abandoned ones do not accumulate.
        pipe.expire(redis_key, self.window_seconds + 1)
        _, used, _, _ = await pipe.execute()

        if used >= self.max_attempts:
            oldest = await self._redis.zrange(redis_key, 0, 0, withscores=True)
            retry_after = int((oldest[0][1] + self.window_seconds) - now) + 1 if oldest else self.window_seconds
            raise RateLimitedError(
                f"Too many attempts. Try again in {retry_after} seconds.", retry_after=retry_after
            )

    async def reset(self, key: str) -> None:
        """Forgets a key (called after a successful login)."""
        await self._redis.delete(self._key(key))

    async def clear(self) -> None:
        """Forgets every key in this namespace (tests)."""
        cursor = 0
        while True:
            cursor, keys = await self._redis.scan(cursor, match=f"{self._namespace}:*", count=500)
            if keys:
                await self._redis.delete(*keys)
            if cursor == 0:
                break


# ── Which limiter is live ──────────────────────────────────────────────────

_redis_limiter: RedisSlidingWindowLimiter | None = None


async def _limiter() -> Any:
    """The configured limiter: Redis when available, in-process otherwise."""
    global _redis_limiter
    settings = get_settings()
    if not settings.uses_redis:
        return login_limiter()

    if _redis_limiter is None:
        try:
            from redis.asyncio import Redis
        except ImportError:
            # Never fail a login because the shared limiter is unavailable —
            # fall back to counting in-process and say so.
            logger.error("REDIS_URL is set but redis is not installed; limiting per process.")
            return login_limiter()

        _redis_limiter = RedisSlidingWindowLimiter(
            Redis.from_url(settings.redis_url, decode_responses=True),
            settings.login_rate_limit_attempts,
            settings.login_rate_limit_window_seconds,
        )
    return _redis_limiter


async def check(key: str) -> None:
    """Records an attempt against ``key``, raising when it is over the limit.

    Raises:
        RateLimitedError: With ``retry_after`` seconds.
    """
    limiter = await _limiter()
    result = limiter.check(key)
    if inspect.isawaitable(result):
        await result


async def reset(key: str) -> None:
    """Clears a key's attempts (after a successful login)."""
    limiter = await _limiter()
    result = limiter.reset(key)
    if inspect.isawaitable(result):
        await result


async def reset_redis_limiter() -> None:
    """Drops the cached Redis limiter (tests, and after a settings change)."""
    global _redis_limiter
    _redis_limiter = None
