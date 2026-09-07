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


def _limits(kind: str) -> tuple[int, int]:
    """``(attempts, window_seconds)`` for a limiter kind, from settings."""
    from app.config import get_settings

    settings = get_settings()
    if kind == "upload":
        return settings.upload_rate_limit_attempts, settings.upload_rate_limit_window_seconds
    return settings.login_rate_limit_attempts, settings.login_rate_limit_window_seconds


_process_limiters: dict[str, SlidingWindowLimiter] = {}


def login_limiter(kind: str = "login") -> SlidingWindowLimiter:
    """Process-wide limiter of the given kind, built from settings on first use.

    Kinds are sized independently: ten login attempts in fifteen minutes is a
    brute-force guard, thirty OCR uploads in ten minutes is a cost guard, and
    neither number is right for the other.
    """
    global _login_limiter
    if kind not in _process_limiters:
        _process_limiters[kind] = SlidingWindowLimiter(*_limits(kind))
    if kind == "login":
        _login_limiter = _process_limiters[kind]
    return _process_limiters[kind]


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


_redis_limiters: dict[str, Any] = {}


async def _limiter(kind: str = "login") -> Any:
    """The configured limiter of a kind: Redis when available, in-process otherwise."""
    global _redis_limiter
    settings = get_settings()
    if not settings.uses_redis:
        return login_limiter(kind)

    if kind not in _redis_limiters:
        try:
            from redis.asyncio import Redis
        except ImportError:
            # Never fail a request because the shared limiter is unavailable —
            # fall back to counting in-process and say so.
            logger.error("REDIS_URL is set but redis is not installed; limiting per process.")
            return login_limiter(kind)

        attempts, window = _limits(kind)
        _redis_limiters[kind] = RedisSlidingWindowLimiter(
            Redis.from_url(settings.redis_url, decode_responses=True), attempts, window
        )
    if kind == "login":
        _redis_limiter = _redis_limiters[kind]
    return _redis_limiters[kind]


def _redis_errors() -> tuple[type[BaseException], ...]:
    """The exceptions a Redis outage surfaces as, without importing redis eagerly."""
    try:
        from redis.exceptions import RedisError
    except ImportError:  # pragma: no cover - redis is optional
        return (OSError,)
    return (RedisError, OSError)


async def _call(kind: str, method: str, key: str) -> None:
    """Runs ``check``/``reset`` on the configured limiter, degrading if Redis is down.

    A shared limiter exists to count across replicas; it does not exist to
    take every login and upload down with it when Redis is unreachable. On a
    Redis error the attempt is counted in-process instead — weaker, since each
    worker then counts alone, but the request is still throttled and still
    served. The error is logged at ERROR so the outage is not silent.
    """
    scoped = f"{kind}|{key}" if kind != "login" else key
    limiter = await _limiter(kind)
    try:
        result = getattr(limiter, method)(scoped)
        if inspect.isawaitable(result):
            await result
    except _redis_errors() as exc:
        logger.error("Shared rate limiter unreachable (%s); counting in-process for this request.", exc)
        getattr(login_limiter(kind), method)(scoped)


async def check(key: str, *, kind: str = "login") -> None:
    """Records an attempt against ``key``, raising when it is over the limit.

    Args:
        key: What is being counted — ``ip|email`` for logins, ``user:<id>``
            for uploads. Kinds keep separate counters, so the same string
            under two kinds never collides.
        kind: ``login`` or ``upload``; sized independently in settings.

    Raises:
        RateLimitedError: With ``retry_after`` seconds.
    """
    await _call(kind, "check", key)


async def reset(key: str, *, kind: str = "login") -> None:
    """Clears a key's attempts (after a successful login)."""
    await _call(kind, "reset", key)


async def reset_redis_limiter() -> None:
    """Drops the cached Redis limiters (tests, and after a settings change)."""
    global _redis_limiter
    _redis_limiter = None
    _redis_limiters.clear()
    _process_limiters.clear()
