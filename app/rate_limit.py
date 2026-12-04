"""Rate limiting: in-process by default, Redis when configured.

The Redis implementation uses a sorted-set sliding window in a single Lua
script, so multiple API replicas share one limit.  If Redis is unavailable the
limiter falls back to the local in-memory window instead of failing requests.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from typing import Protocol

logger = logging.getLogger("app.rate_limit")


class RateLimiter(Protocol):
    async def retry_after(self, key: str) -> int | None: ...

    async def close(self) -> None: ...


class SlidingWindowLimiter:
    """Dependency-free in-process limiter used directly in unit tests."""

    def __init__(
        self,
        limit: int,
        *,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def retry_after(self, key: str) -> int | None:
        if self.limit <= 0:
            return None

        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            events = self._events.setdefault(key, deque())
            while events and events[0] <= cutoff:
                events.popleft()

            if len(events) >= self.limit:
                oldest = events[0]
                wait = max(1, math.ceil(oldest + self.window_seconds - now))
                return int(wait)

            events.append(now)
            if len(self._events) > 10_000:
                self._prune(cutoff)
            return None

    def _prune(self, cutoff: float) -> None:
        empty: list[str] = []
        for key, events in self._events.items():
            while events and events[0] <= cutoff:
                events.popleft()
            if not events:
                empty.append(key)
        for key in empty:
            self._events.pop(key, None)


class MemoryRateLimiter:
    backend = "memory"

    def __init__(self, limit: int) -> None:
        self._limiter = SlidingWindowLimiter(limit)

    async def retry_after(self, key: str) -> int | None:
        return self._limiter.retry_after(key)

    async def close(self) -> None:
        return None


_LUA_SCRIPT = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if count >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local retry = 60
  if oldest[2] then
    retry = math.ceil((tonumber(oldest[2]) + window - now) / 1000)
  end
  if retry < 1 then retry = 1 end
  return {0, retry}
end

redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, window + 1000)
return {1, 0}
"""


class RedisRateLimiter:
    backend = "redis"

    def __init__(
        self,
        url: str,
        *,
        prefix: str,
        limit: int,
        window_seconds: int = 60,
        fallback: MemoryRateLimiter | None = None,
    ) -> None:
        # Imported lazily so the memory-only deployment does not require redis.
        from redis.asyncio import Redis  # type: ignore[import-not-found]

        self._client = Redis.from_url(url, decode_responses=True)
        self._script = self._client.register_script(_LUA_SCRIPT)
        self._prefix = prefix
        self._limit = limit
        self._window_ms = window_seconds * 1000
        self._fallback = fallback or MemoryRateLimiter(limit)

    async def ping(self) -> None:
        await self._client.ping()

    async def retry_after(self, key: str) -> int | None:
        if self._limit <= 0:
            return None
        try:
            result = await self._script(
                keys=[f"{self._prefix}:{key}"],
                args=[
                    int(time.time() * 1000),
                    self._window_ms,
                    self._limit,
                    uuid.uuid4().hex,
                ],
            )
        except Exception:  # noqa: BLE001 - availability over strict limiting
            logger.warning(
                "redis_rate_limit_failed",
                extra={"event": "rate_limit_fallback"},
            )
            return await self._fallback.retry_after(key)

        allowed = int(result[0]) == 1
        if allowed:
            return None
        return max(1, int(result[1]))

    async def close(self) -> None:
        await self._client.aclose()
