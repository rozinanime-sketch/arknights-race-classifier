"""Redis limiter wrapper tests without requiring a live Redis server."""

from __future__ import annotations

import asyncio

from app.rate_limit import MemoryRateLimiter, RedisRateLimiter


class _FakeScript:
    def __init__(self, result):
        self.result = result

    async def __call__(self, *, keys, args):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _limiter(result, *, limit: int = 1) -> RedisRateLimiter:
    limiter = RedisRateLimiter.__new__(RedisRateLimiter)
    limiter._prefix = "test"
    limiter._limit = limit
    limiter._window_ms = 60_000
    limiter._fallback = MemoryRateLimiter(limit)
    limiter._script = _FakeScript(result)
    return limiter


def test_redis_limiter_allows_and_denies() -> None:
    async def run() -> None:
        allowed = _limiter([1, 0])
        assert await allowed.retry_after("key") is None

        denied = _limiter([0, 37])
        assert await denied.retry_after("key") == 37

    asyncio.run(run())


def test_redis_limiter_falls_back_on_error() -> None:
    async def run() -> None:
        limiter = _limiter(RuntimeError("redis down"))
        assert await limiter.retry_after("key") is None
        assert await limiter.retry_after("key") == 60

    asyncio.run(run())
