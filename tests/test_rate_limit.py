"""Unit tests for the in-memory limiter."""

from __future__ import annotations

from app.rate_limit import SlidingWindowLimiter


def test_limiter_allows_up_to_limit_then_reports_wait() -> None:
    now = [0.0]
    limiter = SlidingWindowLimiter(2, window_seconds=60, clock=lambda: now[0])

    assert limiter.retry_after("user") is None
    assert limiter.retry_after("user") is None
    assert limiter.retry_after("user") == 60

    now[0] = 61.0
    assert limiter.retry_after("user") is None


def test_limiter_separates_keys() -> None:
    limiter = SlidingWindowLimiter(1, clock=lambda: 0.0)
    assert limiter.retry_after("a") is None
    assert limiter.retry_after("b") is None
    assert limiter.retry_after("a") == 60


def test_zero_limit_disables_limiting() -> None:
    limiter = SlidingWindowLimiter(0, clock=lambda: 0.0)
    for _ in range(10):
        assert limiter.retry_after("user") is None
