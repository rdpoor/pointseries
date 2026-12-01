from __future__ import annotations

import random
from datetime import datetime, timezone

import httpx
import pytest

from pointseries.retry import RetryPolicy

NOW = datetime(2026, 10, 21, 7, 0, 0, tzinfo=timezone.utc)


class TopRng:
    """Always returns the top of the range, to read the backoff ceiling."""

    def uniform(self, a: float, b: float) -> float:
        return b


def response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("GET", "https://example.org/"))


class TestFields:
    def test_defaults(self):
        p = RetryPolicy()
        assert (p.attempts, p.base_delay, p.max_delay) == (5, 1.0, 60.0)
        assert p.retry_statuses == frozenset({429, 500, 502, 503, 504})

    @pytest.mark.parametrize(
        "kw", [{"attempts": 0}, {"base_delay": -1.0}, {"max_delay": -1.0}, {"base_delay": 10.0, "max_delay": 5.0}]
    )
    def test_invalid(self, kw):
        with pytest.raises(ValueError):
            RetryPolicy(**kw)

    def test_single_attempt_allowed(self):
        assert RetryPolicy(attempts=1).attempts == 1


class TestShouldRetry:
    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_retryable_statuses(self, status):
        assert RetryPolicy().should_retry(response=response(status))

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 501])
    def test_other_statuses(self, status):
        assert not RetryPolicy().should_retry(response=response(status))

    @pytest.mark.parametrize("status", [200, 204])
    def test_success_never_retried(self, status):
        p = RetryPolicy(retry_statuses=frozenset({200, 204, 503}))
        assert not p.should_retry(response=response(status))

    def test_custom_statuses(self):
        p = RetryPolicy(retry_statuses=frozenset({418}))
        assert p.should_retry(response=response(418))
        assert not p.should_retry(response=response(503))

    @pytest.mark.parametrize(
        "error",
        [
            httpx.ReadTimeout("slow"),
            httpx.ConnectTimeout("slow"),
            httpx.ConnectError("refused"),
            httpx.RemoteProtocolError("dropped"),
        ],
    )
    def test_transport_errors(self, error):
        assert RetryPolicy().should_retry(error=error)

    @pytest.mark.parametrize("error", [ValueError("bug"), KeyError("x")])
    def test_other_errors(self, error):
        assert not RetryPolicy().should_retry(error=error)

    def test_exactly_one_argument(self):
        with pytest.raises(ValueError):
            RetryPolicy().should_retry()
        with pytest.raises(ValueError):
            RetryPolicy().should_retry(response=response(503), error=httpx.ReadTimeout("x"))


class TestDelay:
    def test_backoff_ceiling_doubles(self):
        p = RetryPolicy(base_delay=1.0, max_delay=60.0)
        assert [p.delay(n, rng=TopRng()) for n in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 8.0]

    def test_backoff_capped(self):
        p = RetryPolicy(base_delay=1.0, max_delay=60.0)
        assert p.delay(7, rng=TopRng()) == 60.0
        assert p.delay(50, rng=TopRng()) == 60.0

    def test_full_jitter_within_bounds(self):
        p = RetryPolicy(base_delay=2.0, max_delay=60.0)
        rng = random.Random(42)
        for attempt in range(1, 10):
            ceiling = min(60.0, 2.0 * 2 ** (attempt - 1))
            for _ in range(50):
                assert 0.0 <= p.delay(attempt, rng=rng) <= ceiling

    def test_retry_after_seconds(self):
        assert RetryPolicy().delay(1, retry_after="120") == 120.0

    def test_retry_after_may_exceed_max_delay(self):
        assert RetryPolicy(max_delay=60.0).delay(1, retry_after="3600") == 3600.0

    def test_retry_after_http_date(self):
        assert RetryPolicy().delay(1, retry_after="Wed, 21 Oct 2026 07:28:00 GMT", now=NOW) == pytest.approx(1680.0)

    def test_retry_after_date_in_past(self):
        assert RetryPolicy().delay(1, retry_after="Wed, 21 Oct 2026 06:00:00 GMT", now=NOW) == 0.0

    @pytest.mark.parametrize("value", ["soon", "", "-5", "1.5e"])
    def test_unreadable_retry_after_ignored(self, value):
        p = RetryPolicy(base_delay=1.0, max_delay=60.0)
        assert p.delay(3, retry_after=value, now=NOW, rng=TopRng()) == 4.0

    @pytest.mark.parametrize("attempt", [0, -1])
    def test_attempt_below_one(self, attempt):
        with pytest.raises(ValueError):
            RetryPolicy().delay(attempt)
