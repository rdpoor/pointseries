"""One polite, synchronous HTTP client shared by every adapter.

``HttpClient`` puts the rate limiter, the retry policy and a timeout around
each GET, so adapters never handle any of that themselves. It is
synchronous: for tens of sites at a few requests a second, a small thread
pool (``get_many``) is simpler to test and debug than async code.

Three rules hold for every request:

* Certificate checks are always on. There is no switch to turn them off.
* Every request has a timeout.
* Secrets (API keys, tokens) go in ``secret_params``. They are sent, but
  never appear in errors, logs, cache keys or provenance.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import httpx

from pointseries.ratelimit import RateLimiter
from pointseries.retry import RetryPolicy


class FetchError(RuntimeError):
    """A request that failed for good.

    Attributes:
        url: The URL with its non-secret query parameters. Secret values are
            replaced by ``"***"``.
        status: The last HTTP status received, or ``None`` if the server
            never answered.
        attempts: How many tries were made.
        reason: One line saying why it stopped, such as
            ``"HTTP 404"``, ``"5 attempts exhausted"`` or
            ``"Retry-After 3600s exceeds max_delay 60s"``.
    """

    def __init__(self, url: str, status: int | None, attempts: int, reason: str) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class Call:
    """One GET for ``HttpClient.get_many``; fields as in ``HttpClient.get``."""

    url: str
    params: Mapping[str, str] = field(default_factory=dict)
    secret_params: Mapping[str, str] = field(default_factory=dict)
    limiter: RateLimiter | None = None
    policy: RetryPolicy | None = None
    cost: float = 1.0


class HttpClient:
    """Rate-limited, retrying GETs over one connection pool."""

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create a client.

        Args:
            timeout: Seconds allowed for each try (connect, read, write and
                pool combined, as httpx counts them).
            transport: Replaces the network, for tests. ``None`` uses the
                real network.
            sleep: Used to wait between retries. Tests pass a fake.

        Every request sends ``User-Agent: pointseries/<version>``.
        """
        raise NotImplementedError

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        secret_params: Mapping[str, str] | None = None,
        limiter: RateLimiter | None = None,
        policy: RetryPolicy | None = None,
        cost: float = 1.0,
    ) -> bytes:
        """GET ``url`` and return the response body unchanged.

        Before every try, retries included, takes ``cost`` units from
        ``limiter``, because the server counts retries too. A 2xx response
        returns its body. Any other outcome goes to ``policy`` (default:
        ``RetryPolicy()``): a retryable failure waits ``policy.delay`` and
        tries again, up to ``policy.attempts`` tries in all.

        Raises:
            FetchError: On a non-retryable status, when attempts run out, or
                when a ``Retry-After`` exceeds ``policy.max_delay``.
            pointseries.ratelimit.WaitTooLong: If the limiter would make the
                call wait longer than its ``max_wait``. Not wrapped, so the
                caller can tell "out of allowance" from "server failed".
        """
        raise NotImplementedError

    def get_many(self, calls: Sequence[Call], *, max_workers: int = 4) -> list[bytes | Exception]:
        """Run several GETs on a small thread pool.

        Returns one entry per call, in the order given: the body on success,
        or the exception (``FetchError`` or ``WaitTooLong``) on failure. One
        failure does not stop the others.

        Raises:
            ValueError: If ``max_workers`` is below 1.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Close the connection pool. Safe to call twice."""
        raise NotImplementedError

    def __enter__(self) -> HttpClient:
        """Return the client itself, for ``with HttpClient() as http:``."""
        raise NotImplementedError

    def __exit__(self, *exc: object) -> None:
        """Close the client on leaving the ``with`` block."""
        raise NotImplementedError
