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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import Self
from urllib.parse import urlencode

import httpx

from pointseries.ratelimit import RateLimiter, WaitTooLong
from pointseries.retry import RetryPolicy


def _user_agent() -> str:
    try:
        return f"pointseries/{version('pointseries')}"
    except PackageNotFoundError:
        return "pointseries/0+unknown"


def _masked_url(url: str, params: Mapping[str, str], secret_params: Mapping[str, str]) -> str:
    """The URL with its query, secret values replaced by ``***``."""
    pairs = [(k, str(v)) for k, v in params.items()] + [(k, "***") for k in secret_params]
    if not pairs:
        return url
    return f"{url}{'&' if '?' in url else '?'}{urlencode(pairs, safe='*,:')}"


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
        self.url = url
        self.status = status
        self.attempts = attempts
        self.reason = reason
        super().__init__(f"GET {url} failed after {attempts} attempt(s): {reason}")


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
        self._sleep = sleep
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout),
            transport=transport,
            headers={"User-Agent": _user_agent()},
            follow_redirects=True,
        )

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
        returns its body; redirects are followed first. Any other outcome
        goes to ``policy`` (default:
        ``RetryPolicy()``): a retryable failure waits ``policy.delay`` and
        tries again, up to ``policy.attempts`` tries in all.

        Raises:
            FetchError: On a non-retryable status, when attempts run out, or
                when a ``Retry-After`` exceeds ``policy.max_delay``.
            pointseries.ratelimit.WaitTooLong: If the limiter would make the
                call wait longer than its ``max_wait``. Not wrapped, so the
                caller can tell "out of allowance" from "server failed".
        """
        params = dict(params or {})
        secret_params = dict(secret_params or {})
        policy = policy or RetryPolicy()
        shown = _masked_url(url, params, secret_params)
        query = {**params, **secret_params}
        status: int | None = None
        last = ""
        for attempt in range(1, policy.attempts + 1):
            if limiter is not None:
                limiter.acquire(cost)
            retry_after = None
            try:
                response = self._client.get(url, params=query)
            except httpx.HTTPError as exc:
                status, last = None, type(exc).__name__
                if not policy.should_retry(error=exc):
                    raise FetchError(shown, None, attempt, last) from None
            else:
                if response.is_success:
                    return response.content
                status, last = response.status_code, f"HTTP {response.status_code}"
                if not policy.should_retry(response=response):
                    raise FetchError(shown, status, attempt, last)
                retry_after = response.headers.get("Retry-After")
            if attempt == policy.attempts:
                break
            wait = policy.delay(attempt, retry_after=retry_after)
            if wait > policy.max_delay:
                raise FetchError(
                    shown, status, attempt, f"Retry-After {wait:g}s exceeds max_delay {policy.max_delay:g}s"
                )
            self._sleep(wait)
        raise FetchError(shown, status, policy.attempts, f"{policy.attempts} attempts exhausted (last: {last})")

    def get_many(self, calls: Sequence[Call], *, max_workers: int = 4) -> list[bytes | Exception]:
        """Run several GETs on a small thread pool.

        Returns one entry per call, in the order given: the body on success,
        or the exception (``FetchError`` or ``WaitTooLong``) on failure. One
        failure does not stop the others.

        Raises:
            ValueError: If ``max_workers`` is below 1.
        """
        if max_workers < 1:
            raise ValueError(f"max_workers must be at least 1, got {max_workers}")

        def run(call: Call) -> bytes | Exception:
            try:
                return self.get(
                    call.url,
                    params=call.params,
                    secret_params=call.secret_params,
                    limiter=call.limiter,
                    policy=call.policy,
                    cost=call.cost,
                )
            except (FetchError, WaitTooLong) as exc:
                return exc

        if not calls:
            return []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(run, calls))

    def close(self) -> None:
        """Close the connection pool. Safe to call twice."""
        self._client.close()

    def __enter__(self) -> Self:
        """Return the client itself, for ``with HttpClient() as http:``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the client on leaving the ``with`` block."""
        self.close()
