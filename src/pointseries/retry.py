"""When to retry a failed request, and how long to wait first.

Each adapter carries its own ``RetryPolicy``, so a slow government server
and a fast commercial API need not share settings. ``HttpClient`` applies
the policy; this module only decides.

What retries: HTTP 429 and the 5xx statuses listed in the policy, plus
timeouts and dropped connections. Anything else, such as a 400 for a bad
parameter or a 401 for a wrong key, fails at once: asking again will not
fix it.

How long to wait: if the server sent ``Retry-After``, that value, because
the server knows its own state. Otherwise exponential backoff with full
jitter: a random delay between 0 and ``base_delay * 2 ** (attempt - 1)``,
capped at ``max_delay``.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

_SECONDS = re.compile(r"\d+\Z")


def _read_retry_after(value: str, now: datetime | None) -> float | None:
    """Seconds named by a ``Retry-After`` header, or None if unreadable."""
    value = value.strip()
    if _SECONDS.match(value):
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    now = now or datetime.now(UTC)
    return max(0.0, (when - now).total_seconds())


@dataclass(frozen=True)
class RetryPolicy:
    """Retry settings for one source.

    Attributes:
        attempts: Total tries, including the first. 1 means never retry.
        base_delay: Seconds; the backoff ceiling for the first retry.
        max_delay: Seconds; no single wait exceeds this. A ``Retry-After``
            longer than this makes ``HttpClient`` give up rather than wait.
        retry_statuses: HTTP statuses worth retrying.

    Raises:
        ValueError: On construction, if ``attempts`` is below 1, either
            delay is negative, or ``base_delay`` exceeds ``max_delay``.
    """

    attempts: int = 5
    base_delay: float = 1.0
    max_delay: float = 60.0
    retry_statuses: frozenset[int] = field(
        default_factory=lambda: frozenset({429, 500, 502, 503, 504})
    )

    def __post_init__(self) -> None:
        """Validate the fields as the class docstring describes."""
        if self.attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {self.attempts}")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("delays must not be negative")
        if self.base_delay > self.max_delay:
            raise ValueError(f"base_delay {self.base_delay} exceeds max_delay {self.max_delay}")
        object.__setattr__(self, "retry_statuses", frozenset(self.retry_statuses))

    def should_retry(
        self,
        *,
        response: httpx.Response | None = None,
        error: Exception | None = None,
    ) -> bool:
        """Decide whether a failed try is worth repeating.

        Pass exactly one of ``response`` (the server answered) or ``error``
        (it did not). Retries a response whose status is in
        ``retry_statuses``, and an error that is an ``httpx.TimeoutException``
        or ``httpx.TransportError``. A successful (2xx) response is never
        retried.

        Raises:
            ValueError: If both or neither argument is given.
        """
        if (response is None) == (error is None):
            raise ValueError("pass exactly one of response or error")
        if response is not None:
            return not response.is_success and response.status_code in self.retry_statuses
        return isinstance(error, (httpx.TimeoutException, httpx.TransportError))

    def delay(
        self,
        attempt: int,
        *,
        retry_after: str | None = None,
        now: datetime | None = None,
        rng: random.Random | None = None,
    ) -> float:
        """Return the seconds to wait before retry number ``attempt``.

        Args:
            attempt: 1 for the first retry, 2 for the second, and so on.
            retry_after: The response's ``Retry-After`` header, if any. Either
                whole seconds (``"120"``) or an HTTP date
                (``"Wed, 21 Oct 2026 07:28:00 GMT"``). A date in the past
                means 0. An unreadable value is ignored.
            now: The current time, used to read an HTTP date. Defaults to
                the system clock in UTC.
            rng: Source of jitter. Defaults to the ``random`` module.

        Returns:
            The ``Retry-After`` seconds if readable, which may exceed
            ``max_delay``; otherwise the jittered backoff, never above
            ``max_delay``.

        Raises:
            ValueError: If ``attempt`` is below 1.
        """
        if attempt < 1:
            raise ValueError(f"attempt must be at least 1, got {attempt}")
        if retry_after is not None:
            seconds = _read_retry_after(retry_after, now)
            if seconds is not None:
                return seconds
        exponent = min(attempt - 1, 1023)
        ceiling = min(self.max_delay, self.base_delay * 2.0**exponent)
        return (rng or random).uniform(0.0, ceiling)
