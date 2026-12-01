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
from dataclasses import dataclass, field
from datetime import datetime

import httpx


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
        raise NotImplementedError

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
        raise NotImplementedError
