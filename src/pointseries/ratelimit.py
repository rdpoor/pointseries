"""Rate limiting that honours every window a source declares.

Open-Meteo's free tier, for one, allows 600 calls a minute, 5,000 an hour
and 10,000 a day. A limiter that only paces calls evenly keeps the first
limit and breaks the other two. ``RateLimiter`` keeps a log of recent calls
and lets a call through only when every window has room.

Some sources count one request as more than one call. Open-Meteo counts a
request for more than 10 variables, or more than two weeks at one site, as
several calls, using fractions: 15 variables over two weeks is 1.5 calls.
``acquire`` therefore takes a ``cost``.

Long windows survive restarts. With a ``state_path``, the limiter saves its
log after every call, so a new process started the same afternoon still
knows how much of today's allowance is gone.

The limiter is thread-safe: several worker threads can share one.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path


class RateLimitError(RuntimeError):
    """Base class for rate-limit errors."""


class WaitTooLong(RateLimitError):
    """Raised instead of sleeping when the next call would wait too long.

    Attributes:
        wait_seconds: How long the call would have had to wait.
        window: The window that ran out of room.
    """

    def __init__(self, wait_seconds: float, window: Window) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class Window:
    """At most ``limit`` call units in any span of ``period``.

    Raises:
        ValueError: On construction, if ``limit`` or ``period`` is not
            positive.
    """

    limit: float
    period: timedelta

    def __post_init__(self) -> None:
        """Validate the fields as the class docstring describes."""


class RateLimiter:
    """Blocks each call until every window has room for it."""

    def __init__(
        self,
        name: str,
        windows: Sequence[Window],
        *,
        state_path: str | Path | None = None,
        max_wait: float = 60.0,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create a limiter.

        Args:
            name: Label for messages, usually the adapter name.
            windows: The limits to honour. An empty sequence means no limit.
            state_path: JSON file for the call log. If it exists, the log is
                loaded from it, dropping calls older than the longest
                window. If ``None``, the log lives in memory only.
            max_wait: The most seconds ``acquire`` will sleep. A longer wait
                raises ``WaitTooLong`` instead, so a script that has spent
                today's allowance stops at once rather than hanging until
                midnight.
            clock: Returns the current time in seconds. Tests pass a fake.
            sleep: Sleeps for the given seconds. Tests pass a fake.

        Raises:
            ValueError: If the state file exists but cannot be read as a
                call log. The file is left untouched.
        """
        raise NotImplementedError

    def would_wait(self, cost: float = 1.0) -> float:
        """Return the seconds a call of this cost would wait now; 0 if none.

        Changes nothing.

        Raises:
            ValueError: If ``cost`` is not positive or exceeds the limit of
                any window, since such a call could never go through.
        """
        raise NotImplementedError

    def acquire(self, cost: float = 1.0) -> float:
        """Wait until a call of this cost fits every window, then record it.

        Returns:
            The seconds spent waiting.

        Raises:
            ValueError: As ``would_wait`` does.
            WaitTooLong: If the wait would exceed ``max_wait``. Nothing is
                recorded.
        """
        raise NotImplementedError

    def remaining(self) -> dict[Window, float]:
        """Return the unused call units in each window right now."""
        raise NotImplementedError
