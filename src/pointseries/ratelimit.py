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

import json
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

_EPS = 1e-9


class RateLimitError(RuntimeError):
    """Base class for rate-limit errors."""


class WaitTooLong(RateLimitError):
    """Raised instead of sleeping when the next call would wait too long.

    Attributes:
        wait_seconds: How long the call would have had to wait.
        window: The window that ran out of room.
    """

    def __init__(self, wait_seconds: float, window: Window) -> None:
        self.wait_seconds = wait_seconds
        self.window = window
        super().__init__(
            f"the next call would wait {wait_seconds:.0f} s for the window of "
            f"{window.limit:g} calls per {window.period}"
        )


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
        if not self.limit > 0:
            raise ValueError(f"window limit must be positive, got {self.limit}")
        if not self.period > timedelta(0):
            raise ValueError(f"window period must be positive, got {self.period}")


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
        self.name = name
        self.windows = tuple(windows)
        self.max_wait = max_wait
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._state_path = Path(state_path) if state_path is not None else None
        self._horizon = max((w.period.total_seconds() for w in self.windows), default=0.0)
        self._log: list[tuple[float, float]] = []
        if self._state_path is not None and self._state_path.exists():
            self._log = self._load(self._state_path)
            self._prune(self._clock())

    def would_wait(self, cost: float = 1.0) -> float:
        """Return the seconds a call of this cost would wait now; 0 if none.

        Changes nothing.

        Raises:
            ValueError: If ``cost`` is not positive or exceeds the limit of
                any window, since such a call could never go through.
        """
        with self._lock:
            return self._wait_for(cost, self._clock())[0]

    def acquire(self, cost: float = 1.0) -> float:
        """Wait until a call of this cost fits every window, then record it.

        Returns:
            The seconds spent waiting.

        Raises:
            ValueError: As ``would_wait`` does.
            WaitTooLong: If the wait would exceed ``max_wait``. Nothing is
                recorded.
        """
        waited = 0.0
        with self._lock:
            while True:
                now = self._clock()
                wait, window = self._wait_for(cost, now)
                if wait <= _EPS:
                    break
                if window is not None and wait > self.max_wait + _EPS:
                    raise WaitTooLong(wait, window)
                self._sleep(wait)
                waited += wait
            self._prune(now)
            self._log.append((now, float(cost)))
            self._save()
        return waited

    def remaining(self) -> dict[Window, float]:
        """Return the unused call units in each window right now."""
        with self._lock:
            now = self._clock()
            return {w: w.limit - self._used(w, now) for w in self.windows}

    def _used(self, window: Window, now: float) -> float:
        """Call units recorded inside ``window`` as of ``now``."""
        start = now - window.period.total_seconds()
        return sum(cost for at, cost in self._log if at > start)

    def _wait_for(self, cost: float, now: float) -> tuple[float, Window | None]:
        """Seconds until a call of ``cost`` fits every window, and the window that sets it."""
        if not cost > 0:
            raise ValueError(f"cost must be positive, got {cost}")
        for w in self.windows:
            if cost > w.limit + _EPS:
                raise ValueError(f"{self.name}: a call costing {cost} can never fit {w.limit:g} per {w.period}")
        longest, which = 0.0, None
        for w in self.windows:
            period = w.period.total_seconds()
            inside = sorted((at, c) for at, c in self._log if at > now - period)
            used = sum(c for _, c in inside)
            wait = 0.0
            for at, c in inside:
                if used + cost <= w.limit + _EPS:
                    break
                used -= c
                wait = at + period - now
            if wait > longest:
                longest, which = wait, w
        return longest, which

    def _prune(self, now: float) -> None:
        """Forget calls older than the longest window."""
        self._log = [(at, c) for at, c in self._log if at > now - self._horizon]

    def _save(self) -> None:
        """Write the call log to the state file, if there is one."""
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_name(self._state_path.name + ".tmp")
        tmp.write_text(json.dumps({"name": self.name, "calls": self._log}))
        os.replace(tmp, self._state_path)

    @staticmethod
    def _load(path: Path) -> list[tuple[float, float]]:
        """Read a call log written by ``_save``."""
        try:
            doc = json.loads(path.read_text())
            calls = doc["calls"]
            if not isinstance(calls, list):
                raise TypeError("calls is not a list")
            return [(float(at), float(cost)) for at, cost in calls]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path} is not a rate-limit call log: {exc}") from exc
