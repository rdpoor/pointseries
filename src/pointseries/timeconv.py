"""Time conventions: turning a source's timestamps into UTC interval starts.

Every stored timestamp in pointseries is a UTC instant. For interval
variables (means and sums) it marks the start of the interval: the value
labelled 10:00 covers 10:00 to 11:00. For instantaneous variables it marks
the moment of the reading.

Sources differ. ERA5 labels accumulations at the end of the hour. NSRDB
can return local standard time, a fixed offset with no daylight saving.
EIA-930 labels hourly demand at the end of the hour. Each adapter declares
its convention, and ``TimeConvention.to_utc_start`` does the conversion in
one place.

Local time is always a fixed offset here. Daylight-saving zones are never
used to read source timestamps, because a source that reports "local
standard time" does not shift in summer.

Intervals can be any fixed length: 15 minutes, an hour, a day, a week.
Calendar months and years are not fixed lengths and are not supported.
Every series sits on a grid: whole steps of its interval counted from
midnight, 1 January 1970, on a clock a fixed offset from UTC (see
``on_grid``). An hourly UTC source sits on the hour. Daily totals for local
days in Bhutan (UTC+6) start at local midnight, which is 18:00 UTC the day
before. Hourly readings in Nepal time (UTC+5:45) sit at a quarter past each
UTC hour. An interval that does not divide a day, such as 105 minutes, is
counted from the same origin, so its grid drifts through the hours of the
day and lines up with midnight again only every 7 days (96 intervals).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

import pandas as pd

TIME_UNIT = "us"
"""Resolution of every stored timestamp: microseconds, pandas' own default."""

_MAX_OFFSET = timedelta(hours=14)
_DATE_ONLY = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_OFFSET = re.compile(r"([+-])([0-9]{2}):([0-5][0-9])")
_DURATION = re.compile(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?\Z")
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def _check_offset(value: object) -> str | None:
    """Return why ``value`` is not a valid UTC offset, or None if it is."""
    if not isinstance(value, timedelta):
        return f"utc_offset must be a timedelta, not {type(value).__name__}"
    if value % timedelta(minutes=1):
        return f"utc_offset {value} is not a whole number of minutes"
    if abs(value) > _MAX_OFFSET:
        return f"utc_offset {value} is outside -14 to +14 hours"
    return None


def _check_interval(interval: object) -> timedelta:
    """Return ``interval`` as a timedelta, or raise ValueError if it is not positive."""
    if isinstance(interval, pd.Timedelta):
        interval = interval.to_pytimedelta()
    if not isinstance(interval, timedelta) or interval <= timedelta(0):
        raise ValueError(f"interval must be a positive timedelta, got {interval!r}")
    return interval


def _aware_utc(time: pd.Timestamp | datetime) -> pd.Timestamp:
    """Return ``time`` as a UTC Timestamp, or raise ValueError if it is naive."""
    time = pd.Timestamp(time)
    if time.tz is None:
        raise ValueError(f"time {time} has no time zone; grid times must be timezone-aware")
    return time.tz_convert("UTC")


class TimeConventionError(ValueError):
    """Raised for an invalid convention or an ambiguous timestamp."""


class Label(StrEnum):
    """Which point of its interval a source's timestamp marks."""

    START = "start"
    END = "end"
    INSTANT = "instant"


@dataclass(frozen=True)
class TimeConvention:
    """How one source labels its timestamps.

    The interval length is not part of the convention: it belongs to the
    adapter, which passes it to ``to_utc_start``.

    Attributes:
        utc_offset: Fixed offset of the source's clock from UTC.
            ``timedelta(0)`` for UTC; ``timedelta(hours=6)`` for Bhutan
            standard time. Must be a whole number of minutes between -14 and
            +14 hours. It also sets the clock of the source's grid.
        label: Whether a timestamp marks the start of its interval, the end,
            or an instant.

    Raises:
        TimeConventionError: On construction, if any field breaks the rules
            above.
    """

    utc_offset: timedelta = timedelta(0)
    label: Label = Label.START

    def __post_init__(self) -> None:
        """Validate the fields as the class docstring describes."""
        problem = _check_offset(self.utc_offset)
        if problem:
            raise TimeConventionError(problem)
        try:
            object.__setattr__(self, "label", Label(self.label))
        except ValueError as exc:
            raise TimeConventionError(f"unknown label {self.label!r}") from exc

    def to_utc_start(self, times: pd.DatetimeIndex | pd.Series, interval: timedelta) -> pd.DatetimeIndex:
        """Convert source timestamps to canonical UTC timestamps.

        Naive timestamps are read as ``utc_offset`` from UTC. Timezone-aware
        timestamps are converted to UTC from their own zone, and
        ``utc_offset`` is ignored for them.

        Then, for ``Label.END``, one ``interval`` is subtracted, so a value
        labelled 11:00 for the hour 10:00 to 11:00 lands on 10:00, and a
        daily total labelled 2 January lands on 1 January.
        ``Label.START`` and ``Label.INSTANT`` timestamps keep their instant.

        Returns:
            A ``DatetimeIndex`` in UTC, same length and order as ``times``.

        Raises:
            TimeConventionError: If ``interval`` is not positive.
        """
        try:
            interval = _check_interval(interval)
        except ValueError as exc:
            raise TimeConventionError(str(exc)) from exc
        index = pd.DatetimeIndex(times)
        if index.tz is None:
            index = (index - self.utc_offset).tz_localize("UTC")
        else:
            index = index.tz_convert("UTC")
        if self.label is Label.END:
            index = index - interval
        return index.as_unit(TIME_UNIT)


def parse_utc(value: str | datetime | pd.Timestamp, utc_offset: timedelta = timedelta(0)) -> pd.Timestamp:
    """Turn a user-supplied time into a UTC ``Timestamp``.

    Accepts:

    * a timezone-aware ``datetime`` or ``Timestamp``, converted to UTC;
    * a date string ``"YYYY-MM-DD"``, read as midnight on that date on the
      clock ``utc_offset`` from UTC: midnight UTC by default, 18:00 UTC the
      day before with ``utc_offset`` of six hours;
    * an ISO 8601 string with an explicit offset or ``Z``, such as
      ``"2024-03-01T06:00+06:00"``.

    ``utc_offset`` applies only to date strings; anything carrying its own
    zone or offset keeps it.

    Raises:
        TimeConventionError: For a naive ``datetime`` or ``Timestamp``, or a
            string with a time of day but no offset. Guessing the zone of a
            naive time is how a whole dataset ends up six hours off.
    """
    if isinstance(value, str):
        text = value.strip()
        if _DATE_ONLY.match(text):
            problem = _check_offset(utc_offset)
            if problem:
                raise TimeConventionError(problem)
            return (pd.Timestamp(text) - utc_offset).tz_localize("UTC").as_unit(TIME_UNIT)
        try:
            stamp = pd.Timestamp(text)
        except ValueError as exc:
            raise TimeConventionError(f"cannot read {value!r} as a time") from exc
    else:
        stamp = pd.Timestamp(value)
    if stamp.tz is None:
        raise TimeConventionError(
            f"{value!r} has a time of day but no time zone; give an offset such as "
            "'+06:00' or 'Z', or a timezone-aware datetime"
        )
    return stamp.tz_convert("UTC").as_unit(TIME_UNIT)


def on_grid(time: pd.Timestamp, interval: timedelta, utc_offset: timedelta = timedelta(0)) -> bool:
    """True if ``time`` is a whole number of ``interval`` steps after the grid's origin.

    The origin is midnight, 1 January 1970, on the clock ``utc_offset`` from
    UTC: 1970-01-01 00:00 UTC minus ``utc_offset``. With ``utc_offset`` of
    six hours and a one-day interval, 18:00 UTC is on the grid and 00:00
    UTC is not. Steps may fall before the origin as well as after it.

    Raises:
        ValueError: If ``time`` is naive or ``interval`` is not positive.
    """
    return floor_to_grid(time, interval, utc_offset) == _aware_utc(time)


def floor_to_grid(time: pd.Timestamp, interval: timedelta, utc_offset: timedelta = timedelta(0)) -> pd.Timestamp:
    """Return the latest grid timestamp at or before ``time``, in UTC.

    The grid is the one ``on_grid`` describes. A time already on the grid
    comes back unchanged.

    Raises:
        ValueError: If ``time`` is naive or ``interval`` is not positive.
    """
    interval = _check_interval(interval)
    time = _aware_utc(time)
    origin = _EPOCH - utc_offset
    steps = (time - origin) // pd.Timedelta(interval)
    return (origin + steps * pd.Timedelta(interval)).as_unit(TIME_UNIT)


def ceil_to_grid(time: pd.Timestamp, interval: timedelta, utc_offset: timedelta = timedelta(0)) -> pd.Timestamp:
    """Return the earliest grid timestamp at or after ``time``, in UTC.

    The grid is the one ``on_grid`` describes. A time already on the grid
    comes back unchanged.

    Raises:
        ValueError: If ``time`` is naive or ``interval`` is not positive.
    """
    lower = floor_to_grid(time, interval, utc_offset)
    if lower == _aware_utc(time):
        return lower
    return lower + pd.Timedelta(interval)


def iso_offset(value: timedelta) -> str:
    """Write a UTC offset as ISO 8601 ``±HH:MM``, for provenance records.

    Six hours is ``"+06:00"``, minus five hours ``"-05:00"``, five hours 45
    minutes ``"+05:45"``, and zero ``"+00:00"``.

    Raises:
        ValueError: If ``value`` is not a whole number of minutes or lies
            outside -14 to +14 hours.
    """
    problem = _check_offset(value)
    if problem:
        raise ValueError(problem)
    minutes = int(value.total_seconds()) // 60
    sign = "-" if minutes < 0 else "+"
    hours, mins = divmod(abs(minutes), 60)
    return f"{sign}{hours:02d}:{mins:02d}"


def parse_offset(text: str) -> timedelta:
    """Read a UTC offset written as ``iso_offset`` writes it.

    ``"+06:00"`` is six hours, ``"-03:30"`` minus three and a half hours.
    The sign and both two-digit fields are required.
    ``parse_offset(iso_offset(o)) == o``.

    Raises:
        ValueError: For any other text, or an offset outside -14 to +14
            hours.
    """
    match = _OFFSET.fullmatch(text) if isinstance(text, str) else None
    if not match:
        raise ValueError(f"cannot read UTC offset {text!r}; write it as '+06:00' or '-03:30'")
    sign, hours, minutes = match.groups()
    value = timedelta(hours=int(hours), minutes=int(minutes)) * (-1 if sign == "-" else 1)
    problem = _check_offset(value)
    if problem:
        raise ValueError(problem)
    return value


def iso_duration(value: timedelta) -> str:
    """Write a duration as a short ISO 8601 string, for provenance records.

    Whole days use ``D``; the rest uses ``H``, ``M`` and ``S``, leaving out
    zero parts: one hour is ``"PT1H"``, 30 minutes ``"PT30M"``, one day
    ``"P1D"``, a day and two hours ``"P1DT2H"``, and zero ``"PT0S"``.

    Raises:
        ValueError: If ``value`` is negative or not a whole number of
            seconds.
    """
    if value < timedelta(0):
        raise ValueError(f"duration {value} is negative")
    if value % timedelta(seconds=1):
        raise ValueError(f"duration {value} is not a whole number of seconds")
    days = value.days
    rest = value.seconds
    hours, rest = divmod(rest, 3600)
    minutes, seconds = divmod(rest, 60)
    text = "P" + (f"{days}D" if days else "")
    clock = "".join(f"{n}{u}" for n, u in ((hours, "H"), (minutes, "M"), (seconds, "S")) if n)
    if clock:
        text += "T" + clock
    return text if text != "P" else "PT0S"


def parse_duration(text: str) -> timedelta:
    """Read a duration written as ``iso_duration`` writes it.

    Accepts days, hours, minutes and whole seconds, such as ``"PT90M"`` or
    ``"P2DT6H"``. ``parse_duration(iso_duration(d)) == d``.

    Raises:
        ValueError: For anything else, including years, months and weeks,
            whose length in seconds is not fixed.
    """
    match = _DURATION.match(text) if isinstance(text, str) else None
    if not match or text in ("P", "PT") or text.endswith("T"):
        raise ValueError(
            f"cannot read duration {text!r}; use days, hours, minutes and whole seconds, such as 'PT1H' or 'P1DT6H'"
        )
    days, hours, minutes, seconds = (int(part) if part else 0 for part in match.groups())
    return timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
