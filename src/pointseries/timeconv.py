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

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

import pandas as pd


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
        raise NotImplementedError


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
    raise NotImplementedError


def on_grid(time: pd.Timestamp, interval: timedelta, utc_offset: timedelta = timedelta(0)) -> bool:
    """True if ``time`` is a whole number of ``interval`` steps after the grid's origin.

    The origin is midnight, 1 January 1970, on the clock ``utc_offset`` from
    UTC: 1970-01-01 00:00 UTC minus ``utc_offset``. With ``utc_offset`` of
    six hours and a one-day interval, 18:00 UTC is on the grid and 00:00
    UTC is not. Steps may fall before the origin as well as after it.

    Raises:
        ValueError: If ``time`` is naive or ``interval`` is not positive.
    """
    raise NotImplementedError


def floor_to_grid(time: pd.Timestamp, interval: timedelta, utc_offset: timedelta = timedelta(0)) -> pd.Timestamp:
    """Return the latest grid timestamp at or before ``time``, in UTC.

    The grid is the one ``on_grid`` describes. A time already on the grid
    comes back unchanged.

    Raises:
        ValueError: If ``time`` is naive or ``interval`` is not positive.
    """
    raise NotImplementedError


def ceil_to_grid(time: pd.Timestamp, interval: timedelta, utc_offset: timedelta = timedelta(0)) -> pd.Timestamp:
    """Return the earliest grid timestamp at or after ``time``, in UTC.

    The grid is the one ``on_grid`` describes. A time already on the grid
    comes back unchanged.

    Raises:
        ValueError: If ``time`` is naive or ``interval`` is not positive.
    """
    raise NotImplementedError


def iso_offset(value: timedelta) -> str:
    """Write a UTC offset as ISO 8601 ``±HH:MM``, for provenance records.

    Six hours is ``"+06:00"``, minus five hours ``"-05:00"``, five hours 45
    minutes ``"+05:45"``, and zero ``"+00:00"``.

    Raises:
        ValueError: If ``value`` is not a whole number of minutes or lies
            outside -14 to +14 hours.
    """
    raise NotImplementedError


def iso_duration(value: timedelta) -> str:
    """Write a duration as a short ISO 8601 string, for provenance records.

    Whole days use ``D``; the rest uses ``H``, ``M`` and ``S``, leaving out
    zero parts: one hour is ``"PT1H"``, 30 minutes ``"PT30M"``, one day
    ``"P1D"``, a day and two hours ``"P1DT2H"``, and zero ``"PT0S"``.

    Raises:
        ValueError: If ``value`` is negative or not a whole number of
            seconds.
    """
    raise NotImplementedError


def parse_duration(text: str) -> timedelta:
    """Read a duration written as ``iso_duration`` writes it.

    Accepts days, hours, minutes and whole seconds, such as ``"PT90M"`` or
    ``"P2DT6H"``. ``parse_duration(iso_duration(d)) == d``.

    Raises:
        ValueError: For anything else, including years, months and weeks,
            whose length in seconds is not fixed.
    """
    raise NotImplementedError
