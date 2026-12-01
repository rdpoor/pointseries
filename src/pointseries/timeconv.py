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

    Attributes:
        utc_offset: Fixed offset of the source's naive timestamps from UTC.
            ``timedelta(0)`` for UTC; ``timedelta(hours=6)`` for Bhutan
            standard time. Must be a whole number of minutes between -14 and
            +14 hours.
        label: Whether a timestamp marks the start of its interval, the end,
            or an instant.
        step: Interval length, such as one hour. Must be positive.

    Raises:
        TimeConventionError: On construction, if any field breaks the rules
            above.
    """

    utc_offset: timedelta = timedelta(0)
    label: Label = Label.START
    step: timedelta = timedelta(hours=1)

    def __post_init__(self) -> None:
        """Validate the fields as the class docstring describes."""

    def to_utc_start(self, times: pd.DatetimeIndex | pd.Series) -> pd.DatetimeIndex:
        """Convert source timestamps to canonical UTC timestamps.

        Naive timestamps are read as ``utc_offset`` from UTC. Timezone-aware
        timestamps are converted to UTC from their own zone, and
        ``utc_offset`` is ignored for them.

        Then, for ``Label.END``, one ``step`` is subtracted, so a value
        labelled 11:00 for the hour 10:00 to 11:00 lands on 10:00.
        ``Label.START`` and ``Label.INSTANT`` timestamps keep their instant.

        Returns:
            A ``DatetimeIndex`` in UTC, same length and order as ``times``.
        """
        raise NotImplementedError


def parse_utc(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Turn a user-supplied time into a UTC ``Timestamp``.

    Accepts:

    * a timezone-aware ``datetime`` or ``Timestamp``, converted to UTC;
    * a date string ``"YYYY-MM-DD"``, read as midnight UTC on that date;
    * an ISO 8601 string with an explicit offset or ``Z``, such as
      ``"2024-03-01T06:00+06:00"``.

    Raises:
        TimeConventionError: For a naive ``datetime`` or ``Timestamp``, or a
            string with a time of day but no offset. Guessing the zone of a
            naive time is how a whole dataset ends up six hours off.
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
