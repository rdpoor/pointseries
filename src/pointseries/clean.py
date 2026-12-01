"""Cleaning steps for one series: regular steps, checks, gap filling, resampling.

Every function takes a canonical table holding a single series (one
dataset, one site, one variable) and returns a new table plus a
``pointseries.provenance.Step`` describing what it did. Inputs are never
modified. The caller appends each step to the series' manifest, so the
manifest lists every change in order.

Three rules hold throughout:

* **Flag, never delete.** A suspect value keeps its number and gains a flag.
* **Every changed value is flagged.** Filled values carry ``filled`` or
  ``climatology``; the original ``missing`` rows are not dropped.
* **Checks only make quality worse.** A check sets a row's quality to the
  worse of its current quality and the check's flag, so a ``filled`` value
  that is also out of range stays ``filled``. Fills touch only ``missing``
  rows, which become ``filled`` or ``climatology``.

Each ``Step.changed`` counts the rows whose value or quality that call
changed, so running a check twice records zero the second time.

Nothing here assumes an interval: a series may step every 15 minutes,
every hour or every day. Functions that build or read a grid take its
``interval`` and the ``utc_offset`` of its clock, as
``pointseries.timeconv.on_grid`` describes.

Durations in ``Step.params`` are ISO 8601 strings made by
``pointseries.timeconv.iso_duration``, such as ``"PT15M"`` or ``"P1D"``,
and UTC offsets are strings made by ``pointseries.timeconv.iso_offset``,
such as ``"+06:00"``.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from pointseries.provenance import Step
from pointseries.variables import Kind


class DuplicateTimestamps(ValueError):
    """Raised when one timestamp carries two different values.

    Attributes:
        times: The offending timestamps, sorted.
    """

    def __init__(self, times: list[pd.Timestamp]) -> None:
        raise NotImplementedError


def regularize(
    frame: pd.DataFrame,
    interval: timedelta,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    utc_offset: timedelta = timedelta(0),
) -> tuple[pd.DataFrame, Step]:
    """Put a series on a regular grid with one row per interval.

    The grid runs from ``start`` (default: the first timestamp in
    ``frame``) up to but not including ``end`` (default: one interval after
    the last timestamp), in steps of ``interval``. Passing the span that
    was asked of the source means intervals it skipped at either end get
    rows too. Rows that repeat a timestamp with the same value collapse to one,
    keeping the worse quality; two NaN values count as the same. Grid
    timestamps with no row get one with ``value`` NaN and quality
    ``missing``, copying ``site``, ``variable``, ``unit`` and
    ``dataset_id`` from the frame.

    An empty ``frame`` is returned unchanged with ``changed=0``, since there
    is no series to copy those columns from.

    Returns:
        The regular table, sorted by time, and ``Step("regularize",
        {"interval": ..., "utc_offset": ...}, changed=<rows added>)``.

    Raises:
        DuplicateTimestamps: If a timestamp repeats with different values.
        ValueError: If any timestamp, ``start`` or ``end`` is off the grid
            of ``interval`` on the clock ``utc_offset`` from UTC (so an
            hourly UTC series must sit on the hour, and a daily series of
            Bhutan local days at 18:00 UTC); a row lies outside ``[start,
            end)``; ``start`` is not before ``end``; or ``frame`` holds more
            than one series.
    """
    raise NotImplementedError


def check_range(frame: pd.DataFrame, valid_range: tuple[float, float]) -> tuple[pd.DataFrame, Step]:
    """Flag values outside ``[low, high]`` as ``suspect_range``.

    Bounds are inclusive. NaN values are left alone.

    Returns:
        The flagged table and ``Step("check_range", {"low": low, "high":
        high}, changed=<rows whose quality changed>)``.
    """
    raise NotImplementedError


def check_step_change(
    frame: pd.DataFrame, max_change: float, interval: timedelta
) -> tuple[pd.DataFrame, Step]:
    """Flag values that jump implausibly from the previous value.

    ``max_change`` is the largest believable change from one value to the
    next at this ``interval``, used as it is: it is not scaled, because how
    far a value can move over a day bears no fixed ratio to how far it can
    move over an hour. Each row is compared with the row one ``interval``
    earlier; a value whose absolute difference from it exceeds
    ``max_change`` is flagged ``suspect_step``, and the earlier value is
    not. A row with no row one interval earlier, or with NaN on either
    side, is skipped, so the series need not be regular.

    Returns:
        The flagged table and ``Step("check_step_change", {"max_change":
        max_change, "interval": ...}, changed=<rows whose quality
        changed>)``.
    """
    raise NotImplementedError


def fill_gaps(frame: pd.DataFrame, max_gap: timedelta, interval: timedelta) -> tuple[pd.DataFrame, Step]:
    """Interpolate short runs of missing values.

    A run of consecutive ``missing`` rows is filled by straight-line
    interpolation between the values on either side when the run spans at
    most ``max_gap`` (run length times ``interval``). Filled rows get
    quality ``filled``. Longer runs, and runs at either end of the series,
    stay ``missing``. ``max_gap`` of zero fills nothing. The value on each
    side may carry any quality other than ``missing``.

    The same rule applies to every kind of variable. For sums such as
    rainfall that is an approximation, and the ``filled`` flag says so.

    Returns:
        The filled table and ``Step("fill_gaps", {"max_gap": ...,
        "interval": ...}, changed=<rows filled>)``.

    Raises:
        ValueError: If ``frame`` is not regular: its timestamps are not
            consecutive steps of ``interval``.
    """
    raise NotImplementedError


def fill_climatology(
    frame: pd.DataFrame, *, min_years: int = 3, utc_offset: timedelta = timedelta(0)
) -> tuple[pd.DataFrame, Step]:
    """Fill remaining missing values from the average of other years.

    Each ``missing`` row gets the mean of the ``ok`` values at the same
    calendar month and time of day in every year of ``frame``, provided at
    least ``min_years`` distinct years contribute; otherwise it stays
    ``missing``. Filled rows get quality ``climatology``.

    Month, time of day and year are read on the clock ``utc_offset`` from
    UTC, so a daily series of Bhutan local days, stored at 18:00 UTC, keeps
    1 February in February. Time of day is exact to the minute: a 15-minute
    series groups each quarter hour on its own, and a daily series has one
    group per month.

    Returns:
        The filled table and ``Step("fill_climatology", {"min_years":
        min_years, "utc_offset": ...}, changed=<rows filled>)``.

    Raises:
        ValueError: If ``min_years`` is below 1.
    """
    raise NotImplementedError


def resample(
    frame: pd.DataFrame,
    interval: timedelta,
    target: timedelta,
    kind: Kind,
    *,
    utc_offset: timedelta = timedelta(0),
) -> tuple[pd.DataFrame, Step]:
    """Change a regular series from ``interval`` to ``target`` steps.

    By kind:

    * ``Kind.SUM``: each target interval holds the total of the intervals
      inside it. Only coarsening is allowed.
    * ``Kind.MEAN``: each target interval holds the duration-weighted mean
      of the intervals inside it. Only coarsening is allowed.
    * ``Kind.INSTANTANEOUS``: each target timestamp holds the value at that
      instant: the stored value if one sits there, otherwise linear
      interpolation between the nearest values on either side. Works in
      both directions.

    Target timestamps lie on the grid of ``target`` on the clock
    ``utc_offset`` from UTC, so 15-minute or hourly UTC data can become
    daily totals for Bhutan local days with ``utc_offset`` of six hours.
    ``target`` may equal ``interval`` with another clock, which moves an
    instantaneous series to a new grid.

    Sums and means are never split: every boundary of the target grid must
    be a boundary of the input grid, so each target interval holds whole
    input intervals. That needs ``target`` to be a whole multiple of
    ``interval`` and the two grids to line up. 105-minute data can become
    weekly (96 intervals a week) but not daily (13.7 a day). For sums and
    means the input covers
    ``[first, last + interval)``, and every target interval that overlaps
    it gets a row: ``missing`` with NaN if any input row inside it is
    ``missing`` or it reaches outside the input; otherwise the worst
    quality of its inputs. For instantaneous values the input covers
    ``[first, last]`` and every target timestamp inside it gets a row; an
    interpolated value takes the worse quality of its two neighbours, and
    is ``missing`` if either neighbour is.

    Returns:
        The resampled table and ``Step("resample", {"from": ..., "to": ...,
        "kind": ..., "utc_offset": ...}, changed=<rows in output>)``.

    Raises:
        ValueError: For a sum or mean when ``target`` is not a whole multiple
            of ``interval``, including any refinement (105 minutes to one
            day), or when a target timestamp would fall inside an input
            interval rather than at its start (daily totals at +05:45 cannot
            be made from hourly UTC data); or if ``frame`` is not regular.
    """
    raise NotImplementedError
