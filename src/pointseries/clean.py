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

import numpy as np
import pandas as pd

from pointseries.provenance import Step
from pointseries.schema import CANONICAL_COLUMNS, Quality
from pointseries.timeconv import (
    TIME_UNIT,
    ceil_to_grid,
    floor_to_grid,
    iso_duration,
    iso_offset,
    on_grid,
)
from pointseries.variables import Kind

_SEVERITY = {q.value: q.severity for q in Quality}
_BY_SEVERITY = np.array([q.value for q in Quality], dtype=object)
_SERIES_COLUMNS = ("site", "variable", "unit", "dataset_id")


def _check_one_series(frame: pd.DataFrame) -> None:
    """Raise ValueError unless ``frame`` holds at most one series."""
    if len(frame) and len(frame.drop_duplicates(["dataset_id", "site", "variable"])) > 1:
        raise ValueError("frame holds more than one series; clean one (dataset_id, site, variable) at a time")


def _times(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(frame["time_utc"]).tz_convert("UTC").as_unit(TIME_UNIT)


def _us(delta: timedelta) -> int:
    """A duration in whole microseconds."""
    return int(pd.Timedelta(delta) / pd.Timedelta(1, unit="us"))


def _off_grid(times: pd.DatetimeIndex, interval: timedelta, utc_offset: timedelta) -> np.ndarray:
    """Boolean mask of timestamps that are not on the grid ``on_grid`` describes."""
    origin = -_us(utc_offset)
    return (times.asi8 - origin) % _us(interval) != 0


def _aware(value: pd.Timestamp, name: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tz is None:
        raise ValueError(f"{name} {value} has no time zone")
    return stamp.tz_convert("UTC").as_unit(TIME_UNIT)


def _worse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise worse of two arrays of quality strings."""
    sa = np.array([_SEVERITY[q] for q in a], dtype=int)
    sb = np.array([_SEVERITY[q] for q in b], dtype=int)
    return _BY_SEVERITY[np.maximum(sa, sb)]


def _build(like: pd.DataFrame, times: pd.DatetimeIndex, values: np.ndarray, qualities: np.ndarray) -> pd.DataFrame:
    """A canonical table for the series in ``like`` with the given rows."""
    first = like.iloc[0]
    out = pd.DataFrame(
        {
            "time_utc": times.as_unit(TIME_UNIT),
            "site": first["site"],
            "variable": first["variable"],
            "value": np.asarray(values, dtype="float64"),
            "unit": first["unit"],
            "quality": np.asarray(qualities, dtype=object),
            "dataset_id": first["dataset_id"],
        }
    )
    for col in (*_SERIES_COLUMNS, "quality"):
        out[col] = out[col].astype(like[col].dtype if len(like) else "str")
    return out.loc[:, list(CANONICAL_COLUMNS)]


def _regular(frame: pd.DataFrame, interval: timedelta) -> pd.DataFrame:
    """``frame`` sorted by time; ValueError unless its times step by ``interval``."""
    _check_one_series(frame)
    out = frame.sort_values("time_utc", kind="stable").reset_index(drop=True)
    steps = np.diff(_times(out).asi8)
    if len(steps) and not np.all(steps == _us(interval)):
        raise ValueError(f"series is not regular: its timestamps are not consecutive steps of {interval}")
    return out


class DuplicateTimestamps(ValueError):
    """Raised when one timestamp carries two different values.

    Attributes:
        times: The offending timestamps, sorted.
    """

    def __init__(self, times: list[pd.Timestamp]) -> None:
        self.times = sorted(pd.Timestamp(t) for t in times)
        shown = ", ".join(str(t) for t in self.times[:5])
        more = f" and {len(self.times) - 5} more" if len(self.times) > 5 else ""
        super().__init__(f"timestamps repeat with different values: {shown}{more}")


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
    params = {"interval": iso_duration(interval), "utc_offset": iso_offset(utc_offset)}
    if pd.Timedelta(interval) <= pd.Timedelta(0):
        raise ValueError(f"interval must be positive, got {interval}")
    if len(frame) == 0:
        return frame.copy(), Step("regularize", params, 0)
    _check_one_series(frame)
    times = _times(frame)
    off = _off_grid(times, interval, utc_offset)
    if off.any():
        bad = list(times[off][:5])
        raise ValueError(
            f"timestamps off the {iso_duration(interval)} grid on the {iso_offset(utc_offset)} clock: {bad}"
        )
    start = _aware(start, "start") if start is not None else times.min()
    end = _aware(end, "end") if end is not None else times.max() + pd.Timedelta(interval)
    for name, value in (("start", start), ("end", end)):
        if not on_grid(value, interval, utc_offset):
            raise ValueError(f"{name} {value} is off the {iso_duration(interval)} grid on the {iso_offset(utc_offset)} clock")
    if not start < end:
        raise ValueError(f"start {start} must be before end {end}")
    outside = (times < start) | (times >= end)
    if outside.any():
        raise ValueError(f"rows lie outside [{start}, {end}): {list(times[outside][:5])}")

    work = frame.assign(time_utc=times).sort_values("time_utc", kind="stable").reset_index(drop=True)
    repeated = work["time_utc"].duplicated(keep=False)
    if repeated.any():
        groups = work[repeated].groupby("time_utc")["value"]
        distinct = groups.nunique(dropna=False)
        clash = distinct[distinct > 1]
        if len(clash):
            raise DuplicateTimestamps(list(clash.index))
        sev = work["quality"].map(_SEVERITY)
        keep = sev.groupby(work["time_utc"]).transform("max") == sev
        work = work[keep].drop_duplicates("time_utc", keep="first").reset_index(drop=True)

    full = pd.date_range(start, end, freq=pd.Timedelta(interval), inclusive="left").as_unit(TIME_UNIT)
    indexed = work.set_index("time_utc")
    values = indexed["value"].reindex(full).to_numpy(dtype="float64")
    quals = indexed["quality"].astype(object).reindex(full).to_numpy(dtype=object)
    quals = np.where(pd.isna(quals), Quality.MISSING.value, quals)
    out = _build(frame, full, values, quals)
    return out, Step("regularize", params, len(full) - len(work))


def check_range(frame: pd.DataFrame, valid_range: tuple[float, float]) -> tuple[pd.DataFrame, Step]:
    """Flag values outside ``[low, high]`` as ``suspect_range``.

    Bounds are inclusive. NaN values are left alone.

    Returns:
        The flagged table and ``Step("check_range", {"low": low, "high":
        high}, changed=<rows whose quality changed>)``.
    """
    low, high = valid_range
    values = frame["value"].to_numpy(dtype="float64")
    outside = ~np.isnan(values) & ((values < low) | (values > high))
    old = frame["quality"].astype(object).to_numpy()
    new = old.copy()
    new[outside] = _worse(old[outside], np.full(outside.sum(), Quality.SUSPECT_RANGE.value, dtype=object))
    out = frame.copy()
    out["quality"] = pd.Series(new, index=frame.index).astype(frame["quality"].dtype)
    changed = int((new != old).sum())
    return out, Step("check_range", {"low": float(low), "high": float(high)}, changed)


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
    side, is skipped, so the series need not be regular. Each pair is
    judged on its own, so a single spike flags both the spike and the value
    after it, where the series jumps back.

    Returns:
        The flagged table and ``Step("check_step_change", {"max_change":
        max_change, "interval": ...}, changed=<rows whose quality
        changed>)``.
    """
    _check_one_series(frame)
    times = _times(frame)
    values = frame["value"].to_numpy(dtype="float64")
    series = pd.Series(values, index=times)
    series = series[~series.index.duplicated(keep="first")]
    previous = series.reindex(times - pd.Timedelta(interval)).to_numpy(dtype="float64")
    jump = ~np.isnan(values) & ~np.isnan(previous) & (np.abs(values - previous) > max_change)
    old = frame["quality"].astype(object).to_numpy()
    new = old.copy()
    new[jump] = _worse(old[jump], np.full(jump.sum(), Quality.SUSPECT_STEP.value, dtype=object))
    out = frame.copy()
    out["quality"] = pd.Series(new, index=frame.index).astype(frame["quality"].dtype)
    changed = int((new != old).sum())
    params = {"max_change": float(max_change), "interval": iso_duration(interval)}
    return out, Step("check_step_change", params, changed)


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
    params = {"max_gap": iso_duration(max_gap), "interval": iso_duration(interval)}
    work = _regular(frame, interval)
    if len(work) == 0:
        return work, Step("fill_gaps", params, 0)
    missing = (work["quality"] == Quality.MISSING.value).to_numpy()
    present = ~missing
    before = np.cumsum(present) > 0
    after = np.cumsum(present[::-1])[::-1] > 0
    run_id = np.cumsum(present)
    run_length = pd.Series(missing.astype(int)).groupby(run_id).transform("sum").to_numpy()
    longest = pd.Timedelta(max_gap) // pd.Timedelta(interval)
    fill = missing & before & after & (run_length <= longest)
    out = work.copy()
    if fill.any():
        interpolated = work["value"].interpolate(method="linear", limit_area="inside").to_numpy(dtype="float64")
        values = work["value"].to_numpy(dtype="float64").copy()
        values[fill] = interpolated[fill]
        quals = work["quality"].astype(object).to_numpy().copy()
        quals[fill] = Quality.FILLED.value
        out["value"] = values
        out["quality"] = pd.Series(quals, index=out.index).astype(work["quality"].dtype)
    return out, Step("fill_gaps", params, int(fill.sum()))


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
    if min_years < 1:
        raise ValueError(f"min_years must be at least 1, got {min_years}")
    params = {"min_years": min_years, "utc_offset": iso_offset(utc_offset)}
    _check_one_series(frame)
    local = _times(frame).tz_localize(None) + pd.Timedelta(utc_offset)
    keys = pd.DataFrame(
        {"month": local.month, "minute": local.hour * 60 + local.minute, "year": local.year},
        index=frame.index,
    )
    values = frame["value"].astype("float64")
    usable = (frame["quality"] == Quality.OK.value) & values.notna()
    pool = keys[usable].assign(value=values[usable])
    stats = pool.groupby(["month", "minute"]).agg(mean=("value", "mean"), years=("year", "nunique"))
    stats = stats[stats["years"] >= min_years]
    missing = frame["quality"] == Quality.MISSING.value
    lookup = pd.MultiIndex.from_frame(keys.loc[missing, ["month", "minute"]])
    found = stats["mean"].reindex(lookup).to_numpy(dtype="float64")
    out = frame.copy()
    targets = frame.index[missing][~np.isnan(found)]
    out.loc[targets, "value"] = found[~np.isnan(found)]
    out.loc[targets, "quality"] = Quality.CLIMATOLOGY.value
    return out, Step("fill_climatology", params, len(targets))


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
    kind = Kind(kind)
    params = {
        "from": iso_duration(interval),
        "to": iso_duration(target),
        "kind": kind.value,
        "utc_offset": iso_offset(utc_offset),
    }
    if pd.Timedelta(interval) <= pd.Timedelta(0) or pd.Timedelta(target) <= pd.Timedelta(0):
        raise ValueError("interval and target must be positive")
    work = _regular(frame, interval)
    if len(work) == 0:
        return work, Step("resample", params, 0)
    times = _times(work)
    values = work["value"].to_numpy(dtype="float64")
    quals = work["quality"].astype(object).to_numpy()
    first, last = times[0], times[-1]
    step_in, step_out = pd.Timedelta(interval), pd.Timedelta(target)

    if kind is Kind.INSTANTANEOUS:
        lo = ceil_to_grid(first, target, utc_offset)
        hi = floor_to_grid(last, target, utc_offset)
        if lo > hi:
            return _build(work, pd.DatetimeIndex([], tz="UTC"), np.array([]), np.array([], dtype=object)), Step(
                "resample", params, 0
            )
        out_times = pd.date_range(lo, hi, freq=step_out).as_unit(TIME_UNIT)
        offsets = out_times.asi8 - times.asi8[0]
        index = offsets // _us(interval)
        frac = (offsets % _us(interval)) / _us(interval)
        nxt = np.minimum(index + 1, len(values) - 1)
        exact = frac == 0
        out_values = np.where(exact, values[index], values[index] + frac * (values[nxt] - values[index]))
        out_quals = np.where(exact, quals[index], _worse(quals[index], quals[nxt]))
        is_missing = out_quals == Quality.MISSING.value
        out_values = np.where(is_missing, np.nan, out_values)
        out_quals = np.where(np.isnan(out_values), Quality.MISSING.value, out_quals)
        out = _build(work, out_times, out_values, out_quals)
        return out, Step("resample", params, len(out))

    if step_out % step_in != pd.Timedelta(0):
        raise ValueError(
            f"cannot resample {kind.value} from {iso_duration(interval)} to {iso_duration(target)}: "
            "the target must be a whole multiple of the input interval, so no input interval is split"
        )
    anchor = floor_to_grid(first, target, utc_offset)
    if (first - anchor) % step_in != pd.Timedelta(0):
        raise ValueError(
            f"cannot resample {kind.value} to {iso_duration(target)} on the {iso_offset(utc_offset)} clock: "
            f"its boundaries fall inside the input's {iso_duration(interval)} intervals"
        )
    per_bin = step_out // step_in
    bins = (times.asi8 - pd.DatetimeIndex([anchor]).as_unit(TIME_UNIT).asi8[0]) // _us(target)
    sev = np.array([_SEVERITY[q] for q in quals], dtype=int)
    grouped = pd.DataFrame({"bin": bins, "value": values, "sev": sev}).groupby("bin")
    count = grouped["value"].size()
    total = grouped["value"].sum(min_count=1)
    worst_sev = grouped["sev"].max()
    complete = (count == per_bin) & (worst_sev < Quality.MISSING.severity)
    out_values = total.to_numpy(dtype="float64")
    if kind is Kind.MEAN:
        out_values = out_values / per_bin
    out_values = np.where(complete.to_numpy(), out_values, np.nan)
    out_quals = np.where(complete.to_numpy(), _BY_SEVERITY[worst_sev.to_numpy()], Quality.MISSING.value)
    out_times = pd.DatetimeIndex(anchor + count.index.to_numpy() * step_out).as_unit(TIME_UNIT)
    out = _build(work, out_times, out_values, out_quals)
    return out, Step("resample", params, len(out))
