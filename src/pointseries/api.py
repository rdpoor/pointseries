"""The session object a calling project uses: fetch, read, hand off.

A typical notebook does three things::

    from pointseries import PointSeries, SiteRegistry

    ps = PointSeries("data/", SiteRegistry.from_yaml("sites.yaml"))
    ps.fetch("open_meteo_archive", "gelephu", ["ghi", "temp_2m"],
             "2015-01-01", "2025-01-01")
    h = ps.frame([("open_meteo_archive", "gelephu", "ghi"),
                  ("open_meteo_archive", "gelephu", "temp_2m")],
                 "2015-01-01", "2025-01-01")
    h.frame         # one column per series, at the source's own interval
    h.completeness  # share of ok, suspect, filled and missing per column
    h.provenance()  # where every column came from

Nothing here assumes hourly data. Each adapter declares its own interval,
15 minutes or a day as readily as an hour, and ``frame`` hands off at the
columns' own interval or at any coarser one you ask for, such as
``interval=timedelta(days=1)``.

``fetch`` downloads only what the store lacks, caches the raw bytes,
parses them, puts them on a regular grid, flags suspect values and stores
the result with its manifest. It never fills gaps: stored data is what the
source said, plus flags.

``frame`` reads stored series, fills gaps and resamples for one use, and
returns the frame together with manifests that record those extra steps.
It never downloads; call ``fetch`` first.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from pointseries.adapters.base import Adapter, FetchRequest
from pointseries.http import HttpClient
from pointseries.provenance import Manifest
from pointseries.sites import SiteRegistry
from pointseries.variables import VariableCatalogue

TimeLike = str | datetime | pd.Timestamp
"""Anything ``pointseries.timeconv.parse_utc`` accepts."""

Column = tuple[str, str, str]
"""``(dataset_id, site, variable)``: one series."""


@dataclass
class FetchReport:
    """What one ``PointSeries.fetch`` call did.

    Attributes:
        dataset_id: The adapter used.
        site: The site fetched.
        requests: Requests planned for the missing ranges.
        from_cache: Requests answered from the raw cache.
        fetched: Requests answered by the source.
        failed: Requests that failed, each with its exception. A
            ``WaitTooLong`` stops the run, and every request not yet made is
            listed here with that same exception.
        rows_written: Stored rows this run added, or whose value or
            quality it changed, across all variables.
    """

    dataset_id: str
    site: str
    requests: int = 0
    from_cache: int = 0
    fetched: int = 0
    failed: list[tuple[FetchRequest, Exception]] = field(default_factory=list)
    rows_written: int = 0

    @property
    def ok(self) -> bool:
        """True if no request failed."""
        raise NotImplementedError


@dataclass
class Handoff:
    """A model-ready frame with its completeness report and provenance.

    Attributes:
        frame: Wide table indexed by ``time_utc`` (UTC, regular), one column
            per series, with column index levels ``("site", "variable",
            "dataset_id")``. Missing values are NaN.
        quality: Same shape as ``frame``, holding each value's quality
            string.
        completeness: One row per column of ``frame``, same index; columns
            ``ok``, ``suspect``, ``filled``, ``climatology`` and
            ``missing`` as fractions that sum to 1. ``suspect`` counts both
            suspect flags.
        manifests: One per column, in column order, including the fill and
            resample steps applied for this hand-off.
        warnings: Licence warnings raised while building it.
    """

    frame: pd.DataFrame
    quality: pd.DataFrame
    completeness: pd.DataFrame
    manifests: list[Manifest]
    warnings: list[str] = field(default_factory=list)

    def provenance(self) -> pd.DataFrame:
        """Return ``pointseries.provenance.provenance_table(self.manifests)``."""
        raise NotImplementedError

    def attributions(self) -> list[str]:
        """Return the attribution texts to show with this data."""
        raise NotImplementedError


class PointSeries:
    """One project's data: its sites, adapters, raw cache and clean store."""

    def __init__(
        self,
        root: str | Path,
        sites: SiteRegistry,
        *,
        adapters: Iterable[Adapter] = (),
        commercial: bool = False,
        http: HttpClient | None = None,
        clock: Callable[[], pd.Timestamp] | None = None,
    ) -> None:
        """Open or create a project data directory.

        Args:
            root: Directory for ``raw/``, ``clean/`` and ``ratelimit/``.
                Created if absent.
            sites: The project's sites.
            adapters: Extra adapters, such as ``FileAdapter`` instances,
                added to the built-in ones. Built-ins are created on first
                use by name.
            commercial: ``True`` if the results feed paid work. Hand-offs
                then warn about data whose licence forbids that.
            http: Shared client. ``None`` creates one, closed by ``close``;
                a client passed in is left open for its owner to close.
            clock: Returns the current UTC time. Tests pass a fake.

        Raises:
            ValueError: If two adapters share a name, or define the same
                variable differently. Built-in adapters count, so a file
                cannot redefine ``temp_2m`` in kelvin.
        """
        raise NotImplementedError

    @property
    def catalogue(self) -> VariableCatalogue:
        """Every variable the session's adapters produce, built-ins included."""
        raise NotImplementedError

    def adapter(self, dataset_id: str) -> Adapter:
        """Return the session's adapter for ``dataset_id``, creating a built-in if needed.

        Raises:
            pointseries.adapters.AdapterError: If no adapter has this name.
        """
        raise NotImplementedError

    def fetch(
        self,
        dataset_id: str,
        site: str,
        variables: Sequence[str],
        start: TimeLike,
        end: TimeLike,
        *,
        refresh: bool = False,
    ) -> FetchReport:
        """Bring the store up to date for one site over ``[start, end)``.

        ``[start, end)`` is first widened outward to the adapter's grid, so
        a plain date asked of a daily source in local days still covers
        whole days.

        Steps:

        1. Find the ranges the store lacks for any of ``variables``. With
           ``refresh``, also take every range the adapter calls provisional.
        2. Let the adapter split those ranges into requests.
        3. For each request: use the raw cache if it holds the bytes;
           otherwise fetch through the shared client and the adapter's rate
           limiter, and cache the bytes. Provisional requests are cached
           under today's date (UTC) as their vintage.
        4. Parse each response and put each variable's rows on a regular
           grid over the request's span, so intervals the source skipped are
           stored as ``missing`` and not asked for again. A variable with no
           rows at all in a response stores nothing, so that range is asked
           for again next time.
        5. For each variable, merge the new rows with the stored series (new
           rows replace stored rows at the same times), run the range check
           the variable defines and the step-change check the adapter's
           ``step_limits`` define over the whole merged series, and write the rows that are new or whose value or quality
           changed. The manifest gains this run's raw files and, in order,
           its ``regularize`` and check steps, so its steps read as the
           series' history. The manifest is written even when no row
           changed.

        A failed request is recorded and the rest carry on. Running out of
        rate-limit allowance (``WaitTooLong``) stops the run at once; rows
        from requests already answered are still stored.

        Raises:
            pointseries.sites.SiteError: For an unknown site.
            pointseries.adapters.AdapterError: For an unknown dataset or a
                variable the adapter does not produce.
            pointseries.timeconv.TimeConventionError: For an ambiguous time.
            ValueError: If ``start`` is not before ``end``.
        """
        raise NotImplementedError

    def series(
        self,
        dataset_id: str,
        site: str,
        variable: str,
        start: TimeLike | None = None,
        end: TimeLike | None = None,
    ) -> pd.DataFrame:
        """Return the stored canonical rows for one series, unfilled."""
        raise NotImplementedError

    def manifest(self, dataset_id: str, site: str, variable: str) -> Manifest | None:
        """Return the stored manifest for one series, or ``None``."""
        raise NotImplementedError

    def frame(
        self,
        columns: Sequence[Column],
        start: TimeLike,
        end: TimeLike,
        *,
        interval: timedelta | None = None,
        utc_offset: timedelta = timedelta(0),
        max_gap: timedelta | None = None,
        climatology: bool = False,
    ) -> Handoff:
        """Build a model-ready frame from stored series.

        The frame's grid is ``interval`` on the clock ``utc_offset`` from
        UTC, as ``pointseries.timeconv.on_grid`` describes. ``interval``
        defaults to the columns' native interval, which they must then
        share. ``utc_offset`` defaults to UTC; pass ``timedelta(hours=6)``
        for daily values over Bhutan local days. Plain dates given as
        ``start`` or ``end`` are read as midnight on the frame's clock.

        For each column: read the stored series; put it on the adapter's
        grid over the smallest span of that grid covering ``[start, end)``,
        so times never fetched become ``missing``; fill gaps up to
        ``max_gap`` (default: the adapter's ``max_fill_gap``); if
        ``climatology``, fill what remains from other years, reading months
        on the adapter's clock; and if the frame's grid differs from the
        adapter's, resample by the variable's kind onto it. Two grids differ
        unless they hold the same timestamps, so an hourly UTC series needs
        no resampling for an hourly frame at UTC+6. Then line all columns up
        on one index covering ``[start, end)``. Each column's manifest
        is the stored one plus the steps applied here, in that order:
        ``regularize``, ``fill_gaps``, then ``fill_climatology`` and
        ``resample`` when they run. A series with no rows in range is all
        NaN and ``missing``.

        With ``commercial`` set on the session, runs
        ``pointseries.provenance.check_licences`` over the manifests: the
        warnings are issued, returned in ``Handoff.warnings``, and added to
        each affected manifest as a ``licence_check`` step whose note holds
        the text.

        Raises:
            ValueError: If ``columns`` is empty or repeats a column;
                ``start`` is not before ``end``; either is off the frame's
                grid; ``interval`` is ``None`` and the columns' native
                intervals differ; or a sum or mean column cannot be
                resampled onto the frame's grid because some frame boundary
                is not one of its boundaries, as ``pointseries.clean.resample``
                requires (local days cannot become UTC days, and 105-minute
                intervals cannot become days). The message names the
                column.
            KeyError: If a column names a series the store does not hold.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Close the HTTP client if this session created it. Safe to call twice."""
        raise NotImplementedError

    def __enter__(self) -> PointSeries:
        """Return the session, for ``with PointSeries(...) as ps:``."""
        raise NotImplementedError

    def __exit__(self, *exc: object) -> None:
        """Close the session on leaving the ``with`` block."""
        raise NotImplementedError
