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
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from pointseries import adapters as _adapters
from pointseries import clean
from pointseries import provenance as _provenance
from pointseries.adapters.base import Adapter, AdapterError, FetchRequest
from pointseries.cache import RawCache
from pointseries.http import FetchError, HttpClient
from pointseries.provenance import (
    Manifest,
    RawRef,
    Step,
    check_licences,
    framework_revision,
    provenance_table,
)
from pointseries.ratelimit import RateLimiter, WaitTooLong
from pointseries.schema import Quality
from pointseries.sites import SiteRegistry
from pointseries.store import CleanStore
from pointseries.timeconv import (
    TIME_UNIT,
    ceil_to_grid,
    floor_to_grid,
    iso_duration,
    iso_offset,
    on_grid,
    parse_utc,
)
from pointseries.variables import Kind, VariableCatalogue

TimeLike = str | datetime | pd.Timestamp
"""Anything ``pointseries.timeconv.parse_utc`` accepts."""

Column = tuple[str, str, str]
"""``(dataset_id, site, variable)``: one series."""


def _merge_ranges(ranges: Iterable[tuple[pd.Timestamp, pd.Timestamp]]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Merge overlapping or touching ``[start, end)`` ranges, sorted."""
    merged: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _changed(merged: pd.DataFrame, stored: pd.DataFrame) -> np.ndarray:
    """True for rows of ``merged`` that are new or differ from ``stored`` in value or quality."""
    if len(stored) == 0:
        return np.ones(len(merged), dtype=bool)
    old = stored.set_index("time_utc")
    times = pd.DatetimeIndex(merged["time_utc"])
    old_values = old["value"].reindex(times).to_numpy(dtype="float64")
    old_quals = old["quality"].astype(object).reindex(times).to_numpy(dtype=object)
    new_values = merged["value"].to_numpy(dtype="float64")
    new_quals = merged["quality"].astype(object).to_numpy(dtype=object)
    is_new = ~times.isin(old.index)
    same_value = (old_values == new_values) | (np.isnan(old_values) & np.isnan(new_values))
    return is_new | ~same_value | (old_quals != new_quals)


def _all_missing(times: pd.DatetimeIndex, dataset_id: str, site: str, variable: str, unit: str) -> pd.DataFrame:
    """A canonical table holding only ``missing`` rows at ``times``."""
    n = len(times)
    return pd.DataFrame(
        {
            "time_utc": times,
            "site": pd.Series([site] * n, dtype="str"),
            "variable": pd.Series([variable] * n, dtype="str"),
            "value": np.full(n, np.nan),
            "unit": pd.Series([unit] * n, dtype="str"),
            "quality": pd.Series([Quality.MISSING.value] * n, dtype="str"),
            "dataset_id": pd.Series([dataset_id] * n, dtype="str"),
        }
    )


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
        return not self.failed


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
        return provenance_table(self.manifests)

    def attributions(self) -> list[str]:
        """Return the attribution texts to show with this data."""
        return _provenance.attributions(self.manifests)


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
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sites = sites
        self.commercial = commercial
        self._cache = RawCache(self.root)
        self._store = CleanStore(self.root)
        self._ratelimit_dir = self.root / "ratelimit"
        self._ratelimit_dir.mkdir(exist_ok=True)
        self._owns_http = http is None
        self._http = http if http is not None else HttpClient()
        self._clock = clock if clock is not None else (lambda: pd.Timestamp.now(tz="UTC"))
        self._adapters: dict[str, Adapter] = {}
        self._limiters: dict[str, RateLimiter] = {}
        self._closed = False
        for adapter in adapters:
            if adapter.name in self._adapters:
                raise ValueError(f"two adapters are named {adapter.name!r}")
            self._adapters[adapter.name] = adapter
        self._catalogue = VariableCatalogue()
        for adapter in self._adapters.values():
            for variable in adapter.variables:
                self._catalogue.register(variable)
        for name in _adapters._BUILTINS:
            if name not in self._adapters:
                for variable in _adapters._load_builtin(name).variables:
                    self._catalogue.register(variable)

    @property
    def catalogue(self) -> VariableCatalogue:
        """Every variable the session's adapters produce, built-ins included."""
        return self._catalogue

    def adapter(self, dataset_id: str) -> Adapter:
        """Return the session's adapter for ``dataset_id``, creating a built-in if needed.

        Raises:
            pointseries.adapters.AdapterError: If no adapter has this name.
        """
        adapter = self._adapters.get(dataset_id)
        if adapter is None:
            adapter = _adapters.create(dataset_id)
            for variable in adapter.variables:
                self._catalogue.register(variable)
            self._adapters[dataset_id] = adapter
        return adapter

    def _limiter(self, adapter: Adapter) -> RateLimiter:
        limiter = self._limiters.get(adapter.name)
        if limiter is None:
            limiter = self._limiters[adapter.name] = adapter.limiter(self._ratelimit_dir)
        return limiter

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
           for again next time. A response that cannot be parsed, or whose
           rows cannot be put on the grid, is quarantined
           (``RawCache.quarantine``, under ``root/quarantine/``) whether it
           came from the source or the cache, so the next run fetches it
           afresh; the request is recorded as failed, and the error carries
           a note naming where the bytes went.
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
            ValueError: If ``variables`` is empty or ``start`` is not before
                ``end``.
        """
        site_obj = self.sites.get(site)
        adapter = self.adapter(dataset_id)
        names = tuple(sorted(set(variables)))
        if not names:
            raise ValueError("fetch needs at least one variable")
        defs = {name: adapter.variable(name) for name in names}
        start_t, end_t = parse_utc(start), parse_utc(end)
        if not start_t < end_t:
            raise ValueError(f"start {start_t} must be before end {end_t}")
        interval = adapter.interval
        offset = adapter.time_convention.utc_offset
        lo = floor_to_grid(start_t, interval, offset)
        hi = ceil_to_grid(end_t, interval, offset)
        now = pd.Timestamp(self._clock())

        wanted = []
        for name in names:
            wanted.extend(self._store.missing_ranges(adapter.name, site, name, lo, hi, interval))
        if refresh and adapter.provisional_age is not None:
            cutoff = floor_to_grid(now - adapter.provisional_age, interval, offset)
            if cutoff < hi:
                wanted.append((max(lo, cutoff), hi))
        requests: list[FetchRequest] = []
        for range_lo, range_hi in _merge_ranges(wanted):
            requests.extend(adapter.plan(site_obj, names, range_lo, range_hi))

        report = FetchReport(adapter.name, site, requests=len(requests))
        new_rows: dict[str, list[pd.DataFrame]] = {name: [] for name in names}
        new_raw: dict[str, list[RawRef]] = {name: [] for name in names}
        added: dict[str, int] = {name: 0 for name in names}
        limiter = self._limiter(adapter)
        for i, request in enumerate(requests):
            vintage = now.date() if adapter.is_provisional(request, now) else None
            description = adapter.request_description(request)
            if self._cache.has(adapter.name, description, vintage):
                raw = self._cache.get(adapter.name, description, vintage)
                record = self._cache.record(adapter.name, description, vintage)
                report.from_cache += 1
            else:
                try:
                    raw = adapter.fetch(request, self._http, limiter)
                except WaitTooLong as exc:
                    report.failed.extend((r, exc) for r in requests[i:])
                    break
                except (FetchError, AdapterError) as exc:
                    report.failed.append((request, exc))
                    continue
                record = self._cache.put(
                    adapter.name, description, raw, vintage=vintage, fetched_at=now.to_pydatetime()
                )
                report.fetched += 1
            try:
                parsed = adapter.parse(raw, request)
                regular = {}
                for name in request.variables:
                    rows = parsed[parsed["variable"] == name]
                    if len(rows) == 0:
                        continue
                    regular[name] = clean.regularize(
                        rows.reset_index(drop=True), interval, start=request.start, end=request.end, utc_offset=offset
                    )
            except (AdapterError, ValueError) as exc:
                moved = self._cache.quarantine(
                    adapter.name,
                    description,
                    vintage,
                    reason=f"{type(exc).__name__}: {exc}",
                    at=now.to_pydatetime(),
                )
                exc.add_note(f"raw response moved to {moved}")
                report.failed.append((request, exc))
                continue
            ref = RawRef(record.key, record.sha256, record.request, record.fetched_at, record.vintage)
            for name, (rows, step) in regular.items():
                new_rows[name].append(rows)
                new_raw[name].append(ref)
                added[name] += step.changed

        for name in names:
            if not new_rows[name]:
                continue
            report.rows_written += self._store_run(
                adapter, site, defs[name], new_rows[name], new_raw[name], added[name], now
            )
        return report

    def _store_run(
        self,
        adapter: Adapter,
        site: str,
        variable,
        parts: list[pd.DataFrame],
        raw: list[RawRef],
        added: int,
        now: pd.Timestamp,
    ) -> int:
        """Merge one run's rows for one variable into the store; return rows written."""
        interval = adapter.interval
        offset = adapter.time_convention.utc_offset
        new = pd.concat(parts, ignore_index=True)
        new = new.drop_duplicates("time_utc", keep="last")
        stored = self._store.read(adapter.name, site, variable.name)
        keep = stored[~stored["time_utc"].isin(new["time_utc"])]
        merged = pd.concat([keep, new], ignore_index=True) if len(keep) else new
        merged = merged.sort_values("time_utc", kind="stable").reset_index(drop=True)
        steps = [Step("regularize", {"interval": iso_duration(interval), "utc_offset": iso_offset(offset)}, added)]
        if variable.valid_range is not None:
            merged, step = clean.check_range(merged, variable.valid_range)
            steps.append(step)
        if variable.name in adapter.step_limits:
            merged, step = clean.check_step_change(merged, adapter.step_limits[variable.name], interval)
            steps.append(step)
        changed = merged[_changed(merged, stored)].reset_index(drop=True)
        run = Manifest(
            dataset_id=adapter.name,
            site=site,
            variable=variable.name,
            unit=variable.unit,
            adapter=adapter.name,
            adapter_version=adapter.version,
            licence=adapter.licence,
            raw=tuple(raw),
            steps=tuple(steps),
            pointseries_version=framework_revision(),
            created_at=now.to_pydatetime(),
        )
        existing = self._store.manifest(adapter.name, site, variable.name)
        if existing is None:
            manifest = run.merge_raw(run)
        else:
            manifest = replace(
                existing.merge_raw(run),
                steps=existing.steps + run.steps,
                adapter_version=run.adapter_version,
                licence=run.licence,
                pointseries_version=run.pointseries_version,
                created_at=run.created_at,
            )
        self._store.write(changed, manifest)
        return len(changed)

    def series(
        self,
        dataset_id: str,
        site: str,
        variable: str,
        start: TimeLike | None = None,
        end: TimeLike | None = None,
    ) -> pd.DataFrame:
        """Return the stored canonical rows for one series, unfilled."""
        lo = parse_utc(start) if start is not None else None
        hi = parse_utc(end) if end is not None else None
        return self._store.read(dataset_id, site, variable, lo, hi)

    def manifest(self, dataset_id: str, site: str, variable: str) -> Manifest | None:
        """Return the stored manifest for one series, or ``None``."""
        return self._store.manifest(dataset_id, site, variable)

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
        so times never fetched become ``missing`` (an instantaneous column
        that will be resampled gets one interval more at the end, so the
        last frame times can be interpolated); fill gaps up to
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
        columns = [tuple(c) for c in columns]
        if not columns:
            raise ValueError("frame needs at least one column")
        repeated = sorted({c for c in columns if columns.count(c) > 1})
        if repeated:
            raise ValueError(f"columns repeat: {repeated}")
        stored = []
        for dataset_id, site, variable in columns:
            manifest = self._store.manifest(dataset_id, site, variable)
            if manifest is None:
                raise KeyError(f"no stored series {dataset_id}/{site}/{variable}; fetch it first")
            stored.append(manifest)
        sources = [self.adapter(c[0]) for c in columns]
        if interval is None:
            native = sorted({a.interval for a in sources})
            if len(native) > 1:
                found = ", ".join(iso_duration(i) for i in native)
                raise ValueError(f"the columns' native intervals differ ({found}); pass interval=")
            interval = native[0]
        start_t, end_t = parse_utc(start, utc_offset), parse_utc(end, utc_offset)
        if not start_t < end_t:
            raise ValueError(f"start {start_t} must be before end {end_t}")
        for name, value in (("start", start_t), ("end", end_t)):
            if not on_grid(value, interval, utc_offset):
                raise ValueError(
                    f"{name} {value} is off the frame's {iso_duration(interval)} grid on the {iso_offset(utc_offset)} clock"
                )
        index = pd.date_range(start_t, end_t, freq=pd.Timedelta(interval), inclusive="left").as_unit(TIME_UNIT)
        index.name = "time_utc"

        values: dict[tuple[str, str, str], np.ndarray] = {}
        quals: dict[tuple[str, str, str], np.ndarray] = {}
        manifests: list[Manifest] = []
        for (dataset_id, site, variable), adapter, manifest in zip(columns, sources, stored, strict=True):
            label = f"{dataset_id}/{site}/{variable}"
            definition = adapter.variable(variable)
            src_interval = adapter.interval
            src_offset = adapter.time_convention.utc_offset
            same_grid = src_interval == interval and (
                pd.Timedelta(src_offset - utc_offset) % pd.Timedelta(interval) == pd.Timedelta(0)
            )
            lo = floor_to_grid(start_t, src_interval, src_offset)
            hi = ceil_to_grid(end_t, src_interval, src_offset)
            if not same_grid and definition.kind is Kind.INSTANTANEOUS:
                hi = hi + pd.Timedelta(src_interval)
            rows = self._store.read(dataset_id, site, variable, lo, hi)
            if len(rows) == 0:
                grid = pd.date_range(lo, hi, freq=pd.Timedelta(src_interval), inclusive="left").as_unit(TIME_UNIT)
                rows = _all_missing(grid, dataset_id, site, variable, manifest.unit)
                params = {"interval": iso_duration(src_interval), "utc_offset": iso_offset(src_offset)}
                step = Step("regularize", params, len(grid))
            else:
                rows, step = clean.regularize(rows, src_interval, start=lo, end=hi, utc_offset=src_offset)
            steps = [step]
            gap = max_gap if max_gap is not None else adapter.max_fill_gap
            rows, step = clean.fill_gaps(rows, gap, src_interval)
            steps.append(step)
            if climatology:
                rows, step = self._climatology(rows, dataset_id, site, variable, lo, hi, src_offset)
                steps.append(step)
            if not same_grid:
                try:
                    rows, step = clean.resample(rows, src_interval, interval, definition.kind, utc_offset=utc_offset)
                except ValueError as exc:
                    raise ValueError(f"{label}: {exc}") from exc
                steps.append(step)
            times = pd.DatetimeIndex(rows["time_utc"]).as_unit(TIME_UNIT)
            key = (site, variable, dataset_id)
            values[key] = pd.Series(rows["value"].to_numpy(dtype="float64"), index=times).reindex(index).to_numpy()
            q = pd.Series(rows["quality"].astype(object).to_numpy(), index=times).reindex(index)
            quals[key] = q.fillna(Quality.MISSING.value).to_numpy(dtype=object)
            manifests.append(replace(manifest, steps=manifest.steps + tuple(steps)))

        keys = [(site, variable, dataset_id) for dataset_id, site, variable in columns]
        names = ["site", "variable", "dataset_id"]
        col_index = pd.MultiIndex.from_tuples(keys, names=names)
        frame = pd.DataFrame({k: values[k] for k in keys}, index=index)
        frame.columns = col_index
        quality = pd.DataFrame({k: quals[k] for k in keys}, index=index).astype("str")
        quality.columns = col_index
        completeness = self._completeness(quality, col_index)

        texts: list[str] = []
        if self.commercial:
            texts = check_licences(manifests, commercial=True)
            pending = iter(texts)
            manifests = [
                m if m.licence.commercial_use else m.with_step(Step("licence_check", {}, 0, next(pending)))
                for m in manifests
            ]
        return Handoff(frame, quality, completeness, manifests, texts)

    def _climatology(
        self,
        rows: pd.DataFrame,
        dataset_id: str,
        site: str,
        variable: str,
        lo: pd.Timestamp,
        hi: pd.Timestamp,
        utc_offset: timedelta,
    ) -> tuple[pd.DataFrame, Step]:
        """Fill ``rows`` (the span ``[lo, hi)``) from other years of the stored series."""
        everything = self._store.read(dataset_id, site, variable)
        times = everything["time_utc"]
        outside = everything[(times < lo) | (times >= hi)]
        combined = pd.concat([outside, rows], ignore_index=True) if len(outside) else rows.reset_index(drop=True)
        combined = combined.sort_values("time_utc", kind="stable").reset_index(drop=True)
        filled, step = clean.fill_climatology(combined, utc_offset=utc_offset)
        inside = (filled["time_utc"] >= lo) & (filled["time_utc"] < hi)
        before = combined.loc[inside, "quality"].astype(object).to_numpy()
        after = filled.loc[inside, "quality"].astype(object).to_numpy()
        result = filled[inside].reset_index(drop=True)
        return result, replace(step, changed=int((before != after).sum()))

    @staticmethod
    def _completeness(quality: pd.DataFrame, col_index: pd.MultiIndex) -> pd.DataFrame:
        """Share of each quality group per column."""
        groups = {
            "ok": {Quality.OK.value},
            "suspect": {Quality.SUSPECT_RANGE.value, Quality.SUSPECT_STEP.value},
            "filled": {Quality.FILLED.value},
            "climatology": {Quality.CLIMATOLOGY.value},
            "missing": {Quality.MISSING.value},
        }
        n = len(quality)
        records = []
        for key in quality.columns:
            column = quality[key].astype(object)
            records.append({g: (column.isin(members).sum() / n if n else 0.0) for g, members in groups.items()})
        return pd.DataFrame.from_records(records, index=col_index, columns=list(groups))

    def close(self) -> None:
        """Close the HTTP client if this session created it. Safe to call twice."""
        if self._owns_http and not self._closed:
            self._http.close()
        self._closed = True

    def __enter__(self) -> Self:
        """Return the session, for ``with PointSeries(...) as ps:``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the session on leaving the ``with`` block."""
        self.close()
