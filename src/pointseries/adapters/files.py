"""Data you got by hand: a CSV or Excel file for one site.

A utility's 15-minute load export, a met station's daily rainfall
spreadsheet from NCHM, a plant's hourly output log: none of these has an
API, but each deserves the
same cache, cleaning and provenance as downloaded data. ``FileAdapter``
reads one file for one site and treats it as a dataset of its own.

The file's bytes go into the raw cache like any response, and the request
description includes the file's SHA-256. Editing the file therefore makes a
new raw entry instead of a conflict, and the manifest shows exactly which
version of the file a series came from.

A file in local time sets ``utc_offset`` in its ``TimeConvention``. That
offset also sets the clock of the file's grid, so a file of daily totals
for Bhutan local days stores each day at 18:00 UTC the day before. Set it
even when the file's timestamps carry their own offset, since the grid
needs it either way.

Excel needs the optional extra: ``uv add 'pointseries[excel]'``.
"""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from pointseries import units
from pointseries.adapters.base import Adapter, AdapterError, FetchRequest
from pointseries.http import HttpClient
from pointseries.provenance import Licence
from pointseries.ratelimit import RateLimiter
from pointseries.sites import Site
from pointseries.timeconv import TimeConvention, iso_duration, iso_offset
from pointseries.variables import Variable

_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
_SUFFIXES = (".csv", ".xlsx")


class FileAdapter(Adapter):
    """One local CSV or Excel file holding time series for one site.

    Unlike API adapters, which set their facts as class attributes, a
    ``FileAdapter`` takes them per instance, because every file differs.
    """

    def __init__(
        self,
        name: str,
        path: str | Path,
        *,
        site: Site,
        time_column: str,
        columns: Mapping[str, tuple[str, str]],
        variables: Sequence[Variable],
        time_convention: TimeConvention,
        licence: Licence,
        interval: timedelta,
        max_fill_gap: timedelta,
        step_limits: Mapping[str, float] | None = None,
        sheet: str | None = None,
        time_format: str | None = None,
        version: str = "1",
    ) -> None:
        """Describe one file.

        Args:
            name: Dataset name for what this file holds, such as
                ``"nchm_gelephu_station"``. Same rules as adapter names.
            path: The file. ``.csv`` is read as CSV; ``.xlsx`` as Excel.
            site: The one site the file describes.
            time_column: Column holding timestamps.
            columns: File column to ``(canonical variable, unit in the
                file)``, such as ``{"Load (kW)": ("load", "kW")}``. Values
                convert from the file's unit to the variable's canonical
                unit. Columns not listed are ignored.
            variables: Definitions of the canonical variables named in
                ``columns``.
            time_convention: How the file's timestamps are labelled. A file
                in local standard time sets ``utc_offset``, which is also
                the clock of the file's grid.
            licence: Terms the data came with. Data shared for research
                only should say ``commercial_use=False``.
            interval: The file's time step, such as
                ``timedelta(minutes=15)`` or ``timedelta(days=1)``.
            sheet: Sheet name for Excel files; the first sheet if ``None``.
            time_format: ``strptime`` format for the timestamps, or ``None``
                to let pandas infer it.
            max_fill_gap: Longest gap interpolation may fill in this data.
            step_limits: Largest believable change from one value to the
                next, by canonical variable name, as
                ``Adapter.step_limits``. ``None`` for no step checks.
            version: Bump when you change how this file is read.

        Raises:
            pointseries.adapters.AdapterError: If ``path`` does not exist or
                has another extension, a column maps to a variable missing
                from ``variables``, a unit cannot convert to the variable's
                canonical unit, ``step_limits`` names a variable not in
                ``columns``, or ``interval`` is not positive.
        """
        if not isinstance(name, str) or not _NAME.match(name):
            raise AdapterError(f"invalid dataset name {name!r}: use lower case letters, digits and '_'")
        path = Path(path)
        if path.suffix.lower() not in _SUFFIXES:
            raise AdapterError(f"{path.name}: FileAdapter reads {' and '.join(_SUFFIXES)} files only")
        if not path.is_file():
            raise AdapterError(f"{path}: no such file")
        if not isinstance(interval, timedelta) or interval <= timedelta(0):
            raise AdapterError(f"{name}: interval must be a positive timedelta, got {interval!r}")
        definitions = {v.name: v for v in variables}
        mapped: dict[str, tuple[str, str]] = {}
        seen: dict[str, str] = {}
        for column, (variable, file_unit) in columns.items():
            if variable not in definitions:
                raise AdapterError(f"{name}: column {column!r} maps to {variable!r}, which is not in variables")
            if variable in seen:
                raise AdapterError(f"{name}: columns {seen[variable]!r} and {column!r} both map to {variable!r}")
            canonical = definitions[variable].unit
            try:
                units.convert(1.0, file_unit, canonical)
            except units.UnitError as exc:
                raise AdapterError(f"{name}: column {column!r}: {exc}") from exc
            seen[variable] = column
            mapped[column] = (variable, file_unit)
        limits = dict(step_limits or {})
        unknown = sorted(set(limits) - set(seen))
        if unknown:
            raise AdapterError(f"{name}: step_limits name variables not in columns: {unknown}")
        self.name = name
        self.path = path
        self.site = site
        self.time_column = time_column
        self.columns = MappingProxyType(mapped)
        self.variables = tuple(definitions[v] for v in seen)
        self.time_convention = time_convention
        self.licence = licence
        self.interval = interval
        self.max_fill_gap = max_fill_gap
        self.step_limits = MappingProxyType(limits)
        self.sheet = sheet
        self.time_format = time_format
        self.version = version

    def plan(self, site: Site, variables: tuple[str, ...], start: pd.Timestamp, end: pd.Timestamp) -> list[FetchRequest]:
        """One request covering the whole range: files have no span limit.

        Raises:
            pointseries.adapters.AdapterError: If ``site`` is not the file's
                site, or a variable is not in ``columns``.
        """
        if site.name != self.site.name:
            raise AdapterError(f"{self.name} holds data for {self.site.name!r}, not {site.name!r}")
        names = tuple(sorted(set(variables)))
        for variable in names:
            self.variable(variable)
        return [FetchRequest(site, names, start, end)]

    def request_description(self, request: FetchRequest) -> dict[str, Any]:
        """Keys: ``file`` (name only, no directory), ``sha256`` of the file's
        current bytes, ``sheet``, ``site``, ``variables``, ``start`` and
        ``end`` (ISO 8601 UTC)."""
        return {
            "file": self.path.name,
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "sheet": self.sheet,
            "site": request.site.name,
            "variables": list(request.variables),
            "start": request.start.isoformat(),
            "end": request.end.isoformat(),
        }

    def fetch(self, request: FetchRequest, http: HttpClient, limiter: RateLimiter | None = None) -> bytes:
        """Return the file's bytes. ``http`` and ``limiter`` are unused."""
        return self.path.read_bytes()

    def parse(self, raw: bytes, request: FetchRequest) -> pd.DataFrame:
        """Read the file's bytes into a canonical table for the request.

        Empty cells become NaN with quality ``missing``. Timestamps convert
        with ``time_convention`` and ``interval``; units convert per
        ``columns``. Rows outside ``[request.start, request.end)`` are
        dropped.

        Raises:
            pointseries.adapters.AdapterError: If the time column or a mapped
                column is absent, a timestamp cannot be read, or a timestamp
                is off the file's grid. The message
                gives the row as ``row N``, counting the header as row 1, so
                it matches what a spreadsheet shows.
        """
        table = self._read(raw)
        if self.time_column not in table.columns:
            raise AdapterError(f"{self.name}: no time column {self.time_column!r} in {self.path.name}")
        wanted = {variable: column for column, (variable, _) in self.columns.items()}
        for variable in request.variables:
            column = wanted.get(variable)
            if column is None:
                raise AdapterError(f"{self.name}: {variable!r} is not mapped from any column")
            if column not in table.columns:
                raise AdapterError(f"{self.name}: no column {column!r} in {self.path.name}")
        stamps = self._timestamps(table[self.time_column])
        convention = self.time_convention
        times = convention.to_utc_start(stamps, self.interval)
        origin = pd.Timestamp("1970-01-01", tz="UTC") - convention.utc_offset
        step = pd.Timedelta(self.interval)
        off = (times - origin) % step != pd.Timedelta(0)
        if off.any():
            row = int(np.flatnonzero(off)[0]) + 2
            raise AdapterError(
                f"{self.name}: row {row}: timestamp {table[self.time_column].iloc[row - 2]!r} is off the "
                f"{iso_duration(self.interval)} grid on the {iso_offset(convention.utc_offset)} clock"
            )
        keep = np.asarray((times >= request.start) & (times < request.end))
        frames = []
        for variable in request.variables:
            column = wanted[variable]
            canonical = self.variable(variable).unit
            raw_values = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype="float64")
            values = units.convert(raw_values, self.columns[column][1], canonical)[keep]
            frames.append(
                pd.DataFrame(
                    {
                        "time_utc": times[keep],
                        "site": request.site.name,
                        "variable": variable,
                        "value": values,
                        "unit": canonical,
                        "quality": np.where(np.isnan(values), "missing", "ok"),
                        "dataset_id": self.name,
                    }
                )
            )
        out = pd.concat(frames, ignore_index=True)
        for col in ("site", "variable", "unit", "quality", "dataset_id"):
            out[col] = out[col].astype("str")
        return out

    def _read(self, raw: bytes) -> pd.DataFrame:
        """The file's table, with the time column kept as text for CSV."""
        try:
            if self.path.suffix.lower() == ".csv":
                return pd.read_csv(io.BytesIO(raw), dtype={self.time_column: "str"})
            return pd.read_excel(io.BytesIO(raw), sheet_name=self.sheet if self.sheet is not None else 0)
        except ImportError as exc:
            raise AdapterError(f"{self.name}: reading Excel needs the extra: uv add 'pointseries[excel]'") from exc
        except (ValueError, KeyError, pd.errors.ParserError) as exc:
            raise AdapterError(f"{self.name}: cannot read {self.path.name}: {exc}") from exc

    def _timestamps(self, column: pd.Series) -> pd.DatetimeIndex:
        """Parse the time column, naming the first unreadable row."""
        parsed = pd.to_datetime(column, format=self.time_format, errors="coerce")
        bad = parsed.isna().to_numpy()
        if bad.any():
            row = int(np.flatnonzero(bad)[0]) + 2
            raise AdapterError(f"{self.name}: row {row}: cannot read timestamp {column.iloc[row - 2]!r}")
        return pd.DatetimeIndex(parsed)
