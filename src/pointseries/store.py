"""The clean layer: canonical series as Parquet, each with its manifest.

One series is one ``(dataset_id, site, variable)``. A series exists once it
has a manifest, even with no rows yet. Its rows are split into
one Parquet file per calendar year (UTC), so adding 2025 never rewrites
2019, and a reader asking for one year opens one file.

Layout under ``root``::

    clean/<dataset_id>/<site>/<variable>/<year>.parquet
    clean/<dataset_id>/<site>/<variable>/manifest.json

Each Parquet file also carries the manifest in its key-value metadata under
``pointseries.manifest``, so a file copied out of the store still says
where it came from. That copy is the manifest as it stood when the file was
last written; ``manifest.json`` is the current one.

Dataset ids become directory names, so they follow the same rule as cache
source names: a letter or digit first, then letters, digits, ``_``, ``.``
and ``-``.

Writes are atomic per file: temporary file, then rename. ``manifest.json``
is written last, so after a crash the manifest never claims rows that are
not there.
"""

from __future__ import annotations

import os
import re
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pointseries.provenance import Manifest
from pointseries.schema import CANONICAL_COLUMNS, empty_frame, validate
from pointseries.timeconv import TIME_UNIT

_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_META_KEY = b"pointseries.manifest"
_STRINGS = ("site", "variable", "unit", "quality", "dataset_id")


def _canonical(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast a frame read from disk to the canonical column types."""
    out = frame.loc[:, list(CANONICAL_COLUMNS)].copy()
    out["time_utc"] = pd.DatetimeIndex(out["time_utc"]).tz_convert("UTC").as_unit(TIME_UNIT)
    out["value"] = out["value"].astype("float64")
    for col in _STRINGS:
        out[col] = out[col].astype("str")
    return out.reset_index(drop=True)


def _replace_into(path: Path, write) -> None:
    """Call ``write(tmp_path)``, then rename the temporary file to ``path``."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _aware(value: pd.Timestamp, name: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tz is None:
        raise ValueError(f"{name} {value} has no time zone")
    return stamp.tz_convert("UTC")

SeriesId = tuple[str, str, str]
"""``(dataset_id, site, variable)``."""

TimeRange = tuple[pd.Timestamp, pd.Timestamp]
"""A half-open UTC range ``[start, end)``."""


class CleanStore:
    """Canonical series on disk under ``root/clean``."""

    def __init__(self, root: str | Path) -> None:
        """Use ``root`` as the store directory, creating it if needed."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, dataset_id: str, site: str, variable: str) -> Path:
        for part in (dataset_id, site, variable):
            if not isinstance(part, str) or not _COMPONENT.match(part):
                raise ValueError(f"invalid name {part!r} for a stored series")
        return self.root / "clean" / dataset_id / site / variable

    def _year_files(self, folder: Path) -> list[tuple[int, Path]]:
        if not folder.is_dir():
            return []
        found = [(int(p.stem), p) for p in folder.glob("*.parquet") if p.stem.isdigit()]
        return sorted(found)

    def write(self, frame: pd.DataFrame, manifest: Manifest) -> None:
        """Add rows to one series and set its manifest.

        Rows at a ``time_utc`` already stored replace the stored rows; other
        stored rows stay. Only the year files that ``frame`` touches are
        rewritten. ``manifest`` replaces the stored manifest outright, so
        when adding to a series, build it with ``Manifest.merge_raw``.

        An empty ``frame`` stores no rows but still sets the manifest, which
        is how a fetch that changed no values records its new raw files.

        Raises:
            pointseries.schema.SchemaError: If ``frame`` is not a canonical
                table.
            ValueError: If ``frame`` holds more than one series, or its
                series, unit or dataset differ from the manifest's.
        """
        validate(frame)
        if len(frame):
            for col, expected in (
                ("dataset_id", manifest.dataset_id),
                ("site", manifest.site),
                ("variable", manifest.variable),
                ("unit", manifest.unit),
            ):
                found = sorted(set(frame[col].astype(str)))
                if len(found) != 1:
                    raise ValueError(f"frame holds more than one {col}: {found}; write one series at a time")
                if found[0] != expected:
                    raise ValueError(f"frame {col} {found[0]!r} does not match the manifest's {expected!r}")
        folder = self._dir(manifest.dataset_id, manifest.site, manifest.variable)
        folder.mkdir(parents=True, exist_ok=True)
        manifest_json = manifest.to_json()
        new = _canonical(frame)
        years = new["time_utc"].dt.year
        for year, part in new.groupby(years, sort=True):
            path = folder / f"{int(year)}.parquet"
            if path.exists():
                old = _canonical(pq.read_table(path).to_pandas())
                old = old[~old["time_utc"].isin(part["time_utc"])]
                part = pd.concat([old, part], ignore_index=True)
            part = part.sort_values("time_utc", kind="stable").reset_index(drop=True)
            table = pa.Table.from_pandas(part, preserve_index=False)
            table = table.replace_schema_metadata({**(table.schema.metadata or {}), _META_KEY: manifest_json.encode()})
            _replace_into(path, lambda tmp, table=table: pq.write_table(table, tmp))
        _replace_into(folder / "manifest.json", lambda tmp: tmp.write_text(manifest_json, encoding="utf-8"))

    def read(
        self,
        dataset_id: str,
        site: str,
        variable: str,
        start: pd.Timestamp | None = None,
        end: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return stored rows with ``start <= time_utc < end``, sorted by time.

        ``None`` leaves that side open; given times must be
        timezone-aware. Returns an empty canonical table if the series does
        not exist or has no rows in range.
        """
        start = _aware(start, "start") if start is not None else None
        end = _aware(end, "end") if end is not None else None
        parts = []
        for year, path in self._year_files(self._dir(dataset_id, site, variable)):
            if start is not None and year < start.year:
                continue
            if end is not None and year > (end - pd.Timedelta(1, "us")).year:
                continue
            parts.append(_canonical(pq.read_table(path).to_pandas()))
        if not parts:
            return empty_frame()
        out = pd.concat(parts, ignore_index=True)
        mask = pd.Series(True, index=out.index)
        if start is not None:
            mask &= out["time_utc"] >= start
        if end is not None:
            mask &= out["time_utc"] < end
        return out[mask].sort_values("time_utc", kind="stable").reset_index(drop=True)

    def manifest(self, dataset_id: str, site: str, variable: str) -> Manifest | None:
        """Return the series' manifest, or ``None`` if the series does not exist."""
        path = self._dir(dataset_id, site, variable) / "manifest.json"
        if not path.is_file():
            return None
        return Manifest.from_json(path.read_text(encoding="utf-8"))

    def series_ids(self) -> list[SeriesId]:
        """Return every stored series, sorted."""
        clean = self.root / "clean"
        if not clean.is_dir():
            return []
        return sorted(
            (p.parent.parent.parent.name, p.parent.parent.name, p.parent.name)
            for p in clean.glob("*/*/*/manifest.json")
        )

    def coverage(self, dataset_id: str, site: str, variable: str, interval: timedelta) -> list[TimeRange]:
        """Return the spans that have stored rows, merged and sorted.

        A row at time ``t`` covers ``[t, t + interval)``. Rows marked
        ``missing`` count: the source was asked and had nothing, so asking
        again would only cost an API call.
        """
        times = []
        for _, path in self._year_files(self._dir(dataset_id, site, variable)):
            column = pq.read_table(path, columns=["time_utc"]).column(0).to_pandas()
            times.append(pd.DatetimeIndex(column).tz_convert("UTC").as_unit(TIME_UNIT))
        if not times:
            return []
        stamps = times[0].append(times[1:]).sort_values().unique()
        if len(stamps) == 0:
            return []
        step = int(pd.Timedelta(interval) / pd.Timedelta(1, unit=TIME_UNIT))
        starts = stamps.as_unit(TIME_UNIT).asi8
        ends = starts + step
        reach = np.maximum.accumulate(ends)
        breaks = np.flatnonzero(starts[1:] > reach[:-1]) + 1
        first = np.concatenate(([0], breaks))
        last = np.concatenate((breaks - 1, [len(starts) - 1]))
        return [
            (
                pd.Timestamp(starts[a], unit=TIME_UNIT, tz="UTC"),
                pd.Timestamp(reach[b], unit=TIME_UNIT, tz="UTC"),
            )
            for a, b in zip(first, last, strict=True)
        ]

    def missing_ranges(
        self,
        dataset_id: str,
        site: str,
        variable: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        interval: timedelta,
    ) -> list[TimeRange]:
        """Return the parts of ``[start, end)`` with no stored rows, sorted.

        The complement of ``coverage`` within the range. Returns
        ``[(start, end)]`` for a series that does not exist.

        Raises:
            ValueError: If ``start`` is not before ``end``.
        """
        start, end = _aware(start, "start"), _aware(end, "end")
        if not start < end:
            raise ValueError(f"start {start} must be before end {end}")
        gaps = []
        cursor = start
        for lo, hi in self.coverage(dataset_id, site, variable, interval):
            if hi <= cursor:
                continue
            if lo >= end:
                break
            if lo > cursor:
                gaps.append((cursor, lo))
            cursor = max(cursor, hi)
            if cursor >= end:
                break
        if cursor < end:
            gaps.append((cursor, end))
        return gaps
