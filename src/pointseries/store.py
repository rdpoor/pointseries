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
where it came from.

Writes are atomic per file: temporary file, then rename. ``manifest.json``
is written last, so after a crash the manifest never claims rows that are
not there.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd

from pointseries.provenance import Manifest

SeriesId = tuple[str, str, str]
"""``(dataset_id, site, variable)``."""

TimeRange = tuple[pd.Timestamp, pd.Timestamp]
"""A half-open UTC range ``[start, end)``."""


class CleanStore:
    """Canonical series on disk under ``root/clean``."""

    def __init__(self, root: str | Path) -> None:
        """Use ``root`` as the store directory, creating it if needed."""
        raise NotImplementedError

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
        raise NotImplementedError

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
        raise NotImplementedError

    def manifest(self, dataset_id: str, site: str, variable: str) -> Manifest | None:
        """Return the series' manifest, or ``None`` if the series does not exist."""
        raise NotImplementedError

    def series_ids(self) -> list[SeriesId]:
        """Return every stored series, sorted."""
        raise NotImplementedError

    def coverage(self, dataset_id: str, site: str, variable: str, interval: timedelta) -> list[TimeRange]:
        """Return the spans that have stored rows, merged and sorted.

        A row at time ``t`` covers ``[t, t + interval)``. Rows marked
        ``missing`` count: the source was asked and had nothing, so asking
        again would only cost an API call.
        """
        raise NotImplementedError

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
        raise NotImplementedError
