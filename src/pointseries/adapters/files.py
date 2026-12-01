"""Data you got by hand: a CSV or Excel file for one site.

A utility's hourly load export, a met station's spreadsheet from NCHM, a
plant's daily output log: none of these has an API, but each deserves the
same cache, cleaning and provenance as downloaded data. ``FileAdapter``
reads one file for one site and treats it as a dataset of its own.

The file's bytes go into the raw cache like any response, and the request
description includes the file's SHA-256. Editing the file therefore makes a
new raw entry instead of a conflict, and the manifest shows exactly which
version of the file a series came from.

Excel needs the optional extra: ``uv add 'pointseries[excel]'``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from pointseries.adapters.base import Adapter, FetchRequest
from pointseries.http import HttpClient
from pointseries.provenance import Licence
from pointseries.ratelimit import RateLimiter
from pointseries.sites import Site
from pointseries.timeconv import TimeConvention
from pointseries.variables import Variable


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
        interval: timedelta = timedelta(hours=1),
        sheet: str | None = None,
        time_format: str | None = None,
        max_fill_gap: timedelta = timedelta(hours=3),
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
                in local standard time sets ``utc_offset``.
            licence: Terms the data came with. Data shared for research
                only should say ``commercial_use=False``.
            interval: The file's time step.
            sheet: Sheet name for Excel files; the first sheet if ``None``.
            time_format: ``strptime`` format for the timestamps, or ``None``
                to let pandas infer it.
            max_fill_gap: Longest gap interpolation may fill in this data.
            version: Bump when you change how this file is read.

        Raises:
            pointseries.adapters.AdapterError: If ``path`` does not exist or
                has another extension, a column maps to a variable missing
                from ``variables``, or a unit cannot convert to the
                variable's canonical unit.
        """
        raise NotImplementedError

    def plan(self, site: Site, variables: tuple[str, ...], start: pd.Timestamp, end: pd.Timestamp) -> list[FetchRequest]:
        """One request covering the whole range: files have no span limit.

        Raises:
            pointseries.adapters.AdapterError: If ``site`` is not the file's
                site, or a variable is not in ``columns``.
        """
        raise NotImplementedError

    def request_description(self, request: FetchRequest) -> dict[str, Any]:
        """Keys: ``file`` (name only, no directory), ``sha256`` of the file's
        current bytes, ``sheet``, ``site``, ``variables``, ``start`` and
        ``end`` (ISO 8601 UTC)."""
        raise NotImplementedError

    def fetch(self, request: FetchRequest, http: HttpClient, limiter: RateLimiter | None = None) -> bytes:
        """Return the file's bytes. ``http`` and ``limiter`` are unused."""
        raise NotImplementedError

    def parse(self, raw: bytes, request: FetchRequest) -> pd.DataFrame:
        """Read the file's bytes into a canonical table for the request.

        Empty cells become NaN with quality ``missing``. Timestamps convert
        with ``time_convention``; units convert per ``columns``. Rows
        outside ``[request.start, request.end)`` are dropped.

        Raises:
            pointseries.adapters.AdapterError: If the time column or a mapped
                column is absent, or a timestamp cannot be read. The message
                gives the row as ``row N``, counting the header as row 1, so
                it matches what a spreadsheet shows.
        """
        raise NotImplementedError
