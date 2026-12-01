"""Open-Meteo historical weather: hourly reanalysis at any latitude and longitude.

Endpoint: ``https://archive-api.open-meteo.com/v1/archive``. The archive is
built mainly on ECMWF's ERA5, so this adapter gives ERA5 point extraction
without the Copernicus queue.

Terms (checked 2026-12-01 at https://open-meteo.com/en/terms and
https://open-meteo.com/en/pricing): the free API is for non-commercial use
only, with fewer than 10,000 calls a day, 5,000 an hour and 600 a minute,
and data under CC BY 4.0. A request for more than 10 variables, or more
than two weeks at one site, counts as more than one call, in fractions: 15
variables over two weeks is 1.5 calls, and over four weeks 3.0.
``cost`` follows those two published examples:
``max(1, variables / 10) * max(1, days / 14)``.

Time labels: the API returns naive ISO timestamps in the zone requested;
this adapter always asks for GMT. Instantaneous variables (temperature,
wind) are labelled at their instant. Hourly means and sums (radiation,
precipitation) cover the preceding hour, so they are labelled at the end of
their interval and shifted back one hour on parsing.

Recent data: ERA5 settles about three months after the fact, so requests
reaching into the last 90 days are provisional.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
from types import MappingProxyType
from typing import Any, ClassVar

import pandas as pd

from pointseries.adapters.base import Adapter, FetchRequest
from pointseries.http import HttpClient
from pointseries.provenance import Licence
from pointseries.ratelimit import RateLimiter, Window
from pointseries.sites import Site
from pointseries.timeconv import Label, TimeConvention
from pointseries.variables import Kind, Variable

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

API_NAMES: dict[str, str] = {
    "temp_2m": "temperature_2m",
    "ghi": "shortwave_radiation",
    "dni": "direct_normal_irradiance",
    "dhi": "diffuse_radiation",
    "wind_speed_10m": "wind_speed_10m",
    "wind_speed_100m": "wind_speed_100m",
    "wind_direction_100m": "wind_direction_100m",
    "precipitation": "precipitation",
    "cloud_cover": "cloud_cover",
}
"""Canonical variable name to Open-Meteo hourly variable name."""


class OpenMeteoArchive(Adapter):
    """Adapter for Open-Meteo's historical weather API (free tier).

    It stores the hourly series. Daily or other coarser series come from
    ``PointSeries.frame`` resampling them, so one download serves every
    interval a project asks for.
    """

    name: ClassVar[str] = "open_meteo_archive"
    version: ClassVar[str] = "1"
    licence: ClassVar[Licence] = Licence(
        name="CC BY 4.0",
        url="https://open-meteo.com/en/terms",
        attribution="Weather data by Open-Meteo.com",
        commercial_use=False,
    )
    time_convention: ClassVar[TimeConvention] = TimeConvention(label=Label.INSTANT)
    interval: ClassVar[timedelta] = timedelta(hours=1)
    rate_limits: ClassVar[tuple[Window, ...]] = (
        Window(600, timedelta(minutes=1)),
        Window(5_000, timedelta(hours=1)),
        Window(10_000, timedelta(days=1)),
    )
    max_span: ClassVar[timedelta | None] = timedelta(days=366)
    max_fill_gap: ClassVar[timedelta] = timedelta(hours=3)
    provisional_age: ClassVar[timedelta | None] = timedelta(days=90)
    step_limits: ClassVar[Mapping[str, float]] = MappingProxyType(
        {"temp_2m": 10.0, "wind_speed_10m": 20.0, "wind_speed_100m": 25.0}
    )
    variables: ClassVar[tuple[Variable, ...]] = (
        Variable("temp_2m", "degC", Kind.INSTANTANEOUS, "Air temperature at 2 m", (-90.0, 60.0)),
        Variable("ghi", "W/m2", Kind.MEAN, "Global horizontal irradiance", (0.0, 1500.0)),
        Variable("dni", "W/m2", Kind.MEAN, "Direct normal irradiance", (0.0, 1500.0)),
        Variable("dhi", "W/m2", Kind.MEAN, "Diffuse horizontal irradiance", (0.0, 1000.0)),
        Variable("wind_speed_10m", "m/s", Kind.INSTANTANEOUS, "Wind speed at 10 m", (0.0, 100.0)),
        Variable("wind_speed_100m", "m/s", Kind.INSTANTANEOUS, "Wind speed at 100 m", (0.0, 120.0)),
        Variable("wind_direction_100m", "deg", Kind.INSTANTANEOUS, "Wind direction at 100 m, from", (0.0, 360.0)),
        Variable("precipitation", "mm", Kind.SUM, "Precipitation over the interval", (0.0, 2000.0)),
        Variable("cloud_cover", "%", Kind.INSTANTANEOUS, "Total cloud cover", (0.0, 100.0)),
    )

    def convention_for(self, variable: str) -> TimeConvention:
        """Instantaneous variables: labelled at the instant. Means and sums: end of hour.

        Raises:
            pointseries.adapters.AdapterError: For a variable this adapter
                does not produce.
        """
        raise NotImplementedError

    def plan(self, site: Site, variables: tuple[str, ...], start: pd.Timestamp, end: pd.Timestamp) -> list[FetchRequest]:
        """Split into requests of whole UTC days, at most ``max_span`` each.

        The API works in calendar dates, so the wanted range is widened to
        whole days: ``start`` rounds down to 00:00 UTC and ``end`` rounds up
        to the next 00:00 UTC (unchanged if already midnight). That range is
        then cut into consecutive requests of at most ``max_span``, the last
        possibly shorter. The first and last requests may therefore reach a
        little outside ``[start, end)``; ``parse`` keeps every row inside
        its request, and the store keeps them all.
        """
        raise NotImplementedError

    def cost(self, request: FetchRequest) -> float:
        """``max(1, variables / 10) * max(1, days / 14)``, per the module docstring.

        ``variables`` is the number of variables in the request. ``days`` is
        the number of dates the query asks for, ``start_date`` to
        ``end_date`` inclusive, as ``request_description`` writes them;
        that is what the API counts, and it is one more than the days in
        the request.
        """
        raise NotImplementedError

    def request_description(self, request: FetchRequest) -> dict[str, Any]:
        """The query sent to the API, as a dict.

        Keys: ``url``, ``latitude``, ``longitude``, ``start_date`` and
        ``end_date`` (ISO dates, both inclusive), ``hourly`` (Open-Meteo
        names, comma-separated, in the order of ``request.variables``),
        ``timezone`` (``"GMT"``) and ``wind_speed_unit`` (``"ms"``).

        ``end_date`` is one day past the last day of the request, so that
        the end-labelled value for the request's final hour (which carries
        the next day's 00:00 label) arrives too.
        """
        raise NotImplementedError

    def fetch(self, request: FetchRequest, http: HttpClient, limiter: RateLimiter | None = None) -> bytes:
        """GET the archive endpoint with the parameters of ``request_description``.

        No credential: the free tier needs no key.
        """
        raise NotImplementedError

    def parse(self, raw: bytes, request: FetchRequest) -> pd.DataFrame:
        """Read the API's JSON into a canonical table.

        Reads ``hourly.time`` and one array per requested variable. ``null``
        becomes NaN with quality ``missing``. Timestamps are shifted per
        ``convention_for``, then rows outside ``[request.start,
        request.end)`` are dropped.

        Raises:
            pointseries.adapters.AdapterError: If the JSON has
                ``"error": true`` (quoting its ``reason``), lacks the
                ``hourly`` block or a requested variable, or reports a unit
                other than the one asked for (``°C``, ``W/m²``, ``m/s``,
                ``°``, ``mm``, ``%``).
        """
        raise NotImplementedError
