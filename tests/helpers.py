"""Shared builders for the tests.

These build frames, manifests and sites directly with pandas and the
dataclasses, never through package functions, so a test fails on the
function it tests and not on a helper.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from pointseries.provenance import Licence, Manifest, RawRef, Step
from pointseries.sites import Site
from pointseries.variables import Kind, Variable

GELEPHU = Site("gelephu", 26.87, 90.49, 230.0, "Asia/Thimphu", ("bhutan", "lowland"))
THIMPHU = Site("thimphu", 27.47, 89.64, None, "Asia/Thimphu", ("bhutan",))

OPEN_LICENCE = Licence("CC BY 4.0", "https://example.org/open", "Data by Example", True)
NC_LICENCE = Licence("CC BY-NC 4.0", "https://example.org/nc", "Data by Other", False)

TEMP = Variable("temp_2m", "degC", Kind.INSTANTANEOUS, "Air temperature at 2 m", (-90.0, 60.0))
GHI = Variable("ghi", "W/m2", Kind.MEAN, "Global horizontal irradiance", (0.0, 1500.0))
RAIN = Variable("precipitation", "mm", Kind.SUM, "Precipitation over the interval", (0.0, 2000.0))

H = timedelta(hours=1)
DAY = timedelta(days=1)
Q = timedelta(minutes=15)
BT = timedelta(hours=6)
"""Bhutan standard time, UTC+6: local midnight is 18:00 UTC the day before."""


def ts(text: str) -> pd.Timestamp:
    """A UTC timestamp from an ISO string with no offset."""
    return pd.Timestamp(text, tz="UTC")


def utc(text: str) -> datetime:
    """A timezone-aware ``datetime`` in UTC."""
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def grid(start: str, periods: int, freq: str = "1h") -> pd.DatetimeIndex:
    """Regular UTC timestamps."""
    return pd.date_range(ts(start), periods=periods, freq=freq)


def make_frame(
    times: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    values: Sequence[float],
    qualities: Sequence[str] | None = None,
    *,
    site: str = "gelephu",
    variable: str = "temp_2m",
    unit: str = "degC",
    dataset_id: str = "test",
) -> pd.DataFrame:
    """A canonical table for one series. NaN values default to ``missing``."""
    values = np.asarray(values, dtype="float64")
    if qualities is None:
        qualities = ["missing" if math.isnan(v) else "ok" for v in values]
    return pd.DataFrame(
        {
            "time_utc": pd.DatetimeIndex(times),
            "site": site,
            "variable": variable,
            "value": values,
            "unit": unit,
            "quality": list(qualities),
            "dataset_id": dataset_id,
        }
    )


def make_manifest(**overrides) -> Manifest:
    """A manifest for the default series of ``make_frame``."""
    fields = dict(
        dataset_id="test",
        site="gelephu",
        variable="temp_2m",
        unit="degC",
        adapter="test",
        adapter_version="1",
        licence=OPEN_LICENCE,
    )
    fields.update(overrides)
    return Manifest(**fields)


def raw_ref(key: str = "a", fetched_at: str = "2024-01-01T00:00:00", **request) -> RawRef:
    """A raw reference whose key and hash are ``key`` repeated to 64 characters."""
    return RawRef(
        key=(key * 64)[:64],
        sha256=(key * 64)[:64],
        request=request or {"q": key},
        fetched_at=utc(fetched_at),
    )


def step(name: str = "check_range", changed: int = 0, **params) -> Step:
    return Step(name, params, changed)


def rows(frame: pd.DataFrame) -> list[tuple]:
    """Rows as plain tuples, NaN as ``None``, for order-sensitive comparison."""
    out = []
    for r in frame.itertuples(index=False):
        value = None if pd.isna(r.value) else float(r.value)
        out.append(
            (pd.Timestamp(r.time_utc), str(r.site), str(r.variable), value, str(r.unit), str(r.quality), str(r.dataset_id))
        )
    return out


def values(frame: pd.DataFrame) -> list[float | None]:
    return [None if pd.isna(v) else float(v) for v in frame["value"]]


def qualities(frame: pd.DataFrame) -> list[str]:
    return [str(q) for q in frame["quality"]]


def times(frame: pd.DataFrame) -> list[pd.Timestamp]:
    return [pd.Timestamp(t) for t in frame["time_utc"]]
