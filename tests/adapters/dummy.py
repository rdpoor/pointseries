"""A small adapter for tests: synthetic hourly data from a fake HTTP endpoint."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import timedelta
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pointseries.adapters.base import Adapter, FetchRequest
from pointseries.http import HttpClient
from pointseries.provenance import Licence
from pointseries.ratelimit import RateLimiter
from pointseries.timeconv import TimeConvention
from pointseries.variables import Variable
from tests.helpers import GHI, OPEN_LICENCE, TEMP

URL = "https://dummy.example.org/v1/data"


class DummyAdapter(Adapter):
    """Serves ``temp_2m`` and ``ghi`` from ``URL``; the body is JSON rows.

    ``parse`` is written plainly with pandas so tests of other code do not
    depend on unfinished package functions.
    """

    name: ClassVar[str] = "dummy"
    version: ClassVar[str] = "1"
    licence: ClassVar[Licence] = OPEN_LICENCE
    time_convention: ClassVar[TimeConvention] = TimeConvention()
    interval: ClassVar[timedelta] = timedelta(hours=1)
    max_fill_gap: ClassVar[timedelta] = timedelta(hours=3)
    step_limits: ClassVar[Mapping[str, float]] = MappingProxyType({"temp_2m": 10.0})
    variables: ClassVar[tuple[Variable, ...]] = (TEMP, GHI)

    def request_description(self, request: FetchRequest) -> dict[str, Any]:
        return {
            "url": URL,
            "site": request.site.name,
            "variables": list(request.variables),
            "start": request.start.isoformat(),
            "end": request.end.isoformat(),
        }

    def fetch(self, request: FetchRequest, http: HttpClient, limiter: RateLimiter | None = None) -> bytes:
        d = self.request_description(request)
        params = {k: (",".join(v) if isinstance(v, list) else str(v)) for k, v in d.items() if k != "url"}
        return http.get(URL, params=params, limiter=limiter, policy=self.retry, cost=self.cost(request))

    def parse(self, raw: bytes, request: FetchRequest) -> pd.DataFrame:
        doc = json.loads(raw)
        frames = []
        for var in request.variables:
            unit = {v.name: v for v in self.variables}[var].unit
            t = pd.to_datetime(doc["time"], utc=True)
            v = np.array([np.nan if x is None else float(x) for x in doc[var]], dtype="float64")
            frames.append(
                pd.DataFrame(
                    {
                        "time_utc": t,
                        "site": request.site.name,
                        "variable": var,
                        "value": v,
                        "unit": unit,
                        "quality": np.where(np.isnan(v), "missing", "ok"),
                        "dataset_id": self.name,
                    }
                )
            )
        out = pd.concat(frames, ignore_index=True)
        keep = (out["time_utc"] >= request.start) & (out["time_utc"] < request.end)
        return out[keep].reset_index(drop=True)


def body_for(params: dict[str, str], *, gaps: dict[str, set[str]] | None = None) -> bytes:
    """Build the JSON body the dummy endpoint returns for a query.

    Values are deterministic: temp_2m is 20 plus the hour of day mod 5;
    ghi is 100 times the hour of day mod 10. ``gaps`` maps a variable to
    ISO timestamps (``"2024-01-01T05:00"``) to return as null.
    """
    start = pd.Timestamp(params["start"])
    end = pd.Timestamp(params["end"])
    times = pd.date_range(start, end, freq="1h", inclusive="left")
    out: dict[str, list] = {"time": [t.strftime("%Y-%m-%dT%H:%M") + "Z" for t in times]}
    for var in params["variables"].split(","):
        vals = []
        for t in times:
            key = t.strftime("%Y-%m-%dT%H:%M")
            if gaps and key in gaps.get(var, set()):
                vals.append(None)
            elif var == "temp_2m":
                vals.append(20.0 + t.hour % 5)
            else:
                vals.append(100.0 * (t.hour % 10))
        out[var] = vals
    return json.dumps(out).encode()


def span_of(days: int) -> timedelta:
    return timedelta(days=days)
