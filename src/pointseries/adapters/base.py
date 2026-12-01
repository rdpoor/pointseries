"""The adapter interface every data source implements.

An adapter knows one source: how to ask it for data (``fetch``), how to
read its answer (``parse``), and the facts the rest of the package needs to
treat it fairly: licence, time convention, rate limits, retry policy, the
longest span one request may cover, and the longest gap interpolation may
fill in its data.

``fetch`` returns raw bytes and ``parse`` turns bytes into the canonical
table. Keeping them apart means a parser bug is fixed by parsing cached
bytes again; nothing is downloaded twice.

Writing an adapter:

1. Subclass ``Adapter`` and set the class attributes below.
2. Implement ``fetch``, ``parse`` and ``request_description``. Override
   ``cost`` if the source counts some requests as more than one call.
3. Register it with ``pointseries.adapters.register`` so sessions can
   create it by name.
4. Record real responses as fixtures and test ``parse`` against them.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import pandas as pd

from pointseries.http import HttpClient
from pointseries.provenance import Licence
from pointseries.ratelimit import RateLimiter, Window
from pointseries.retry import RetryPolicy
from pointseries.sites import Site
from pointseries.timeconv import TimeConvention
from pointseries.variables import Variable


class AdapterError(RuntimeError):
    """Raised for a request an adapter cannot serve, or a response it cannot read."""


@dataclass(frozen=True)
class FetchRequest:
    """One request to one source: a site, some variables, a time range.

    Attributes:
        site: Where.
        variables: Canonical variable names, sorted, without repeats.
        start: First instant wanted, UTC, inclusive.
        end: Instant after the last one wanted, UTC, exclusive.

    Raises:
        ValueError: On construction, if ``start`` or ``end`` is naive or not
            UTC, ``start`` is not before ``end``, or ``variables`` is empty,
            unsorted or repeats a name.
    """

    site: Site
    variables: tuple[str, ...]
    start: pd.Timestamp
    end: pd.Timestamp

    def __post_init__(self) -> None:
        """Validate the fields as the class docstring describes."""
        for name in ("start", "end"):
            value = getattr(self, name)
            stamp = pd.Timestamp(value)
            if stamp.tz is None or str(stamp.tz) != "UTC":
                raise ValueError(f"FetchRequest {name} {value} must be a timezone-aware UTC time")
            object.__setattr__(self, name, stamp)
        if not self.start < self.end:
            raise ValueError(f"FetchRequest start {self.start} must be before end {self.end}")
        variables = tuple(self.variables)
        if not variables:
            raise ValueError("FetchRequest needs at least one variable")
        if list(variables) != sorted(set(variables)):
            raise ValueError(f"FetchRequest variables must be sorted without repeats, got {variables}")
        object.__setattr__(self, "variables", variables)


class Adapter(ABC):
    """Base class for data sources.

    Class attributes a subclass sets. ``interval`` and ``max_fill_gap``
    have no default, because nothing about a source's step can be assumed:
    one source reports every 15 minutes, another once a day.

    The source's grid is whole steps of ``interval`` counted from midnight,
    1 January 1970, on the clock of ``time_convention.utc_offset``, as
    ``pointseries.timeconv.on_grid`` describes. ``parse`` puts every
    timestamp on it, and the store keeps the series on it.

    Attributes:
        name: Unique adapter name; also the ``dataset_id`` of what it
            produces. Lower case letters, digits and ``_``.
        version: Bumped whenever ``parse`` output can change, so manifests
            show which parser made a series.
        licence: Terms of the data.
        time_convention: How the source labels time, for variables that do
            not say otherwise (see ``convention_for``). Its ``utc_offset``
            is the clock of the source's grid.
        interval: The source's native step, such as 15 minutes, one hour or
            one day. Required.
        rate_limits: Windows the source enforces. Empty if none.
        retry: How to retry failed requests.
        credential_env: Name of the environment variable holding an API
            key, or ``None`` if the source needs none.
        max_span: Longest time range one request may cover, or ``None`` for
            no limit.
        max_fill_gap: Longest run of missing values ``fill_gaps`` may
            interpolate across for this source's data, such as three hours
            for hourly weather or two days for daily rainfall. Required. A
            session's hand-off can override it per call.
        step_limits: Largest believable change from one value to the next
            at this source's interval, in the canonical unit, by variable
            name, such as ``{"temp_2m": 10.0}`` for hourly temperature. A
            variable not listed gets no step-change check. The limit lives
            here and not on the variable because it depends on the
            interval.
        provisional_age: Data newer than this may still be revised by the
            source, or ``None`` if the source never revises.
        variables: The variables this adapter produces, with their
            canonical units and kinds.
    """

    name: ClassVar[str]
    version: ClassVar[str]
    licence: ClassVar[Licence]
    time_convention: ClassVar[TimeConvention]
    interval: ClassVar[timedelta]
    rate_limits: ClassVar[tuple[Window, ...]] = ()
    retry: ClassVar[RetryPolicy] = RetryPolicy()
    credential_env: ClassVar[str | None] = None
    max_span: ClassVar[timedelta | None] = None
    max_fill_gap: ClassVar[timedelta]
    step_limits: ClassVar[Mapping[str, float]] = MappingProxyType({})
    provisional_age: ClassVar[timedelta | None] = None
    variables: ClassVar[tuple[Variable, ...]] = ()

    def variable(self, name: str) -> Variable:
        """Return this adapter's definition of variable ``name``.

        Raises:
            AdapterError: If the adapter does not produce it. The message
                lists the variables it does produce.
        """
        for variable in self.variables:
            if variable.name == name:
                return variable
        known = sorted(v.name for v in self.variables)
        raise AdapterError(f"{self.name} does not produce {name!r}; it produces {known}")

    def convention_for(self, variable: str) -> TimeConvention:
        """Return the time convention for one variable.

        Defaults to ``time_convention``. Sources that label variables
        differently, such as Open-Meteo, where instantaneous values sit on
        their hour and hourly means sit on the end of their hour, override
        this. An override may change the label but never ``utc_offset``,
        so every variable of a source shares one grid.
        """
        return self.time_convention

    def plan(self, site: Site, variables: tuple[str, ...], start: pd.Timestamp, end: pd.Timestamp) -> list[FetchRequest]:
        """Split a wish into requests the source accepts.

        The default cuts ``[start, end)`` into consecutive requests no
        longer than ``max_span``, the last one possibly shorter, each for
        all ``variables`` (sorted, de-duplicated). With ``max_span`` of
        ``None`` it returns one request. Adapters whose source works in
        whole days override this to align requests to days.

        Raises:
            AdapterError: If any variable is not produced by this adapter.
            ValueError: As ``FetchRequest`` does for bad times.
        """
        names = tuple(sorted(set(variables)))
        for name in names:
            self.variable(name)
        if self.max_span is None:
            return [FetchRequest(site, names, start, end)]
        if not pd.Timestamp(start) < pd.Timestamp(end):
            raise ValueError(f"start {start} must be before end {end}")
        requests = []
        cursor = pd.Timestamp(start)
        while cursor < end:
            stop = min(cursor + self.max_span, pd.Timestamp(end))
            requests.append(FetchRequest(site, names, cursor, stop))
            cursor = stop
        return requests

    def cost(self, request: FetchRequest) -> float:
        """Return how many calls the source will count for this request.

        The default is 1.0. The rate limiter takes this many units.
        """
        return 1.0

    def is_provisional(self, request: FetchRequest, now: pd.Timestamp) -> bool:
        """True if any part of the request falls within ``provisional_age`` of ``now``.

        That is, if ``request.end`` is later than ``now - provisional_age``.
        Always ``False`` when ``provisional_age`` is ``None``. Provisional
        requests are cached under the fetch date (a vintage), so each
        revision keeps its own raw file.
        """
        if self.provisional_age is None:
            return False
        return request.end > pd.Timestamp(now) - self.provisional_age

    def credential(self) -> str | None:
        """Return the API key from ``credential_env``, or ``None`` if none is needed.

        Raises:
            AdapterError: If ``credential_env`` is set but the variable is
                missing or empty. The message names the variable and never
                prints a value.
        """
        if self.credential_env is None:
            return None
        value = os.environ.get(self.credential_env, "")
        if not value:
            raise AdapterError(f"{self.name} needs an API key in the environment variable {self.credential_env}")
        return value

    def limiter(self, state_dir: str | Path | None = None) -> RateLimiter:
        """Build a rate limiter from ``rate_limits``.

        With ``state_dir``, the limiter's log lives in
        ``state_dir/<name>.json`` so daily allowances survive restarts.
        """
        state_path = Path(state_dir) / f"{self.name}.json" if state_dir is not None else None
        return RateLimiter(self.name, self.rate_limits, state_path=state_path)

    @abstractmethod
    def request_description(self, request: FetchRequest) -> dict[str, Any]:
        """Describe a request as plain JSON values, without secrets.

        This is what the raw cache key is made from and what provenance
        records, so it must hold everything that changes the response
        (coordinates, variables, dates, units asked for) and nothing that
        does not (API keys, user agents).
        """

    @abstractmethod
    def fetch(self, request: FetchRequest, http: HttpClient, limiter: RateLimiter | None = None) -> bytes:
        """Ask the source for the request and return the response body unchanged.

        Uses ``http`` for network access, passing ``limiter``, ``self.retry``
        and ``self.cost(request)``, and any credential as a secret
        parameter.

        Raises:
            pointseries.http.FetchError: As ``HttpClient.get`` does.
            AdapterError: If a credential is required and missing.
        """

    @abstractmethod
    def parse(self, raw: bytes, request: FetchRequest) -> pd.DataFrame:
        """Turn a response body into a canonical table for this request.

        The result holds one row per native interval per requested
        variable, for ``request.site``, within ``[request.start,
        request.end)``; values in canonical units; ``time_utc`` converted
        with ``convention_for(variable).to_utc_start(times, interval)``, so
        it lies on the source's grid; quality ``ok``, or ``missing``
        with NaN where the source gave no value; ``dataset_id`` set to
        ``name``.

        Raises:
            AdapterError: If the body is an error message from the source or
                cannot be read. The message quotes the source's own reason
                when it gives one.
        """
