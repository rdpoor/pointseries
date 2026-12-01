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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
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


class Adapter(ABC):
    """Base class for data sources.

    Class attributes a subclass sets:

    Attributes:
        name: Unique adapter name; also the ``dataset_id`` of what it
            produces. Lower case letters, digits and ``_``.
        version: Bumped whenever ``parse`` output can change, so manifests
            show which parser made a series.
        licence: Terms of the data.
        time_convention: How the source labels time, for variables that do
            not say otherwise (see ``convention_for``).
        interval: The source's native step, such as one hour.
        rate_limits: Windows the source enforces. Empty if none.
        retry: How to retry failed requests.
        credential_env: Name of the environment variable holding an API
            key, or ``None`` if the source needs none.
        max_span: Longest time range one request may cover, or ``None`` for
            no limit.
        max_fill_gap: Longest run of missing values ``fill_gaps`` may
            interpolate across for this source's data. A session's
            hand-off can override it per call.
        provisional_age: Data newer than this may still be revised by the
            source, or ``None`` if the source never revises.
        variables: The variables this adapter produces, with their
            canonical units and kinds.
    """

    name: ClassVar[str]
    version: ClassVar[str]
    licence: ClassVar[Licence]
    time_convention: ClassVar[TimeConvention]
    interval: ClassVar[timedelta] = timedelta(hours=1)
    rate_limits: ClassVar[tuple[Window, ...]] = ()
    retry: ClassVar[RetryPolicy] = RetryPolicy()
    credential_env: ClassVar[str | None] = None
    max_span: ClassVar[timedelta | None] = None
    max_fill_gap: ClassVar[timedelta] = timedelta(hours=3)
    provisional_age: ClassVar[timedelta | None] = None
    variables: ClassVar[tuple[Variable, ...]] = ()

    def variable(self, name: str) -> Variable:
        """Return this adapter's definition of variable ``name``.

        Raises:
            AdapterError: If the adapter does not produce it. The message
                lists the variables it does produce.
        """
        raise NotImplementedError

    def convention_for(self, variable: str) -> TimeConvention:
        """Return the time convention for one variable.

        Defaults to ``time_convention``. Sources that label variables
        differently, such as Open-Meteo, where instantaneous values sit on
        their hour and hourly means sit on the end of their hour, override
        this.
        """
        raise NotImplementedError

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
        raise NotImplementedError

    def cost(self, request: FetchRequest) -> float:
        """Return how many calls the source will count for this request.

        The default is 1.0. The rate limiter takes this many units.
        """
        raise NotImplementedError

    def is_provisional(self, request: FetchRequest, now: pd.Timestamp) -> bool:
        """True if any part of the request falls within ``provisional_age`` of ``now``.

        That is, if ``request.end`` is later than ``now - provisional_age``.
        Always ``False`` when ``provisional_age`` is ``None``. Provisional
        requests are cached under the fetch date (a vintage), so each
        revision keeps its own raw file.
        """
        raise NotImplementedError

    def credential(self) -> str | None:
        """Return the API key from ``credential_env``, or ``None`` if none is needed.

        Raises:
            AdapterError: If ``credential_env`` is set but the variable is
                missing or empty. The message names the variable and never
                prints a value.
        """
        raise NotImplementedError

    def limiter(self, state_dir: str | Path | None = None) -> RateLimiter:
        """Build a rate limiter from ``rate_limits``.

        With ``state_dir``, the limiter's log lives in
        ``state_dir/<name>.json`` so daily allowances survive restarts.
        """
        raise NotImplementedError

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
        with ``convention_for(variable)``; quality ``ok``, or ``missing``
        with NaN where the source gave no value; ``dataset_id`` set to
        ``name``.

        Raises:
            AdapterError: If the body is an error message from the source or
                cannot be read. The message quotes the source's own reason
                when it gives one.
        """
