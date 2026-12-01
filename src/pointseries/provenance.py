"""Provenance: where every series came from and what was done to it.

Each stored series (one dataset, one site, one variable) carries its own
``Manifest``. Nothing is shared across a batch: twenty sites fetched in one
run get twenty manifests, each naming its own raw files.

A manifest records the adapter and its version, the licence, every raw file
the series was parsed from (by cache key and SHA-256), each cleaning step
with its parameters and how many values it changed, and whether any values
are synthetic. A series derived from others lists their manifest digests as
parents, so a number in a result traces back, step by step, to bytes on
disk.

Licences travel with the data. ``check_licences`` warns, and does not stop,
when non-commercial data reaches a commercial run; the warning text goes
into the result's manifest too, so it cannot be lost with the console
output.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd


class LicenceWarning(UserWarning):
    """Issued when data whose licence forbids commercial use meets a commercial run."""


@dataclass(frozen=True)
class Licence:
    """The terms a dataset comes under.

    Attributes:
        name: Short licence name, such as ``"CC BY 4.0"``.
        url: Where the terms are published.
        attribution: Text the licence asks users to show, such as
            ``"Weather data by Open-Meteo.com"``.
        commercial_use: ``True`` only if the terms allow paid work.
    """

    name: str
    url: str
    attribution: str
    commercial_use: bool


@dataclass(frozen=True)
class RawRef:
    """A pointer from a manifest to one raw file in the cache.

    Fields mirror ``pointseries.cache.RawRecord``, without the local path,
    so a manifest stays valid when the cache directory moves.
    """

    key: str
    sha256: str
    request: dict[str, Any]
    fetched_at: datetime
    vintage: date | None = None


@dataclass(frozen=True)
class Step:
    """One processing step applied to a series.

    Attributes:
        name: The function that ran, such as ``"fill_gaps"``.
        params: Its parameters, JSON-friendly, such as
            ``{"max_gap": "PT3H"}``. Durations are ISO 8601 strings.
        changed: How many values it changed or flagged.
        note: Optional free text, such as a licence warning.
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    changed: int = 0
    note: str = ""


@dataclass(frozen=True)
class Manifest:
    """The full history of one series.

    Attributes:
        dataset_id: Adapter name, or a name chosen for a derived series.
        site: Site name.
        variable: Variable name.
        unit: Canonical unit of the values.
        adapter: Name of the adapter that fetched the raw data, or
            ``"derived"``.
        adapter_version: That adapter's version string.
        licence: The terms the data comes under.
        synthetic: ``True`` if any value was generated rather than measured
            or modelled by the source, such as test data or a stand-in
            series. Synthetic data never shares a dataset_id with real data.
        raw: Raw files the series was parsed from, oldest fetch first.
        steps: Processing steps, in the order they ran.
        parents: Digests of the manifests a derived series was built from.
        pointseries_version: ``framework_revision()`` at the time of
            writing.
        created_at: When the manifest was made, timezone-aware UTC.
    """

    dataset_id: str
    site: str
    variable: str
    unit: str
    adapter: str
    adapter_version: str
    licence: Licence
    synthetic: bool = False
    raw: tuple[RawRef, ...] = ()
    steps: tuple[Step, ...] = ()
    parents: tuple[str, ...] = ()
    pointseries_version: str = ""
    created_at: datetime | None = None

    def digest(self) -> str:
        """Return a SHA-256 hex digest of the manifest's content.

        ``created_at`` is left out, so two manifests describing the same
        data and history have the same digest whenever they were written.
        """
        raise NotImplementedError

    def to_json(self) -> str:
        """Serialize to JSON. Datetimes become ISO 8601 strings in UTC."""
        raise NotImplementedError

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        """Rebuild a manifest from ``to_json`` output.

        ``Manifest.from_json(m.to_json()) == m`` for every manifest ``m``.

        Raises:
            ValueError: If the text is not a manifest.
        """
        raise NotImplementedError

    def with_step(self, step: Step) -> Manifest:
        """Return a copy with ``step`` appended to ``steps``."""
        raise NotImplementedError

    def merge_raw(self, other: Manifest) -> Manifest:
        """Return a copy whose ``raw`` adds the raw files of ``other``.

        Used when new rows are added to a stored series. Raw files are
        de-duplicated by key and sorted by ``fetched_at``. Everything else
        comes from ``self``.

        Raises:
            ValueError: If ``other`` describes a different series (dataset,
                site, variable), adapter or unit.
        """
        raise NotImplementedError


def derive(
    parents: Sequence[Manifest],
    *,
    dataset_id: str,
    site: str,
    variable: str,
    unit: str,
    step: Step,
) -> Manifest:
    """Build the manifest of a series computed from other series.

    The result has ``adapter="derived"``, ``parents`` set to the parents'
    digests in the order given, ``steps=(step,)``, and ``synthetic`` true if
    any parent is synthetic. Its licence is the most restrictive of the
    parents': ``commercial_use`` only if every parent allows it, ``name``
    and ``attribution`` joined with ``"; "`` from the distinct values in
    first-seen order.

    Raises:
        ValueError: If ``parents`` is empty.
    """
    raise NotImplementedError


def check_licences(manifests: Iterable[Manifest], *, commercial: bool) -> list[str]:
    """Warn about data whose licence does not fit the run.

    For a commercial run, issues one ``LicenceWarning`` per manifest whose
    licence forbids commercial use, and returns the warning texts. Each
    text names the dataset, site, variable and licence. For a
    non-commercial run, warns about nothing and returns an empty list.
    """
    raise NotImplementedError


def attributions(manifests: Iterable[Manifest]) -> list[str]:
    """Return the distinct attribution texts, in first-seen order.

    Ready to paste under a figure.
    """
    raise NotImplementedError


def provenance_table(manifests: Iterable[Manifest]) -> pd.DataFrame:
    """Return one row per manifest, for display under a result.

    Columns, in order: ``dataset_id``, ``site``, ``variable``, ``unit``,
    ``adapter``, ``adapter_version``, ``licence``, ``commercial_use``,
    ``attribution``, ``synthetic``, ``raw_files`` (count),
    ``first_fetched``, ``last_fetched`` (UTC, or NaT if no raw files),
    ``steps`` (step names joined with ``" > "``), ``digest`` (first 12 hex
    characters). Rows keep the order given.
    """
    raise NotImplementedError


def framework_revision() -> str:
    """Return the installed pointseries version, with its git commit if known.

    ``"0.1.0"`` for a plain install; ``"0.1.0+g1a2b3c4"`` (seven-character
    commit) when the package was installed from a git checkout or URL and
    the commit is recorded in its install metadata.
    """
    raise NotImplementedError
