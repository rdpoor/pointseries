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

import hashlib
import json
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime
from importlib.metadata import PackageNotFoundError, distribution
from typing import Any

import pandas as pd

_TABLE_COLUMNS = (
    "dataset_id",
    "site",
    "variable",
    "unit",
    "adapter",
    "adapter_version",
    "licence",
    "commercial_use",
    "attribution",
    "synthetic",
    "raw_files",
    "first_fetched",
    "last_fetched",
    "steps",
    "digest",
)


def _utc_iso(value: datetime) -> str:
    """ISO 8601 text of an aware datetime, converted to UTC."""
    if value.tzinfo is None:
        raise ValueError(f"datetime {value} has no time zone; manifests store UTC instants")
    return value.astimezone(UTC).isoformat()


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
        citation: The references the source asks a publication to cite,
            one per line, with DOIs where the source gives them. Empty if
            none is known.
    """

    name: str
    url: str
    attribution: str
    commercial_use: bool
    citation: str = ""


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
        doc = self._to_doc()
        doc.pop("created_at")
        text = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _to_doc(self) -> dict[str, Any]:
        """The manifest as JSON-friendly Python objects."""
        return {
            "dataset_id": self.dataset_id,
            "site": self.site,
            "variable": self.variable,
            "unit": self.unit,
            "adapter": self.adapter,
            "adapter_version": self.adapter_version,
            "licence": asdict(self.licence),
            "synthetic": self.synthetic,
            "raw": [
                {
                    "key": r.key,
                    "sha256": r.sha256,
                    "request": r.request,
                    "fetched_at": _utc_iso(r.fetched_at),
                    "vintage": r.vintage.isoformat() if r.vintage else None,
                }
                for r in self.raw
            ],
            "steps": [asdict(st) for st in self.steps],
            "parents": list(self.parents),
            "pointseries_version": self.pointseries_version,
            "created_at": _utc_iso(self.created_at) if self.created_at else None,
        }

    def to_json(self) -> str:
        """Serialize to JSON. Datetimes become ISO 8601 strings in UTC."""
        return json.dumps(self._to_doc(), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        """Rebuild a manifest from ``to_json`` output.

        ``Manifest.from_json(m.to_json()) == m`` for every manifest ``m``.

        Raises:
            ValueError: If the text is not a manifest.
        """
        try:
            doc = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"manifest is not valid JSON: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError("manifest JSON must be an object")
        try:
            created = doc.get("created_at")
            return cls(
                dataset_id=doc["dataset_id"],
                site=doc["site"],
                variable=doc["variable"],
                unit=doc["unit"],
                adapter=doc["adapter"],
                adapter_version=doc["adapter_version"],
                licence=Licence(**doc["licence"]),
                synthetic=bool(doc.get("synthetic", False)),
                raw=tuple(
                    RawRef(
                        key=r["key"],
                        sha256=r["sha256"],
                        request=r["request"],
                        fetched_at=datetime.fromisoformat(r["fetched_at"]),
                        vintage=date.fromisoformat(r["vintage"]) if r.get("vintage") else None,
                    )
                    for r in doc.get("raw", [])
                ),
                steps=tuple(Step(**st) for st in doc.get("steps", [])),
                parents=tuple(doc.get("parents", [])),
                pointseries_version=doc.get("pointseries_version", ""),
                created_at=datetime.fromisoformat(created) if created else None,
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"manifest JSON is missing or has a malformed field: {exc!r}") from exc

    def with_step(self, step: Step) -> Manifest:
        """Return a copy with ``step`` appended to ``steps``."""
        return replace(self, steps=(*self.steps, step))

    def merge_raw(self, other: Manifest) -> Manifest:
        """Return a copy whose ``raw`` adds the raw files of ``other``.

        Used when new rows are added to a stored series. Raw files are
        de-duplicated by key and sorted by ``fetched_at``. Everything else
        comes from ``self``.

        Raises:
            ValueError: If ``other`` describes a different series (dataset,
                site, variable), adapter or unit.
        """
        fields = ("dataset_id", "site", "variable", "adapter", "unit")
        differ = [f for f in fields if getattr(self, f) != getattr(other, f)]
        if differ:
            raise ValueError(
                "cannot merge raw files of a different series: "
                + ", ".join(f"{f} {getattr(self, f)!r} vs {getattr(other, f)!r}" for f in differ)
            )
        by_key: dict[str, RawRef] = {}
        for ref in (*self.raw, *other.raw):
            by_key.setdefault(ref.key, ref)
        return replace(self, raw=tuple(sorted(by_key.values(), key=lambda r: r.fetched_at)))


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
    parents': ``commercial_use`` only if every parent allows it, ``name``,
    ``url`` and ``attribution`` joined with ``"; "`` from the distinct
    values in first-seen order, and ``citation`` the distinct citation
    lines of every parent, in first-seen order, one per line. ``adapter_version`` and
    ``pointseries_version`` are ``framework_revision()``, and
    ``created_at`` is now.

    Raises:
        ValueError: If ``parents`` is empty.
    """
    parents = list(parents)
    if not parents:
        raise ValueError("derive() needs at least one parent manifest")
    licences = [p.licence for p in parents]
    licence = Licence(
        name="; ".join(dict.fromkeys(lic.name for lic in licences)),
        url="; ".join(dict.fromkeys(lic.url for lic in licences)),
        attribution="; ".join(dict.fromkeys(lic.attribution for lic in licences)),
        commercial_use=all(lic.commercial_use for lic in licences),
        citation="\n".join(_citation_lines(licences)),
    )
    return Manifest(
        dataset_id=dataset_id,
        site=site,
        variable=variable,
        unit=unit,
        adapter="derived",
        adapter_version=framework_revision(),
        licence=licence,
        synthetic=any(p.synthetic for p in parents),
        steps=(step,),
        parents=tuple(p.digest() for p in parents),
        pointseries_version=framework_revision(),
        created_at=datetime.now(UTC),
    )


def check_licences(manifests: Iterable[Manifest], *, commercial: bool) -> list[str]:
    """Warn about data whose licence does not fit the run.

    For a commercial run, issues one ``LicenceWarning`` per manifest whose
    licence forbids commercial use, and returns the warning texts. Each
    text names the dataset, site, variable and licence. For a
    non-commercial run, warns about nothing and returns an empty list.
    """
    if not commercial:
        return []
    texts = []
    for m in manifests:
        if not m.licence.commercial_use:
            text = (
                f"{m.dataset_id}/{m.site}/{m.variable} is under {m.licence.name} "
                f"({m.licence.url}), which does not allow commercial use"
            )
            warnings.warn(text, LicenceWarning, stacklevel=2)
            texts.append(text)
    return texts


def attributions(manifests: Iterable[Manifest]) -> list[str]:
    """Return the distinct attribution texts, in first-seen order.

    Ready to paste under a figure.
    """
    return list(dict.fromkeys(m.licence.attribution for m in manifests))


def citations(manifests: Iterable[Manifest]) -> list[str]:
    """Return the distinct references to cite, one per entry, in first-seen order.

    Each licence's ``citation`` is split into lines; blank lines and
    surrounding spaces are dropped. Ready for a reference list or a
    data-availability statement.
    """
    return _citation_lines(m.licence for m in manifests)


def _citation_lines(licences: Iterable[Licence]) -> list[str]:
    """Distinct, stripped, non-blank citation lines in first-seen order."""
    lines = (line.strip() for lic in licences for line in lic.citation.splitlines())
    return list(dict.fromkeys(line for line in lines if line))


def provenance_table(manifests: Iterable[Manifest]) -> pd.DataFrame:
    """Return one row per manifest, for display under a result.

    Columns, in order: ``dataset_id``, ``site``, ``variable``, ``unit``,
    ``adapter``, ``adapter_version``, ``licence``, ``commercial_use``,
    ``attribution``, ``synthetic``, ``raw_files`` (count),
    ``first_fetched``, ``last_fetched`` (UTC, or NaT if no raw files),
    ``steps`` (step names joined with ``" > "``), ``digest`` (first 12 hex
    characters). Rows keep the order given.
    """
    records = []
    for m in manifests:
        fetched = [pd.Timestamp(r.fetched_at).tz_convert("UTC") for r in m.raw]
        records.append(
            {
                "dataset_id": m.dataset_id,
                "site": m.site,
                "variable": m.variable,
                "unit": m.unit,
                "adapter": m.adapter,
                "adapter_version": m.adapter_version,
                "licence": m.licence.name,
                "commercial_use": m.licence.commercial_use,
                "attribution": m.licence.attribution,
                "synthetic": m.synthetic,
                "raw_files": len(m.raw),
                "first_fetched": min(fetched) if fetched else pd.NaT,
                "last_fetched": max(fetched) if fetched else pd.NaT,
                "steps": " > ".join(st.name for st in m.steps),
                "digest": m.digest()[:12],
            }
        )
    return pd.DataFrame.from_records(records, columns=list(_TABLE_COLUMNS))


def framework_revision() -> str:
    """Return the installed pointseries version, with its git commit if known.

    ``"0.1.0"`` for a plain install; ``"0.1.0+g1a2b3c4"`` (seven-character
    commit) when the package was installed from a git checkout or URL and
    the commit is recorded in its install metadata. ``"0+unknown"`` if the
    package is imported without being installed.
    """
    try:
        dist = distribution("pointseries")
    except PackageNotFoundError:
        return "0+unknown"
    revision = dist.version
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
    except json.JSONDecodeError:
        direct = {}
    commit = (direct.get("vcs_info") or {}).get("commit_id", "")
    if commit:
        revision += f"+g{commit[:7]}"
    return revision
