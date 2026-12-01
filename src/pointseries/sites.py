"""Named sites: the places every series belongs to.

A site is a point on the ground with a short name. Every series in
pointseries hangs off a site name, so coordinates live in one place and a
typo in a latitude can only happen once.

The calling project keeps its own list of sites, usually as a YAML file::

    - name: gelephu
      latitude: 26.87
      longitude: 90.49
      elevation_m: 230
      timezone: Asia/Thimphu
      tags: [bhutan, lowland]
    - name: thimphu
      latitude: 27.47
      longitude: 89.64
      timezone: Asia/Thimphu

The package itself ships no sites.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

_NAME = re.compile(r"[a-z][a-z0-9_-]*\Z")


class SiteError(ValueError):
    """Raised for an invalid site definition or an unknown site name."""


@dataclass(frozen=True)
class Site:
    """One named point.

    Attributes:
        name: Short identifier, used in file paths and column labels. Lower
            case letters, digits, ``_`` and ``-`` only; must start with a
            letter. Example: ``"gelephu"``.
        latitude: Degrees north, from -90 to 90 inclusive.
        longitude: Degrees east, from -180 to 180 inclusive.
        elevation_m: Metres above sea level, or ``None`` if unknown.
        timezone: IANA zone name for local display, such as
            ``"Asia/Thimphu"``. Defaults to ``"UTC"``. Stored data is always
            UTC; this field only helps a reader label local time.
        tags: Free-form labels for grouping sites, such as ``("bhutan",)``.

    Raises:
        SiteError: On construction, if ``name`` breaks the naming rule,
            ``latitude`` or ``longitude`` is out of range, or ``timezone``
            is not a known IANA zone.
    """

    name: str
    latitude: float
    longitude: float
    elevation_m: float | None = None
    timezone: str = "UTC"
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Validate the fields as the class docstring describes."""
        if not isinstance(self.name, str) or not _NAME.match(self.name):
            raise SiteError(
                f"invalid site name {self.name!r}: use lower case letters, digits, "
                "'_' and '-', starting with a letter"
            )
        if not -90.0 <= self.latitude <= 90.0:
            raise SiteError(f"site {self.name!r}: latitude {self.latitude} is outside -90..90")
        if not -180.0 <= self.longitude <= 180.0:
            raise SiteError(f"site {self.name!r}: longitude {self.longitude} is outside -180..180")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
            raise SiteError(f"site {self.name!r}: unknown timezone {self.timezone!r}") from exc
        object.__setattr__(self, "tags", tuple(self.tags))


class SiteRegistry:
    """An ordered, read-only collection of sites, looked up by name.

    Iterating yields sites in the order they were given. Names are unique.
    """

    def __init__(self, sites: Iterable[Site]) -> None:
        """Build a registry from sites.

        Raises:
            SiteError: If two sites share a name.
        """
        self._sites: dict[str, Site] = {}
        for site in sites:
            if site.name in self._sites:
                raise SiteError(f"duplicate site name {site.name!r}")
            self._sites[site.name] = site

    @classmethod
    def from_dicts(cls, items: Iterable[Mapping[str, Any]]) -> SiteRegistry:
        """Build a registry from mappings with the same keys as ``Site``.

        ``tags`` may be given as a list; it is stored as a tuple. Unknown
        keys raise ``SiteError`` so that a misspelled ``latitdue`` cannot
        slip through.
        """
        allowed = {f.name for f in fields(Site)}
        sites = []
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise SiteError(f"site entry {index} is not a mapping: {item!r}")
            unknown = sorted(set(item) - allowed)
            if unknown:
                raise SiteError(f"site entry {index}: unknown keys {unknown}; allowed {sorted(allowed)}")
            kwargs = dict(item)
            if "tags" in kwargs and kwargs["tags"] is not None:
                kwargs["tags"] = tuple(kwargs["tags"])
            try:
                sites.append(Site(**kwargs))
            except TypeError as exc:
                raise SiteError(f"site entry {index}: {exc}") from exc
        return cls(sites)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SiteRegistry:
        """Read a YAML file holding a list of site mappings.

        Raises:
            SiteError: If the file is not a YAML list of mappings, or any
                entry is invalid as ``from_dicts`` describes.
        """
        try:
            data = yaml.safe_load(Path(path).read_text())
        except yaml.YAMLError as exc:
            raise SiteError(f"{path}: not valid YAML: {exc}") from exc
        if not isinstance(data, list):
            raise SiteError(f"{path}: expected a YAML list of site mappings")
        return cls.from_dicts(data)

    def get(self, name: str) -> Site:
        """Return the site with this name.

        Raises:
            SiteError: If no site has this name. The message lists the
                known names.
        """
        try:
            return self._sites[name]
        except KeyError:
            raise SiteError(f"unknown site {name!r}; known sites: {self.names()}") from None

    def names(self) -> list[str]:
        """Return site names in registry order."""
        return list(self._sites)

    def with_tag(self, tag: str) -> list[Site]:
        """Return the sites carrying ``tag``, in registry order."""
        return [site for site in self._sites.values() if tag in site.tags]

    def __contains__(self, name: object) -> bool:
        """True if a site has this name."""
        return name in self._sites

    def __iter__(self) -> Iterator[Site]:
        """Yield sites in registry order."""
        return iter(self._sites.values())

    def __len__(self) -> int:
        """Number of sites."""
        return len(self._sites)
