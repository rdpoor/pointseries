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

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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


class SiteRegistry:
    """An ordered, read-only collection of sites, looked up by name.

    Iterating yields sites in the order they were given. Names are unique.
    """

    def __init__(self, sites: Iterable[Site]) -> None:
        """Build a registry from sites.

        Raises:
            SiteError: If two sites share a name.
        """
        raise NotImplementedError

    @classmethod
    def from_dicts(cls, items: Iterable[Mapping[str, Any]]) -> SiteRegistry:
        """Build a registry from mappings with the same keys as ``Site``.

        ``tags`` may be given as a list; it is stored as a tuple. Unknown
        keys raise ``SiteError`` so that a misspelled ``latitdue`` cannot
        slip through.
        """
        raise NotImplementedError

    @classmethod
    def from_yaml(cls, path: str | Path) -> SiteRegistry:
        """Read a YAML file holding a list of site mappings.

        Raises:
            SiteError: If the file is not a YAML list of mappings, or any
                entry is invalid as ``from_dicts`` describes.
        """
        raise NotImplementedError

    def get(self, name: str) -> Site:
        """Return the site with this name.

        Raises:
            SiteError: If no site has this name. The message lists the
                known names.
        """
        raise NotImplementedError

    def names(self) -> list[str]:
        """Return site names in registry order."""
        raise NotImplementedError

    def with_tag(self, tag: str) -> list[Site]:
        """Return the sites carrying ``tag``, in registry order."""
        raise NotImplementedError

    def __contains__(self, name: object) -> bool:
        """True if a site has this name."""
        raise NotImplementedError

    def __iter__(self) -> Iterator[Site]:
        """Yield sites in registry order."""
        raise NotImplementedError

    def __len__(self) -> int:
        """Number of sites."""
        raise NotImplementedError
