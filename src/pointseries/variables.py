"""Variables: what a series measures, in which unit, and how it adds up.

The core knows only the mechanism. It holds no list of weather or energy
variables; each adapter declares the variables it produces, and a calling
project can declare its own. When two adapters declare the same name, the
definitions must match exactly, so ``ghi`` means one thing everywhere.

The ``kind`` of a variable decides how resampling treats it:

* ``Kind.SUM``: a total over the interval, such as rainfall in mm or energy
  in Wh. Coarser intervals add the finer ones.
* ``Kind.MEAN``: an average over the interval, such as mean irradiance in
  W/m2 or mean load in MW. Coarser intervals take the duration-weighted
  average.
* ``Kind.INSTANTANEOUS``: a reading at the labelled instant, such as an
  air temperature reading. Values between readings come from linear
  interpolation.

A definition holds nothing that depends on the interval, so a 15-minute
source, an hourly one and a daily one can share it. A sum's unit is the
total over whatever interval the series has: ``mm`` of rain in 15 minutes
or in a day. Limits that do depend on the interval, such as the largest
believable change from one value to the next, belong to the adapter that
knows its interval (``Adapter.step_limits``).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum


class VariableError(ValueError):
    """Raised for an invalid variable, an unknown name, or a clash."""


class Kind(StrEnum):
    """How a value relates to its time interval. See the module docstring."""

    INSTANTANEOUS = "instantaneous"
    MEAN = "mean"
    SUM = "sum"


@dataclass(frozen=True)
class Variable:
    """The definition of one variable.

    Attributes:
        name: Canonical name, lower case letters, digits and ``_``, starting
            with a letter. Example: ``"wind_speed_100m"``.
        unit: Canonical unit, one of the names ``pointseries.units`` knows,
            such as ``"m/s"``. Adapters convert to this unit at ingest.
        kind: How the value relates to its interval.
        description: One line for people, such as
            ``"Global horizontal irradiance"``.
        valid_range: ``(low, high)`` physical limits in the canonical unit,
            inclusive, or ``None`` for no range check. Values outside are
            flagged, never deleted. For a sum, choose limits that hold at
            every interval the variable may be stored at, or leave it
            ``None``.

    Raises:
        VariableError: On construction, if ``name`` breaks the naming rule,
            ``unit`` is unknown to ``pointseries.units``, or
            ``valid_range`` has low above high.
    """

    name: str
    unit: str
    kind: Kind
    description: str = ""
    valid_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Validate the fields as the class docstring describes."""


class VariableCatalogue:
    """The variables known to one session, looked up by name."""

    def __init__(self, variables: Iterable[Variable] = ()) -> None:
        """Start a catalogue, registering each variable in turn."""
        raise NotImplementedError

    def register(self, variable: Variable) -> None:
        """Add a variable.

        Registering an identical definition again does nothing, so two
        adapters can both declare ``temp_2m``.

        Raises:
            VariableError: If a different definition already uses the name.
                The message shows both definitions.
        """
        raise NotImplementedError

    def get(self, name: str) -> Variable:
        """Return the variable with this name.

        Raises:
            VariableError: If the name is unknown.
        """
        raise NotImplementedError

    def names(self) -> list[str]:
        """Return all names, sorted."""
        raise NotImplementedError

    def __contains__(self, name: object) -> bool:
        """True if a variable has this name."""
        raise NotImplementedError

    def __iter__(self) -> Iterator[Variable]:
        """Yield variables sorted by name."""
        raise NotImplementedError

    def __len__(self) -> int:
        """Number of variables."""
        raise NotImplementedError
