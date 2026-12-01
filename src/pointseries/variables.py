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

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum

from pointseries import units

_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")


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
        if not isinstance(self.name, str) or not _NAME.match(self.name):
            raise VariableError(
                f"invalid variable name {self.name!r}: use lower case letters, digits "
                "and '_', starting with a letter"
            )
        if not units.is_known(self.unit):
            raise VariableError(
                f"variable {self.name!r}: unknown unit {self.unit!r}; known units: {units.known_units()}"
            )
        try:
            kind = Kind(self.kind)
        except ValueError as exc:
            raise VariableError(f"variable {self.name!r}: unknown kind {self.kind!r}") from exc
        object.__setattr__(self, "kind", kind)
        if self.valid_range is not None:
            low, high = self.valid_range
            if low > high:
                raise VariableError(
                    f"variable {self.name!r}: valid_range low {low} is above high {high}"
                )
            object.__setattr__(self, "valid_range", (float(low), float(high)))


class VariableCatalogue:
    """The variables known to one session, looked up by name."""

    def __init__(self, variables: Iterable[Variable] = ()) -> None:
        """Start a catalogue, registering each variable in turn."""
        self._variables: dict[str, Variable] = {}
        for variable in variables:
            self.register(variable)

    def register(self, variable: Variable) -> None:
        """Add a variable.

        Registering an identical definition again does nothing, so two
        adapters can both declare ``temp_2m``.

        Raises:
            VariableError: If a different definition already uses the name.
                The message shows both definitions.
        """
        existing = self._variables.get(variable.name)
        if existing is None:
            self._variables[variable.name] = variable
        elif existing != variable:
            raise VariableError(
                f"variable {variable.name!r} is already defined differently: "
                f"existing {existing!r}, new {variable!r}"
            )

    def get(self, name: str) -> Variable:
        """Return the variable with this name.

        Raises:
            VariableError: If the name is unknown.
        """
        try:
            return self._variables[name]
        except KeyError:
            raise VariableError(f"unknown variable {name!r}; known: {self.names()}") from None

    def names(self) -> list[str]:
        """Return all names, sorted."""
        return sorted(self._variables)

    def __contains__(self, name: object) -> bool:
        """True if a variable has this name."""
        return name in self._variables

    def __iter__(self) -> Iterator[Variable]:
        """Yield variables sorted by name."""
        return (self._variables[name] for name in self.names())

    def __len__(self) -> int:
        """Number of variables."""
        return len(self._variables)
