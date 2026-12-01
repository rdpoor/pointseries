"""A fixed table of the units point series use, and conversion between them.

No pint: energy and weather data use a few dozen units, and a fixed table
keeps conversions exact, fast and easy to read. Adding a unit means adding
one row to the table and one test.

Supported units, by dimension:

=====================  ==================================================
Dimension              Units
=====================  ==================================================
irradiance             ``W/m2``, ``kW/m2``
irradiation            ``Wh/m2``, ``kWh/m2``, ``J/m2``, ``MJ/m2``
speed                  ``m/s``, ``km/h``, ``kn``, ``mph``
temperature            ``degC``, ``K``, ``degF``
power                  ``W``, ``kW``, ``MW``, ``GW``
energy                 ``Wh``, ``kWh``, ``MWh``, ``GWh``
flow                   ``m3/s``
depth                  ``mm``, ``m``
pressure               ``Pa``, ``hPa``, ``kPa``
ratio                  ``fraction``, ``%``
angle                  ``deg``
=====================  ==================================================

Conversion works only within one dimension. Turning an accumulated
irradiation in J/m2 into a mean irradiance in W/m2 needs the interval
length, so it belongs to an adapter's ``parse``, not here.
"""

from __future__ import annotations

from typing import TypeVar

import numpy as np
import pandas as pd

ArrayLike = TypeVar("ArrayLike", float, np.ndarray, pd.Series)


class UnitError(ValueError):
    """Raised for an unknown unit or a conversion across dimensions."""


def known_units() -> list[str]:
    """Return every supported unit name, sorted."""
    raise NotImplementedError


def is_known(unit: str) -> bool:
    """True if ``unit`` is in the table. Names are case-sensitive."""
    raise NotImplementedError


def dimension(unit: str) -> str:
    """Return the dimension of ``unit``, such as ``"speed"`` for ``"km/h"``.

    Raises:
        UnitError: If the unit is unknown.
    """
    raise NotImplementedError


def convert(values: ArrayLike, from_unit: str, to_unit: str) -> ArrayLike:
    """Convert values from one unit to another of the same dimension.

    Accepts a float, a NumPy array or a pandas Series and returns the same
    type; a Series keeps its index and name. NaN stays NaN. Converting a
    unit to itself returns the values unchanged.

    Temperatures convert with their offsets: 0 degC is 273.15 K and 32 degF.

    Raises:
        UnitError: If either unit is unknown, or the two belong to
            different dimensions. The message names both units and their
            dimensions.
    """
    raise NotImplementedError
