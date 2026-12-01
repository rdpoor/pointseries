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


# unit -> (dimension, scale, offset): value_in_base = value * scale + offset.
# Base units: W/m2, J/m2, m/s, K, W, Wh, m3/s, m, Pa, fraction, deg.
_TABLE: dict[str, tuple[str, float, float]] = {
    "W/m2": ("irradiance", 1.0, 0.0),
    "kW/m2": ("irradiance", 1000.0, 0.0),
    "J/m2": ("irradiation", 1.0, 0.0),
    "MJ/m2": ("irradiation", 1.0e6, 0.0),
    "Wh/m2": ("irradiation", 3600.0, 0.0),
    "kWh/m2": ("irradiation", 3.6e6, 0.0),
    "m/s": ("speed", 1.0, 0.0),
    "km/h": ("speed", 1000.0 / 3600.0, 0.0),
    "kn": ("speed", 1852.0 / 3600.0, 0.0),
    "mph": ("speed", 0.44704, 0.0),
    "K": ("temperature", 1.0, 0.0),
    "degC": ("temperature", 1.0, 273.15),
    "degF": ("temperature", 5.0 / 9.0, 273.15 - 32.0 * 5.0 / 9.0),
    "W": ("power", 1.0, 0.0),
    "kW": ("power", 1.0e3, 0.0),
    "MW": ("power", 1.0e6, 0.0),
    "GW": ("power", 1.0e9, 0.0),
    "Wh": ("energy", 1.0, 0.0),
    "kWh": ("energy", 1.0e3, 0.0),
    "MWh": ("energy", 1.0e6, 0.0),
    "GWh": ("energy", 1.0e9, 0.0),
    "m3/s": ("flow", 1.0, 0.0),
    "mm": ("depth", 1.0e-3, 0.0),
    "m": ("depth", 1.0, 0.0),
    "Pa": ("pressure", 1.0, 0.0),
    "hPa": ("pressure", 100.0, 0.0),
    "kPa": ("pressure", 1000.0, 0.0),
    "fraction": ("ratio", 1.0, 0.0),
    "%": ("ratio", 0.01, 0.0),
    "deg": ("angle", 1.0, 0.0),
}


def known_units() -> list[str]:
    """Return every supported unit name, sorted."""
    return sorted(_TABLE)


def is_known(unit: str) -> bool:
    """True if ``unit`` is in the table. Names are case-sensitive."""
    return unit in _TABLE


def dimension(unit: str) -> str:
    """Return the dimension of ``unit``, such as ``"speed"`` for ``"km/h"``.

    Raises:
        UnitError: If the unit is unknown.
    """
    try:
        return _TABLE[unit][0]
    except (KeyError, TypeError):
        raise UnitError(f"unknown unit {unit!r}; known units: {', '.join(known_units())}") from None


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
    src_dim, to_dim = dimension(from_unit), dimension(to_unit)
    if src_dim != to_dim:
        raise UnitError(
            f"cannot convert {from_unit!r} ({src_dim}) to {to_unit!r} ({to_dim}): different dimensions"
        )
    if from_unit == to_unit:
        return values
    _, s1, o1 = _TABLE[from_unit]
    _, s2, o2 = _TABLE[to_unit]
    out = ((values * s1 + o1) - o2) / s2
    if isinstance(values, float) and not isinstance(out, float):
        out = float(out)
    return out
