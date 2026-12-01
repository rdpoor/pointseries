from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pointseries import units
from pointseries.units import UnitError

TABLE = {
    "irradiance": ["W/m2", "kW/m2"],
    "irradiation": ["Wh/m2", "kWh/m2", "J/m2", "MJ/m2"],
    "speed": ["m/s", "km/h", "kn", "mph"],
    "temperature": ["degC", "K", "degF"],
    "power": ["W", "kW", "MW", "GW"],
    "energy": ["Wh", "kWh", "MWh", "GWh"],
    "flow": ["m3/s"],
    "depth": ["mm", "m"],
    "pressure": ["Pa", "hPa", "kPa"],
    "ratio": ["fraction", "%"],
    "angle": ["deg"],
}
ALL = sorted(u for us in TABLE.values() for u in us)
PAIRS = [(a, b) for us in TABLE.values() for a in us for b in us]


def test_known_units_is_the_documented_table():
    assert units.known_units() == ALL


@pytest.mark.parametrize("dim, unit", [(d, u) for d, us in TABLE.items() for u in us])
def test_dimension(dim, unit):
    assert units.dimension(unit) == dim
    assert units.is_known(unit)


def test_names_are_case_sensitive():
    assert not units.is_known("w/m2")
    assert not units.is_known("KW")


def test_dimension_unknown():
    with pytest.raises(UnitError):
        units.dimension("furlong")


@pytest.mark.parametrize(
    "value, src, dst, expected",
    [
        (1.0, "kW/m2", "W/m2", 1000.0),
        (1.0, "kWh/m2", "MJ/m2", 3.6),
        (1.0, "Wh/m2", "J/m2", 3600.0),
        (36.0, "km/h", "m/s", 10.0),
        (1.0, "kn", "m/s", 1852.0 / 3600.0),
        (1.0, "mph", "m/s", 0.44704),
        (0.0, "degC", "K", 273.15),
        (100.0, "degC", "degF", 212.0),
        (32.0, "degF", "degC", 0.0),
        (-40.0, "degF", "degC", -40.0),
        (0.0, "K", "degF", -459.67),
        (1.0, "GW", "MW", 1000.0),
        (2500.0, "W", "kW", 2.5),
        (1.0, "GWh", "kWh", 1.0e6),
        (1.0, "hPa", "Pa", 100.0),
        (101.325, "kPa", "hPa", 1013.25),
        (0.25, "fraction", "%", 25.0),
        (12.0, "mm", "m", 0.012),
        (3.0, "m3/s", "m3/s", 3.0),
        (90.0, "deg", "deg", 90.0),
    ],
)
def test_convert_values(value, src, dst, expected):
    assert units.convert(value, src, dst) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_float_in_float_out():
    out = units.convert(1.0, "kW", "W")
    assert isinstance(out, float)


def test_ndarray_in_ndarray_out_and_nan_kept():
    out = units.convert(np.array([1.0, np.nan, 3.0]), "km/h", "m/s")
    assert isinstance(out, np.ndarray)
    assert out[0] == pytest.approx(1 / 3.6)
    assert math.isnan(out[1])


def test_series_keeps_index_and_name():
    idx = pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC")
    s = pd.Series([0.0, np.nan, 10.0], index=idx, name="temp")
    out = units.convert(s, "degC", "K")
    assert isinstance(out, pd.Series)
    assert out.name == "temp"
    assert out.index.equals(idx)
    assert out.iloc[0] == pytest.approx(273.15)
    assert math.isnan(out.iloc[1])


def test_same_unit_is_identity():
    s = pd.Series([1.0, 2.0])
    pd.testing.assert_series_equal(units.convert(s, "MW", "MW"), s)


def test_does_not_modify_input():
    a = np.array([1.0, 2.0])
    units.convert(a, "kW", "W")
    assert a.tolist() == [1.0, 2.0]


def test_cross_dimension_message_names_both():
    with pytest.raises(UnitError) as info:
        units.convert(1.0, "W", "Wh")
    text = str(info.value)
    assert "W" in text and "Wh" in text and "power" in text and "energy" in text


@pytest.mark.parametrize("src, dst", [("furlong", "m"), ("m", "furlong")])
def test_unknown_unit(src, dst):
    with pytest.raises(UnitError):
        units.convert(1.0, src, dst)


def test_unit_error_is_value_error():
    assert issubclass(UnitError, ValueError)


@given(
    pair=st.sampled_from(PAIRS),
    x=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
)
def test_round_trip(pair, x):
    a, b = pair
    assert units.convert(units.convert(x, a, b), b, a) == pytest.approx(x, rel=1e-9, abs=1e-9)
