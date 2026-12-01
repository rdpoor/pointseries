from __future__ import annotations

import pytest

from pointseries.variables import Kind, Variable, VariableCatalogue, VariableError
from tests.helpers import GHI, RAIN, TEMP


class TestKind:
    def test_values(self):
        assert [k.value for k in Kind] == ["instantaneous", "mean", "sum"]
        assert Kind("sum") is Kind.SUM


class TestVariable:
    def test_defaults(self):
        v = Variable("load", "MW", Kind.MEAN)
        assert v.description == "" and v.valid_range is None

    def test_no_interval_dependent_fields(self):
        fields = set(Variable.__dataclass_fields__)
        assert fields == {"name", "unit", "kind", "description", "valid_range"}

    @pytest.mark.parametrize("name", ["Load", "1load", "_load", "load-mw", "load mw", ""])
    def test_bad_names(self, name):
        with pytest.raises(VariableError):
            Variable(name, "MW", Kind.MEAN)

    @pytest.mark.parametrize("name", ["load", "wind_speed_100m", "t2"])
    def test_good_names(self, name):
        assert Variable(name, "MW", Kind.MEAN).name == name

    def test_unknown_unit(self):
        with pytest.raises(VariableError):
            Variable("load", "megawatts", Kind.MEAN)

    def test_range_low_above_high(self):
        with pytest.raises(VariableError):
            Variable("load", "MW", Kind.MEAN, valid_range=(10.0, 0.0))

    def test_range_low_equal_high_is_allowed(self):
        assert Variable("load", "MW", Kind.MEAN, valid_range=(5.0, 5.0)).valid_range == (5.0, 5.0)

    def test_variable_error_is_value_error(self):
        assert issubclass(VariableError, ValueError)


class TestVariableCatalogue:
    def test_register_and_lookup(self):
        cat = VariableCatalogue([TEMP, GHI])
        cat.register(RAIN)
        assert cat.names() == ["ghi", "precipitation", "temp_2m"]
        assert [v.name for v in cat] == ["ghi", "precipitation", "temp_2m"]
        assert len(cat) == 3
        assert cat.get("ghi") is GHI
        assert "ghi" in cat and "dni" not in cat

    def test_empty(self):
        assert len(VariableCatalogue()) == 0

    def test_identical_definition_is_noop(self):
        cat = VariableCatalogue([TEMP])
        cat.register(Variable(*[getattr(TEMP, f) for f in ("name", "unit", "kind", "description", "valid_range")]))
        assert len(cat) == 1

    def test_clash_shows_both(self):
        cat = VariableCatalogue([TEMP])
        other = Variable("temp_2m", "K", Kind.INSTANTANEOUS)
        with pytest.raises(VariableError) as info:
            cat.register(other)
        assert "degC" in str(info.value) and "K" in str(info.value)

    def test_clash_in_constructor(self):
        with pytest.raises(VariableError):
            VariableCatalogue([TEMP, Variable("temp_2m", "degC", Kind.MEAN)])

    def test_unknown(self):
        with pytest.raises(VariableError):
            VariableCatalogue([TEMP]).get("ghi")
