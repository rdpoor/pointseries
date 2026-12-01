from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pointseries.schema import (
    CANONICAL_COLUMNS,
    KEY_COLUMNS,
    Quality,
    SchemaError,
    empty_frame,
    validate,
    worst,
)
from tests.helpers import grid, make_frame


def good():
    return make_frame(grid("2024-01-01", 3), [1.0, np.nan, 3.0])


class TestQuality:
    def test_values_best_to_worst(self):
        assert [q.value for q in Quality] == ["ok", "suspect_range", "suspect_step", "filled", "climatology", "missing"]

    def test_severity(self):
        assert [q.severity for q in Quality] == [0, 1, 2, 3, 4, 5]

    def test_worst(self):
        assert worst([Quality.OK, Quality.FILLED, Quality.SUSPECT_RANGE]) is Quality.FILLED
        assert worst(["ok", "missing"]) is Quality.MISSING
        assert worst(["ok"]) is Quality.OK
        assert worst(q for q in ["suspect_step", "ok"]) is Quality.SUSPECT_STEP

    def test_worst_empty(self):
        with pytest.raises(ValueError):
            worst([])

    def test_worst_unknown(self):
        with pytest.raises(ValueError):
            worst(["ok", "bad"])


def test_columns():
    assert CANONICAL_COLUMNS == ("time_utc", "site", "variable", "value", "unit", "quality", "dataset_id")
    assert KEY_COLUMNS == ("dataset_id", "site", "variable", "time_utc")


def test_empty_frame():
    f = empty_frame()
    assert tuple(f.columns) == CANONICAL_COLUMNS
    assert len(f) == 0
    assert isinstance(f["time_utc"].dtype, pd.DatetimeTZDtype)
    assert str(f["time_utc"].dt.tz) == "UTC"
    assert f["value"].dtype == np.float64
    for col in ("site", "variable", "unit", "quality", "dataset_id"):
        assert pd.api.types.is_string_dtype(f[col].dtype), col
    validate(f)


class TestValidate:
    def test_good_frame_passes(self):
        assert validate(good()) is None

    def test_does_not_modify(self):
        f = good()
        before = f.copy()
        validate(f)
        pd.testing.assert_frame_equal(f, before)

    def test_missing_column(self):
        with pytest.raises(SchemaError, match="column"):
            validate(good().drop(columns=["unit"]))

    def test_extra_column(self):
        f = good()
        f["extra"] = 1
        with pytest.raises(SchemaError, match="column"):
            validate(f)

    def test_column_order(self):
        f = good()
        with pytest.raises(SchemaError, match="column"):
            validate(f[list(reversed(CANONICAL_COLUMNS))])

    def test_naive_time(self):
        f = good()
        f["time_utc"] = f["time_utc"].dt.tz_localize(None)
        with pytest.raises(SchemaError, match="time_utc"):
            validate(f)

    def test_non_utc_time(self):
        f = good()
        f["time_utc"] = f["time_utc"].dt.tz_convert("Asia/Thimphu")
        with pytest.raises(SchemaError, match="time_utc"):
            validate(f)

    def test_value_not_float64(self):
        f = make_frame(grid("2024-01-01", 2), [1.0, 2.0])
        f["value"] = f["value"].astype("float32")
        with pytest.raises(SchemaError, match="value"):
            validate(f)

    def test_unknown_quality(self):
        f = make_frame(grid("2024-01-01", 2), [1.0, 2.0], ["ok", "great"])
        with pytest.raises(SchemaError, match="quality") as info:
            validate(f)
        assert "great" in str(info.value)

    def test_missing_with_value(self):
        f = make_frame(grid("2024-01-01", 2), [1.0, 2.0], ["ok", "missing"])
        with pytest.raises(SchemaError, match="missing"):
            validate(f)

    def test_nan_not_marked_missing(self):
        f = make_frame(grid("2024-01-01", 2), [1.0, np.nan], ["ok", "ok"])
        with pytest.raises(SchemaError, match="missing"):
            validate(f)

    def test_duplicate_keys(self):
        f = make_frame([pd.Timestamp("2024-01-01", tz="UTC")] * 2, [1.0, 1.0])
        with pytest.raises(SchemaError, match="duplicate"):
            validate(f)

    def test_same_time_different_series_is_fine(self):
        t = grid("2024-01-01", 1)
        f = pd.concat([make_frame(t, [1.0]), make_frame(t, [2.0], site="thimphu")], ignore_index=True)
        validate(f)

    def test_first_failed_check_wins(self):
        # Both value dtype and quality are wrong: the value check comes first.
        f = make_frame(grid("2024-01-01", 2), [1.0, 2.0], ["ok", "great"])
        f["value"] = f["value"].astype("float32")
        with pytest.raises(SchemaError, match="value"):
            validate(f)

    def test_shows_at_most_five_rows(self):
        marks = [1001.0 + i for i in range(8)]
        f = make_frame(grid("2024-01-01", 8), marks, ["bogus"] * 8)
        with pytest.raises(SchemaError) as info:
            validate(f)
        shown = [m for m in marks if str(int(m)) in str(info.value)]
        assert 1 <= len(shown) <= 5

    def test_schema_error_is_value_error(self):
        assert issubclass(SchemaError, ValueError)
