from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pointseries.clean import (
    DuplicateTimestamps,
    check_range,
    check_step_change,
    fill_climatology,
    fill_gaps,
    regularize,
    resample,
)
from pointseries.provenance import Step
from pointseries.variables import Kind
from tests.helpers import (
    BT,
    DAY,
    Q,
    grid,
    make_frame,
    qualities,
    rows,
    times,
    ts,
    values,
)

H = timedelta(hours=1)
NAN = float("nan")


def unchanged(fn, frame, *args, **kw):
    """Run a step and check it left its input alone."""
    before = frame.copy(deep=True)
    out = fn(frame, *args, **kw)
    pd.testing.assert_frame_equal(frame, before)
    return out


class TestDuplicateTimestamps:
    def test_fields(self):
        t = [ts("2024-01-01 02:00"), ts("2024-01-01 01:00")]
        err = DuplicateTimestamps(t)
        assert err.times == sorted(t)
        assert isinstance(err, ValueError)


class TestRegularize:
    def test_fills_holes_with_missing(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 01:00"), ts("2024-01-01 04:00")])
        out, step = unchanged(regularize, make_frame(t, [1.0, 2.0, 5.0]), H)
        assert times(out) == list(grid("2024-01-01", 5))
        assert values(out) == [1.0, 2.0, None, None, 5.0]
        assert qualities(out) == ["ok", "ok", "missing", "missing", "ok"]
        assert set(out["site"]) == {"gelephu"} and set(out["unit"]) == {"degC"}
        assert set(out["variable"]) == {"temp_2m"} and set(out["dataset_id"]) == {"test"}
        assert step == Step("regularize", {"interval": "PT1H", "utc_offset": "+00:00"}, 2)

    def test_sorts(self):
        t = pd.DatetimeIndex([ts("2024-01-01 02:00"), ts("2024-01-01 00:00"), ts("2024-01-01 01:00")])
        out, step = regularize(make_frame(t, [3.0, 1.0, 2.0]), H)
        assert values(out) == [1.0, 2.0, 3.0]
        assert step.changed == 0

    def test_span_adds_edges(self):
        t = pd.DatetimeIndex([ts("2024-01-01 01:00"), ts("2024-01-01 02:00")])
        out, step = regularize(make_frame(t, [1.0, 2.0]), H, start=ts("2024-01-01 00:00"), end=ts("2024-01-01 05:00"))
        assert times(out) == list(grid("2024-01-01", 5))
        assert qualities(out) == ["missing", "ok", "ok", "missing", "missing"]
        assert step.changed == 3

    def test_row_outside_span(self):
        f = make_frame(grid("2024-01-01", 3), [1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            regularize(f, H, start=ts("2024-01-01 01:00"))
        with pytest.raises(ValueError):
            regularize(f, H, end=ts("2024-01-01 02:00"))

    def test_bad_span(self):
        f = make_frame(grid("2024-01-01", 1), [1.0])
        with pytest.raises(ValueError):
            regularize(f, H, start=ts("2024-01-01 05:00"), end=ts("2024-01-01 00:00"))
        with pytest.raises(ValueError):
            regularize(f, H, start=ts("2023-12-31 23:30"))

    def test_fifteen_minute_series(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 00:45")])
        out, step = regularize(make_frame(t, [1.0, 4.0]), Q)
        assert times(out) == list(grid("2024-01-01", 4, "15min"))
        assert qualities(out) == ["ok", "missing", "missing", "ok"]
        assert step == Step("regularize", {"interval": "PT15M", "utc_offset": "+00:00"}, 2)

    def test_daily_utc_series(self):
        t = pd.DatetimeIndex([ts("2024-01-01"), ts("2024-01-03")])
        out, _ = regularize(make_frame(t, [5.0, 7.0], variable="precipitation", unit="mm"), DAY)
        assert times(out) == list(grid("2024-01-01", 3, "1D"))
        assert values(out) == [5.0, None, 7.0]

    def test_daily_series_of_local_days(self):
        t = pd.DatetimeIndex([ts("2023-12-31 18:00"), ts("2024-01-02 18:00")])
        f = make_frame(t, [5.0, 7.0], variable="precipitation", unit="mm")
        out, step = regularize(f, DAY, utc_offset=BT)
        assert times(out) == [ts("2023-12-31 18:00"), ts("2024-01-01 18:00"), ts("2024-01-02 18:00")]
        assert qualities(out) == ["ok", "missing", "ok"]
        assert step == Step("regularize", {"interval": "P1D", "utc_offset": "+06:00"}, 1)

    def test_local_days_are_off_the_utc_grid(self):
        f = make_frame(pd.DatetimeIndex([ts("2023-12-31 18:00")]), [5.0])
        with pytest.raises(ValueError):
            regularize(f, DAY)
        g = make_frame(pd.DatetimeIndex([ts("2024-01-01 00:00")]), [5.0])
        with pytest.raises(ValueError):
            regularize(g, DAY, utc_offset=BT)

    def test_span_on_the_local_clock(self):
        f = make_frame(pd.DatetimeIndex([ts("2024-01-01 18:00")]), [5.0])
        out, step = regularize(f, DAY, start=ts("2023-12-31 18:00"), end=ts("2024-01-02 18:00"), utc_offset=BT)
        assert qualities(out) == ["missing", "ok"] and step.changed == 1
        with pytest.raises(ValueError):
            regularize(f, DAY, start=ts("2024-01-01 00:00"), end=ts("2024-01-02 18:00"), utc_offset=BT)

    def test_hourly_series_at_a_quarter_past(self):
        nepal = timedelta(hours=5, minutes=45)
        t = pd.DatetimeIndex([ts("2024-01-01 00:15"), ts("2024-01-01 02:15")])
        out, _ = regularize(make_frame(t, [1.0, 3.0]), H, utc_offset=nepal)
        assert times(out) == [ts("2024-01-01 00:15"), ts("2024-01-01 01:15"), ts("2024-01-01 02:15")]
        with pytest.raises(ValueError):
            regularize(make_frame(t, [1.0, 3.0]), H)

    def test_identical_repeats_collapse(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 01:00"), ts("2024-01-01 01:00")])
        out, _ = regularize(make_frame(t, [1.0, 2.0, 2.0]), H)
        assert values(out) == [1.0, 2.0]

    def test_repeat_keeps_worse_quality(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 00:00")])
        out, _ = regularize(make_frame(t, [99.0, 99.0], ["ok", "suspect_range"]), H)
        assert qualities(out) == ["suspect_range"]

    def test_nan_repeats_collapse(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 00:00"), ts("2024-01-01 01:00")])
        out, _ = regularize(make_frame(t, [NAN, NAN, 1.0]), H)
        assert values(out) == [None, 1.0]

    def test_conflicting_repeats(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 01:00"), ts("2024-01-01 01:00")])
        with pytest.raises(DuplicateTimestamps) as info:
            regularize(make_frame(t, [1.0, 2.0, 3.0]), H)
        assert info.value.times == [ts("2024-01-01 01:00")]

    def test_off_grid(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 01:30")])
        with pytest.raises(ValueError):
            regularize(make_frame(t, [1.0, 2.0]), H)

    def test_other_intervals(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 01:30")])
        out, step = regularize(make_frame(t, [1.0, 2.0]), timedelta(minutes=30))
        assert len(out) == 4
        assert step.params == {"interval": "PT30M", "utc_offset": "+00:00"}

    def test_two_series(self):
        t = grid("2024-01-01", 2)
        f = pd.concat([make_frame(t, [1.0, 2.0]), make_frame(t, [1.0, 2.0], site="thimphu")], ignore_index=True)
        with pytest.raises(ValueError):
            regularize(f, H)

    def test_empty(self):
        f = make_frame(grid("2024-01-01", 1), [1.0]).iloc[0:0]
        out, step = regularize(f, H)
        assert len(out) == 0 and step.changed == 0


class TestCheckRange:
    def test_flags_outside_inclusive(self):
        f = make_frame(grid("2024-01-01", 5), [-1.0, 0.0, 50.0, 100.0, 101.0])
        out, step = unchanged(check_range, f, (0.0, 100.0))
        assert qualities(out) == ["suspect_range", "ok", "ok", "ok", "suspect_range"]
        assert values(out) == [-1.0, 0.0, 50.0, 100.0, 101.0]
        assert step == Step("check_range", {"low": 0.0, "high": 100.0}, 2)

    def test_nan_left_alone(self):
        f = make_frame(grid("2024-01-01", 2), [NAN, 200.0])
        out, step = check_range(f, (0.0, 100.0))
        assert qualities(out) == ["missing", "suspect_range"]
        assert step.changed == 1

    def test_never_improves_quality(self):
        f = make_frame(grid("2024-01-01", 3), [200.0, 200.0, 200.0], ["filled", "suspect_step", "climatology"])
        out, step = check_range(f, (0.0, 100.0))
        assert qualities(out) == ["filled", "suspect_step", "climatology"]
        assert step.changed == 0

    def test_twice_records_zero(self):
        f = make_frame(grid("2024-01-01", 2), [200.0, 1.0])
        once, _ = check_range(f, (0.0, 100.0))
        twice, step = check_range(once, (0.0, 100.0))
        assert rows(twice) == rows(once) and step.changed == 0


class TestCheckStepChange:
    def test_flags_the_later_value(self):
        f = make_frame(grid("2024-01-01", 4), [10.0, 12.0, 30.0, 31.0])
        out, step = unchanged(check_step_change, f, 5.0, H)
        assert qualities(out) == ["ok", "ok", "suspect_step", "ok"]
        assert step == Step("check_step_change", {"max_change": 5.0, "interval": "PT1H"}, 1)

    def test_a_spike_flags_itself_and_the_return(self):
        f = make_frame(grid("2024-01-01", 4), [10.0, 12.0, 30.0, 13.0])
        out, step = check_step_change(f, 5.0, H)
        assert qualities(out) == ["ok", "ok", "suspect_step", "suspect_step"]
        assert step.changed == 2

    def test_limit_is_not_exceeded_at_equality(self):
        f = make_frame(grid("2024-01-01", 2), [10.0, 15.0])
        out, step = check_step_change(f, 5.0, H)
        assert qualities(out) == ["ok", "ok"] and step.changed == 0

    def test_limit_is_per_step_and_not_scaled(self):
        daily = make_frame(grid("2024-01-01", 3, "1D"), [10.0, 15.0, 21.0])
        out, step = check_step_change(daily, 5.0, DAY)
        assert qualities(out) == ["ok", "ok", "suspect_step"]
        assert step.params == {"max_change": 5.0, "interval": "P1D"}
        quarter = make_frame(grid("2024-01-01", 2, "15min"), [0.0, 5.0])
        out, _ = check_step_change(quarter, 5.0, Q)
        assert qualities(out) == ["ok", "ok"]

    def test_compares_one_interval_back(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 00:15"), ts("2024-01-01 01:00")])
        out, step = check_step_change(make_frame(t, [0.0, 1.0, 50.0]), 5.0, Q)
        assert qualities(out) == ["ok", "ok", "ok"] and step.changed == 0

    def test_nan_skipped(self):
        f = make_frame(grid("2024-01-01", 3), [10.0, NAN, 50.0])
        out, step = check_step_change(f, 5.0, H)
        assert qualities(out) == ["ok", "missing", "ok"] and step.changed == 0

    def test_hole_skipped(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 05:00"), ts("2024-01-01 06:00")])
        out, step = check_step_change(make_frame(t, [10.0, 50.0, 80.0]), 5.0, H)
        assert qualities(out) == ["ok", "ok", "suspect_step"] and step.changed == 1

    def test_never_improves_quality(self):
        f = make_frame(grid("2024-01-01", 2), [10.0, 50.0], ["ok", "filled"])
        out, step = check_step_change(f, 5.0, H)
        assert qualities(out) == ["ok", "filled"] and step.changed == 0


class TestFillGaps:
    def test_linear_fill(self):
        f = make_frame(grid("2024-01-01", 5), [0.0, NAN, NAN, 30.0, 40.0])
        out, step = unchanged(fill_gaps, f, timedelta(hours=2), H)
        assert values(out) == [0.0, 10.0, 20.0, 30.0, 40.0]
        assert qualities(out) == ["ok", "filled", "filled", "ok", "ok"]
        assert step == Step("fill_gaps", {"max_gap": "PT2H", "interval": "PT1H"}, 2)

    def test_long_runs_stay_missing(self):
        f = make_frame(grid("2024-01-01", 6), [0.0, NAN, NAN, NAN, 40.0, 50.0])
        out, step = fill_gaps(f, timedelta(hours=2), H)
        assert qualities(out) == ["ok", "missing", "missing", "missing", "ok", "ok"]
        assert step.changed == 0

    def test_mixed_runs(self):
        f = make_frame(grid("2024-01-01", 8), [0.0, NAN, 2.0, NAN, NAN, NAN, 6.0, 7.0])
        out, step = fill_gaps(f, timedelta(hours=2), H)
        assert values(out) == [0.0, 1.0, 2.0, None, None, None, 6.0, 7.0]
        assert step.changed == 1

    def test_edges_stay_missing(self):
        f = make_frame(grid("2024-01-01", 5), [NAN, 1.0, 2.0, 3.0, NAN])
        out, step = fill_gaps(f, timedelta(hours=3), H)
        assert qualities(out) == ["missing", "ok", "ok", "ok", "missing"]
        assert step.changed == 0

    def test_zero_fills_nothing(self):
        f = make_frame(grid("2024-01-01", 3), [0.0, NAN, 2.0])
        out, step = fill_gaps(f, timedelta(0), H)
        assert qualities(out) == ["ok", "missing", "ok"] and step.changed == 0

    def test_neighbours_may_be_suspect(self):
        f = make_frame(grid("2024-01-01", 3), [0.0, NAN, 200.0], ["ok", "missing", "suspect_range"])
        out, _ = fill_gaps(f, H, H)
        assert values(out) == [0.0, 100.0, 200.0]
        assert qualities(out) == ["ok", "filled", "suspect_range"]

    def test_interval_scales_gap(self):
        f = make_frame(grid("2024-01-01", 4, "30min"), [0.0, NAN, NAN, 3.0])
        out, step = fill_gaps(f, H, timedelta(minutes=30))
        assert values(out) == [0.0, 1.0, 2.0, 3.0] and step.changed == 2

    def test_not_regular(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 02:00")])
        with pytest.raises(ValueError):
            fill_gaps(make_frame(t, [1.0, 2.0]), H, H)


class TestFillClimatology:
    def frame(self, years, missing_year):
        """Hourly rows at 06:00 and 07:00 on 1 January of each year; one missing."""
        t, v = [], []
        for y in years:
            for hour, base in ((6, 10.0), (7, 20.0)):
                t.append(ts(f"{y}-01-01 {hour:02d}:00"))
                v.append(NAN if (y == missing_year and hour == 6) else base + (y - years[0]))
        return make_frame(pd.DatetimeIndex(t), v)

    def test_fills_from_same_month_and_hour(self):
        f = self.frame([2020, 2021, 2022, 2023], missing_year=2023)
        out, step = unchanged(fill_climatology, f, min_years=3)
        filled = out[out["time_utc"] == ts("2023-01-01 06:00")]
        assert values(filled) == [pytest.approx(11.0)]  # mean of 10, 11, 12
        assert qualities(filled) == ["climatology"]
        assert step == Step("fill_climatology", {"min_years": 3, "utc_offset": "+00:00"}, 1)

    def test_too_few_years(self):
        f = self.frame([2021, 2022, 2023], missing_year=2023)
        out, step = fill_climatology(f, min_years=3)
        assert "missing" in qualities(out) and step.changed == 0

    def test_only_ok_values_count(self):
        f = self.frame([2020, 2021, 2022, 2023], missing_year=2023)
        f.loc[f["time_utc"] == ts("2020-01-01 06:00"), "quality"] = "suspect_range"
        out, step = fill_climatology(f, min_years=2)
        filled = out[out["time_utc"] == ts("2023-01-01 06:00")]
        assert values(filled) == [pytest.approx(11.5)]  # mean of 11 and 12 only

    def test_default_min_years(self):
        f = self.frame([2020, 2021, 2022, 2023], missing_year=2023)
        _, step = fill_climatology(f)
        assert step.params == {"min_years": 3, "utc_offset": "+00:00"}

    def test_min_years_below_one(self):
        with pytest.raises(ValueError):
            fill_climatology(self.frame([2020, 2021], 2021), min_years=0)

    def test_quarter_hours_group_separately(self):
        t, v = [], []
        for y in (2020, 2021, 2022, 2023):
            for minute, base in ((0, 10.0), (15, 100.0)):
                t.append(ts(f"{y}-03-01 06:{minute:02d}"))
                v.append(NAN if (y == 2023 and minute == 15) else base)
        out, step = fill_climatology(make_frame(pd.DatetimeIndex(t), v))
        filled = out[out["time_utc"] == ts("2023-03-01 06:15")]
        assert values(filled) == [pytest.approx(100.0)] and step.changed == 1

    def test_daily_values_group_by_month(self):
        t = [ts(f"{y}-02-{d:02d}") for y in (2020, 2021, 2022) for d in (1, 2)] + [ts("2023-02-10")]
        v = [1.0, 3.0, 2.0, 4.0, 3.0, 5.0, NAN]
        out, step = fill_climatology(make_frame(pd.DatetimeIndex(t), v, variable="precipitation", unit="mm"))
        assert values(out)[-1] == pytest.approx(3.0) and step.changed == 1

    def test_local_days_keep_their_own_month(self):
        # 18:00 UTC on 31 January is 1 February in Bhutan.
        t = [ts(f"{y}-01-31 18:00") for y in (2020, 2021, 2022, 2023)]
        jan = [ts(f"{y}-01-30 18:00") for y in (2020, 2021, 2022)]
        f = make_frame(pd.DatetimeIndex(t + jan), [50.0, 50.0, 50.0, NAN, 1.0, 1.0, 1.0])
        out, step = fill_climatology(f, utc_offset=BT)
        filled = out[out["time_utc"] == ts("2023-01-31 18:00")]
        assert values(filled) == [pytest.approx(50.0)]
        assert step.params == {"min_years": 3, "utc_offset": "+06:00"}
        utc_out, _ = fill_climatology(f)  # read in UTC, every row is January at 18:00
        assert values(utc_out[utc_out["time_utc"] == ts("2023-01-31 18:00")]) == [pytest.approx(25.5)]


class TestResample:
    def test_sum(self):
        f = make_frame(grid("2024-01-01", 6), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], variable="precipitation", unit="mm")
        out, step = unchanged(resample, f, H, timedelta(hours=3), Kind.SUM)
        assert times(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 03:00")]
        assert values(out) == [6.0, 15.0]
        assert qualities(out) == ["ok", "ok"]
        assert set(out["variable"]) == {"precipitation"} and set(out["unit"]) == {"mm"}
        assert step == Step("resample", {"from": "PT1H", "to": "PT3H", "kind": "sum", "utc_offset": "+00:00"}, 2)

    def test_mean(self):
        f = make_frame(grid("2024-01-01", 4), [100.0, 200.0, 300.0, 600.0], variable="ghi", unit="W/m2")
        out, _ = resample(f, H, timedelta(hours=2), Kind.MEAN)
        assert values(out) == [150.0, 450.0]

    def test_worst_quality_of_inputs(self):
        f = make_frame(grid("2024-01-01", 4), [1.0, 2.0, 3.0, 4.0], ["ok", "filled", "suspect_range", "ok"])
        out, _ = resample(f, H, timedelta(hours=2), Kind.MEAN)
        assert qualities(out) == ["filled", "suspect_range"]

    def test_any_missing_input_makes_missing(self):
        f = make_frame(grid("2024-01-01", 4), [1.0, NAN, 3.0, 4.0])
        out, _ = resample(f, H, timedelta(hours=2), Kind.SUM)
        assert values(out) == [None, 7.0]
        assert qualities(out) == ["missing", "ok"]

    def test_partial_intervals_are_missing(self):
        f = make_frame(grid("2024-01-01 01:00", 4), [1.0, 2.0, 3.0, 4.0])  # 01:00 to 05:00
        out, step = resample(f, H, timedelta(hours=2), Kind.SUM)
        assert times(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 02:00"), ts("2024-01-01 04:00")]
        assert values(out) == [None, 5.0, None]
        assert qualities(out) == ["missing", "ok", "missing"]
        assert step.changed == 3

    def test_daily_from_hourly(self):
        f = make_frame(grid("2024-01-01", 48), [1.0] * 48, variable="precipitation", unit="mm")
        out, _ = resample(f, H, timedelta(days=1), Kind.SUM)
        assert values(out) == [24.0, 24.0]

    def test_sum_and_mean_refuse_refining(self):
        f = make_frame(grid("2024-01-01", 4), [1.0] * 4)
        for kind in (Kind.SUM, Kind.MEAN):
            with pytest.raises(ValueError):
                resample(f, H, timedelta(minutes=30), kind)

    def test_sum_and_mean_refuse_non_multiples(self):
        f = make_frame(grid("2024-01-01", 6, "2h"), [1.0] * 6)
        with pytest.raises(ValueError):
            resample(f, timedelta(hours=2), timedelta(hours=3), Kind.SUM)

    def test_instantaneous_refine(self):
        f = make_frame(grid("2024-01-01", 3), [0.0, 10.0, 30.0])
        out, step = resample(f, H, timedelta(minutes=30), Kind.INSTANTANEOUS)
        assert times(out) == list(grid("2024-01-01", 5, "30min"))
        assert values(out) == [0.0, 5.0, 10.0, 20.0, 30.0]
        assert step == Step(
            "resample", {"from": "PT1H", "to": "PT30M", "kind": "instantaneous", "utc_offset": "+00:00"}, 5
        )

    def test_instantaneous_coarsen_picks_values(self):
        f = make_frame(grid("2024-01-01 01:00", 6), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])  # 01:00 to 06:00
        out, _ = resample(f, H, timedelta(hours=3), Kind.INSTANTANEOUS)
        assert times(out) == [ts("2024-01-01 03:00"), ts("2024-01-01 06:00")]
        assert values(out) == [3.0, 6.0]

    def test_instantaneous_quality(self):
        f = make_frame(grid("2024-01-01", 3), [0.0, 10.0, NAN], ["ok", "filled", "missing"])
        out, _ = resample(f, H, timedelta(minutes=30), Kind.INSTANTANEOUS)
        assert qualities(out) == ["ok", "filled", "filled", "missing", "missing"]
        assert values(out)[3:] == [None, None]

    def test_not_regular(self):
        t = pd.DatetimeIndex([ts("2024-01-01 00:00"), ts("2024-01-01 02:00")])
        with pytest.raises(ValueError):
            resample(make_frame(t, [1.0, 2.0]), H, timedelta(hours=2), Kind.MEAN)

    def test_quarter_hours_to_hourly_mean(self):
        f = make_frame(grid("2024-01-01", 8, "15min"), [1.0, 2.0, 3.0, 6.0, 10.0, 10.0, 10.0, 10.0], variable="load", unit="MW")
        out, step = resample(f, Q, H, Kind.MEAN)
        assert times(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 01:00")]
        assert values(out) == [3.0, 10.0]
        assert step.params == {"from": "PT15M", "to": "PT1H", "kind": "mean", "utc_offset": "+00:00"}

    def test_quarter_hours_to_daily_sum(self):
        f = make_frame(grid("2024-01-01", 96, "15min"), [0.25] * 96, variable="precipitation", unit="mm")
        out, _ = resample(f, Q, DAY, Kind.SUM)
        assert times(out) == [ts("2024-01-01")] and values(out) == [24.0]

    def test_hourly_utc_to_local_days(self):
        # 2024-01-01 00:00 to 2024-01-02 23:00 UTC; Bhutan days start at 18:00 UTC.
        f = make_frame(grid("2024-01-01", 48), [1.0] * 48, variable="precipitation", unit="mm")
        out, step = resample(f, H, DAY, Kind.SUM, utc_offset=BT)
        assert times(out) == [ts("2023-12-31 18:00"), ts("2024-01-01 18:00"), ts("2024-01-02 18:00")]
        assert values(out) == [None, 24.0, None]
        assert qualities(out) == ["missing", "ok", "missing"]
        assert step.params["utc_offset"] == "+06:00"

    def test_targets_inside_input_intervals_are_refused(self):
        f = make_frame(grid("2024-01-01", 48), [1.0] * 48, variable="precipitation", unit="mm")
        with pytest.raises(ValueError):
            resample(f, H, DAY, Kind.SUM, utc_offset=timedelta(hours=5, minutes=45))
        days = make_frame(grid("2023-12-31 18:00", 3, "1D"), [1.0] * 3, variable="precipitation", unit="mm")
        for kind in (Kind.SUM, Kind.MEAN):
            with pytest.raises(ValueError):
                resample(days, DAY, DAY, kind)

    def test_instantaneous_moves_to_another_clock(self):
        f = make_frame(grid("2024-01-01", 3), [0.0, 4.0, 8.0])
        out, step = resample(f, H, H, Kind.INSTANTANEOUS, utc_offset=timedelta(hours=5, minutes=45))
        assert times(out) == [ts("2024-01-01 00:15"), ts("2024-01-01 01:15")]
        assert values(out) == [1.0, 5.0]
        assert step.changed == 2

    # 105 minutes does not divide a day (1,440 / 105 = 13.7) but does divide a week
    # (10,080 / 105 = 96). 2024-01-04 00:00 UTC is a Thursday and on the 105-minute grid.
    def test_105_minute_sum_to_weekly(self):
        f = make_frame(grid("2024-01-04", 96, "105min"), [1.0] * 96, variable="precipitation", unit="mm")
        out, step = resample(f, timedelta(minutes=105), timedelta(days=7), Kind.SUM)
        assert times(out) == [ts("2024-01-04")] and values(out) == [96.0]
        assert step.params == {"from": "PT1H45M", "to": "P7D", "kind": "sum", "utc_offset": "+00:00"}

    @pytest.mark.parametrize("kind", [Kind.SUM, Kind.MEAN])
    @pytest.mark.parametrize("target", [H, DAY, timedelta(hours=12)])
    def test_105_minute_sum_or_mean_refused_where_intervals_would_split(self, kind, target):
        f = make_frame(grid("2024-01-04", 96, "105min"), [1.0] * 96)
        with pytest.raises(ValueError):
            resample(f, timedelta(minutes=105), target, kind)

    def test_105_minute_mean_to_a_whole_multiple(self):
        f = make_frame(grid("2024-01-04", 4, "105min"), [1.0, 3.0, 5.0, 7.0], variable="load", unit="MW")
        out, _ = resample(f, timedelta(minutes=105), timedelta(minutes=210), Kind.MEAN)
        assert times(out) == [ts("2024-01-04 00:00"), ts("2024-01-04 03:30")]
        assert values(out) == [2.0, 6.0]

    def test_105_minute_instantaneous_to_daily_interpolates(self):
        f = make_frame(grid("2024-01-04", 96, "105min"), [float(i) for i in range(96)])
        out, _ = resample(f, timedelta(minutes=105), DAY, Kind.INSTANTANEOUS)
        assert times(out) == list(grid("2024-01-04", 7, "1D"))
        assert values(out) == pytest.approx([d * 1440 / 105 for d in range(7)])

    def test_daily_mean_from_hourly(self):
        vals = [float(h) for h in range(24)]
        f = make_frame(grid("2024-01-01", 24), vals, variable="ghi", unit="W/m2")
        out, _ = resample(f, H, DAY, Kind.MEAN)
        assert values(out) == [pytest.approx(11.5)]


finite = st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False)


@settings(max_examples=50, deadline=None)
@given(days=st.integers(min_value=1, max_value=4), data=st.data())
def test_sum_resample_preserves_total(days, data):
    n = 24 * days
    vals = data.draw(st.lists(finite, min_size=n, max_size=n))
    f = make_frame(grid("2024-01-01", n), vals, variable="precipitation", unit="mm")
    out, _ = resample(f, H, timedelta(days=1), Kind.SUM)
    assert len(out) == days
    assert sum(values(out)) == pytest.approx(math.fsum(vals), rel=1e-9, abs=1e-6)


@settings(max_examples=50, deadline=None)
@given(days=st.integers(min_value=1, max_value=4), data=st.data())
def test_mean_resample_matches_overall_mean(days, data):
    n = 24 * days
    vals = data.draw(st.lists(finite, min_size=n, max_size=n))
    f = make_frame(grid("2024-01-01", n), vals, variable="ghi", unit="W/m2")
    out, _ = resample(f, H, timedelta(days=1), Kind.MEAN)
    assert np.mean(values(out)) == pytest.approx(np.mean(vals), rel=1e-9, abs=1e-6)


@settings(max_examples=50, deadline=None)
@given(data=st.data())
def test_instantaneous_refine_keeps_original_values(data):
    vals = data.draw(st.lists(finite, min_size=2, max_size=30))
    f = make_frame(grid("2024-01-01", len(vals)), vals)
    out, _ = resample(f, H, timedelta(minutes=15), Kind.INSTANTANEOUS)
    on_hour = out[out["time_utc"].dt.minute == 0]
    assert values(on_hour) == pytest.approx(vals)
    assert len(out) == 4 * (len(vals) - 1) + 1
