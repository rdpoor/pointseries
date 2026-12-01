from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pointseries.timeconv import (
    Label,
    TimeConvention,
    TimeConventionError,
    ceil_to_grid,
    floor_to_grid,
    iso_duration,
    iso_offset,
    on_grid,
    parse_duration,
    parse_offset,
    parse_utc,
)
from tests.helpers import BT, DAY, H, Q, ts


class TestTimeConventionFields:
    def test_defaults(self):
        tc = TimeConvention()
        assert tc.utc_offset == timedelta(0)
        assert tc.label is Label.START

    def test_no_interval_field(self):
        assert not hasattr(TimeConvention(), "step")

    @pytest.mark.parametrize(
        "offset", [timedelta(hours=14), timedelta(hours=-14), timedelta(hours=5, minutes=45), timedelta(hours=-3, minutes=-30)]
    )
    def test_good_offsets(self, offset):
        assert TimeConvention(utc_offset=offset).utc_offset == offset

    @pytest.mark.parametrize(
        "offset", [timedelta(hours=14, minutes=1), timedelta(hours=-15), timedelta(hours=6, seconds=1)]
    )
    def test_bad_offsets(self, offset):
        with pytest.raises(TimeConventionError):
            TimeConvention(utc_offset=offset)

    def test_error_is_value_error(self):
        assert issubclass(TimeConventionError, ValueError)


class TestToUtcStart:
    def test_naive_utc_start(self):
        times = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 01:00"])
        out = TimeConvention().to_utc_start(times, H)
        assert list(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 01:00")]
        assert str(out.tz) == "UTC"

    def test_naive_with_offset(self):
        times = pd.DatetimeIndex(["2024-01-01 06:00", "2024-01-01 07:00"])
        out = TimeConvention(utc_offset=timedelta(hours=6)).to_utc_start(times, H)
        assert list(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 01:00")]

    def test_negative_offset_crosses_midnight(self):
        times = pd.DatetimeIndex(["2024-12-31 20:00"])
        out = TimeConvention(utc_offset=timedelta(hours=-5)).to_utc_start(times, H)
        assert list(out) == [ts("2025-01-01 01:00")]

    def test_end_label_subtracts_one_interval(self):
        times = pd.DatetimeIndex(["2024-01-01 11:00", "2024-01-02 00:00"])
        out = TimeConvention(label=Label.END).to_utc_start(times, H)
        assert list(out) == [ts("2024-01-01 10:00"), ts("2024-01-01 23:00")]

    def test_end_label_uses_the_interval_given(self):
        times = pd.DatetimeIndex(["2024-01-01 12:00"])
        out = TimeConvention(label=Label.END).to_utc_start(times, timedelta(minutes=30))
        assert list(out) == [ts("2024-01-01 11:30")]

    def test_end_labelled_daily_total(self):
        times = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
        out = TimeConvention(label=Label.END).to_utc_start(times, DAY)
        assert list(out) == [ts("2024-01-01 00:00"), ts("2024-01-02 00:00")]

    def test_local_days_start_the_day_before_in_utc(self):
        times = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
        out = TimeConvention(utc_offset=BT).to_utc_start(times, DAY)
        assert list(out) == [ts("2023-12-31 18:00"), ts("2024-01-01 18:00")]

    def test_fifteen_minute_end_labels(self):
        times = pd.DatetimeIndex(["2024-01-01 00:15", "2024-01-01 00:30"])
        out = TimeConvention(label=Label.END).to_utc_start(times, Q)
        assert list(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 00:15")]

    @pytest.mark.parametrize("interval", [timedelta(0), timedelta(hours=-1)])
    def test_bad_interval(self, interval):
        with pytest.raises(TimeConventionError):
            TimeConvention().to_utc_start(pd.DatetimeIndex(["2024-01-01"]), interval)

    def test_end_label_with_offset(self):
        times = pd.DatetimeIndex(["2024-01-01 07:00"])
        tc = TimeConvention(utc_offset=timedelta(hours=6), label=Label.END)
        assert list(tc.to_utc_start(times, H)) == [ts("2024-01-01 00:00")]

    def test_instant_label_keeps_instant(self):
        times = pd.DatetimeIndex(["2024-01-01 11:00"])
        out = TimeConvention(label=Label.INSTANT).to_utc_start(times, H)
        assert list(out) == [ts("2024-01-01 11:00")]

    def test_aware_times_ignore_offset(self):
        times = pd.DatetimeIndex(["2024-01-01 06:00"]).tz_localize("Asia/Thimphu")
        out = TimeConvention(utc_offset=timedelta(hours=-5)).to_utc_start(times, H)
        assert list(out) == [ts("2024-01-01 00:00")]

    def test_aware_times_in_a_dst_zone(self):
        times = pd.DatetimeIndex(["2024-07-01 12:00"]).tz_localize("America/New_York")
        assert list(TimeConvention().to_utc_start(times, H)) == [ts("2024-07-01 16:00")]

    def test_series_input(self):
        s = pd.Series(pd.to_datetime(["2024-01-01 01:00", "2024-01-01 00:00"]))
        out = TimeConvention().to_utc_start(s, H)
        assert isinstance(out, pd.DatetimeIndex)
        assert list(out) == [ts("2024-01-01 01:00"), ts("2024-01-01 00:00")]

    def test_keeps_length_and_order(self):
        times = pd.DatetimeIndex(["2024-01-01 03:00", "2024-01-01 01:00", "2024-01-01 03:00"])
        out = TimeConvention().to_utc_start(times, H)
        assert list(out) == [ts("2024-01-01 03:00"), ts("2024-01-01 01:00"), ts("2024-01-01 03:00")]

    def test_empty(self):
        out = TimeConvention().to_utc_start(pd.DatetimeIndex([]), H)
        assert len(out) == 0 and str(out.tz) == "UTC"


class TestParseUtc:
    def test_aware_datetime(self):
        d = datetime(2024, 3, 1, 6, 0, tzinfo=timezone(timedelta(hours=6)))
        assert parse_utc(d) == ts("2024-03-01 00:00")
        assert str(parse_utc(d).tz) == "UTC"

    def test_aware_timestamp(self):
        assert parse_utc(pd.Timestamp("2024-03-01 06:00", tz="Asia/Thimphu")) == ts("2024-03-01 00:00")

    def test_date_string_is_midnight_utc(self):
        out = parse_utc("2024-03-01")
        assert out == ts("2024-03-01 00:00") and str(out.tz) == "UTC"

    def test_date_string_on_another_clock(self):
        assert parse_utc("2024-03-01", BT) == ts("2024-02-29 18:00")
        assert parse_utc("2024-03-01", timedelta(hours=-5)) == ts("2024-03-01 05:00")

    def test_offset_ignored_when_value_has_its_own(self):
        assert parse_utc("2024-03-01T06:00+06:00", timedelta(hours=-5)) == ts("2024-03-01 00:00")
        assert parse_utc(pd.Timestamp("2024-03-01", tz="UTC"), BT) == ts("2024-03-01 00:00")

    @pytest.mark.parametrize(
        "text", ["2024-03-01T06:00+06:00", "2024-03-01T00:00Z", "2024-03-01T00:00:00+00:00", "2024-02-29T19:00-05:00"]
    )
    def test_iso_with_offset(self, text):
        assert parse_utc(text) == ts("2024-03-01 00:00")

    def test_naive_datetime(self):
        with pytest.raises(TimeConventionError):
            parse_utc(datetime(2024, 3, 1, 6, 0))

    def test_naive_timestamp(self):
        with pytest.raises(TimeConventionError):
            parse_utc(pd.Timestamp("2024-03-01 06:00"))

    @pytest.mark.parametrize("text", ["2024-03-01T06:00", "2024-03-01 06:00:00"])
    def test_time_without_offset(self, text):
        with pytest.raises(TimeConventionError):
            parse_utc(text)


class TestDurations:
    @pytest.mark.parametrize(
        "value, text",
        [
            (timedelta(hours=1), "PT1H"),
            (timedelta(hours=3), "PT3H"),
            (timedelta(minutes=30), "PT30M"),
            (timedelta(hours=1, minutes=30), "PT1H30M"),
            (timedelta(seconds=90), "PT1M30S"),
            (timedelta(days=1), "P1D"),
            (timedelta(days=1, hours=2), "P1DT2H"),
            (timedelta(days=366), "P366D"),
            (timedelta(0), "PT0S"),
        ],
    )
    def test_iso_duration(self, value, text):
        assert iso_duration(value) == text
        assert parse_duration(text) == value

    @pytest.mark.parametrize("value", [timedelta(hours=-1), timedelta(milliseconds=500)])
    def test_iso_duration_rejects(self, value):
        with pytest.raises(ValueError):
            iso_duration(value)

    def test_parse_accepts_unnormalized(self):
        assert parse_duration("PT90M") == timedelta(minutes=90)
        assert parse_duration("P2DT6H") == timedelta(days=2, hours=6)

    @pytest.mark.parametrize("text", ["P1Y", "P1M", "P1W", "1H", "PT", "P", "PT1.5H", "", "PT-1H"])
    def test_parse_rejects(self, text):
        with pytest.raises(ValueError):
            parse_duration(text)

    @given(st.integers(min_value=0, max_value=400 * 86400))
    def test_round_trip(self, seconds):
        d = timedelta(seconds=seconds)
        assert parse_duration(iso_duration(d)) == d


class TestGrid:
    @pytest.mark.parametrize(
        "time, interval, offset",
        [
            ("2024-01-01 05:00", H, timedelta(0)),
            ("2024-01-01 05:45", Q, timedelta(0)),
            ("2024-01-01 00:00", DAY, timedelta(0)),
            ("2023-12-31 18:00", DAY, BT),
            ("2024-01-01 05:15", H, timedelta(hours=5, minutes=45)),
            ("2024-01-01 05:00", DAY, timedelta(hours=-5)),
            ("1969-12-31 23:00", H, timedelta(0)),
            ("2024-01-01 00:15", timedelta(minutes=105), timedelta(0)),
            ("2024-01-04 00:00", timedelta(minutes=105), timedelta(0)),
        ],
    )
    def test_on_grid(self, time, interval, offset):
        assert on_grid(ts(time), interval, offset)

    @pytest.mark.parametrize(
        "time, interval, offset",
        [
            ("2024-01-01 05:30", H, timedelta(0)),
            ("2024-01-01 05:50", Q, timedelta(0)),
            ("2024-01-01 06:00", DAY, timedelta(0)),
            ("2024-01-01 00:00", DAY, BT),
            ("2024-01-01 05:00", H, timedelta(hours=5, minutes=45)),
            ("2024-01-01 00:00", timedelta(minutes=105), timedelta(0)),
        ],
    )
    def test_off_grid(self, time, interval, offset):
        assert not on_grid(ts(time), interval, offset)

    def test_other_zones_are_compared_as_instants(self):
        local_midnight = pd.Timestamp("2024-01-01 00:00", tz="Asia/Thimphu")
        assert on_grid(local_midnight, DAY, BT)
        assert not on_grid(local_midnight, DAY)

    def test_floor_and_ceil(self):
        t = ts("2024-01-01 07:20")
        assert floor_to_grid(t, H) == ts("2024-01-01 07:00")
        assert ceil_to_grid(t, H) == ts("2024-01-01 08:00")
        assert floor_to_grid(t, DAY, BT) == ts("2023-12-31 18:00")
        assert ceil_to_grid(t, DAY, BT) == ts("2024-01-01 18:00")
        assert floor_to_grid(t, Q) == ts("2024-01-01 07:15")
        assert ceil_to_grid(t, Q) == ts("2024-01-01 07:30")

    def test_floor_and_ceil_keep_grid_times(self):
        t = ts("2023-12-31 18:00")
        assert floor_to_grid(t, DAY, BT) == t and ceil_to_grid(t, DAY, BT) == t

    def test_results_are_utc(self):
        local = pd.Timestamp("2024-01-01 07:20", tz="Asia/Thimphu")
        assert str(floor_to_grid(local, H).tz) == "UTC" and str(ceil_to_grid(local, H).tz) == "UTC"

    @pytest.mark.parametrize("fn", [on_grid, floor_to_grid, ceil_to_grid])
    def test_naive_time(self, fn):
        with pytest.raises(ValueError):
            fn(pd.Timestamp("2024-01-01 00:00"), H)

    @pytest.mark.parametrize("fn", [on_grid, floor_to_grid, ceil_to_grid])
    def test_bad_interval(self, fn):
        with pytest.raises(ValueError):
            fn(ts("2024-01-01 00:00"), timedelta(0))

    @given(
        minutes=st.integers(min_value=-10_000_000, max_value=10_000_000),
        step=st.sampled_from([Q, H, DAY, timedelta(minutes=10), timedelta(minutes=105), timedelta(days=7)]),
        offset_minutes=st.integers(min_value=-14 * 60, max_value=14 * 60),
    )
    def test_floor_and_ceil_bracket_the_time(self, minutes, step, offset_minutes):
        t = ts("2000-01-01") + timedelta(minutes=minutes)
        offset = timedelta(minutes=offset_minutes)
        lo, hi = floor_to_grid(t, step, offset), ceil_to_grid(t, step, offset)
        assert lo <= t <= hi and hi - lo in (timedelta(0), step)
        assert on_grid(lo, step, offset) and on_grid(hi, step, offset)


class TestIsoOffset:
    @pytest.mark.parametrize(
        "offset, text",
        [
            (timedelta(0), "+00:00"),
            (BT, "+06:00"),
            (timedelta(hours=-5), "-05:00"),
            (timedelta(hours=5, minutes=45), "+05:45"),
            (timedelta(hours=-3, minutes=-30), "-03:30"),
            (timedelta(hours=14), "+14:00"),
        ],
    )
    def test_values(self, offset, text):
        assert iso_offset(offset) == text

    @pytest.mark.parametrize(
        "offset", [timedelta(hours=6, seconds=1), timedelta(hours=15), timedelta(hours=-14, minutes=-1)]
    )
    def test_bad(self, offset):
        with pytest.raises(ValueError):
            iso_offset(offset)

    @pytest.mark.parametrize(
        "offset",
        [timedelta(0), BT, timedelta(hours=-5), timedelta(hours=5, minutes=45), timedelta(hours=-3, minutes=-30),
         timedelta(hours=14), timedelta(hours=-14)],
    )
    def test_parse_round_trip(self, offset):
        assert parse_offset(iso_offset(offset)) == offset

    def test_parse_values(self):
        assert parse_offset("+06:00") == timedelta(hours=6)
        assert parse_offset("-03:30") == timedelta(hours=-3, minutes=-30)
        assert parse_offset("+00:00") == timedelta(0)

    @pytest.mark.parametrize("text", ["06:00", "+6:00", "+0600", "+06:0", "+06:60", "+15:00", "-14:01", "Z", "", "+06:00 ", 6])
    def test_parse_bad(self, text):
        with pytest.raises(ValueError):
            parse_offset(text)
