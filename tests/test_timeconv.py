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
    iso_duration,
    parse_duration,
    parse_utc,
)
from tests.helpers import ts


class TestTimeConventionFields:
    def test_defaults(self):
        tc = TimeConvention()
        assert tc.utc_offset == timedelta(0)
        assert tc.label is Label.START
        assert tc.step == timedelta(hours=1)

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

    @pytest.mark.parametrize("step", [timedelta(0), timedelta(hours=-1)])
    def test_bad_step(self, step):
        with pytest.raises(TimeConventionError):
            TimeConvention(step=step)

    def test_error_is_value_error(self):
        assert issubclass(TimeConventionError, ValueError)


class TestToUtcStart:
    def test_naive_utc_start(self):
        times = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 01:00"])
        out = TimeConvention().to_utc_start(times)
        assert list(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 01:00")]
        assert str(out.tz) == "UTC"

    def test_naive_with_offset(self):
        times = pd.DatetimeIndex(["2024-01-01 06:00", "2024-01-01 07:00"])
        out = TimeConvention(utc_offset=timedelta(hours=6)).to_utc_start(times)
        assert list(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 01:00")]

    def test_negative_offset_crosses_midnight(self):
        times = pd.DatetimeIndex(["2024-12-31 20:00"])
        out = TimeConvention(utc_offset=timedelta(hours=-5)).to_utc_start(times)
        assert list(out) == [ts("2025-01-01 01:00")]

    def test_end_label_subtracts_one_step(self):
        times = pd.DatetimeIndex(["2024-01-01 11:00", "2024-01-02 00:00"])
        out = TimeConvention(label=Label.END).to_utc_start(times)
        assert list(out) == [ts("2024-01-01 10:00"), ts("2024-01-01 23:00")]

    def test_end_label_uses_step(self):
        times = pd.DatetimeIndex(["2024-01-01 12:00"])
        out = TimeConvention(label=Label.END, step=timedelta(minutes=30)).to_utc_start(times)
        assert list(out) == [ts("2024-01-01 11:30")]

    def test_end_label_with_offset(self):
        times = pd.DatetimeIndex(["2024-01-01 07:00"])
        tc = TimeConvention(utc_offset=timedelta(hours=6), label=Label.END)
        assert list(tc.to_utc_start(times)) == [ts("2024-01-01 00:00")]

    def test_instant_label_keeps_instant(self):
        times = pd.DatetimeIndex(["2024-01-01 11:00"])
        out = TimeConvention(label=Label.INSTANT).to_utc_start(times)
        assert list(out) == [ts("2024-01-01 11:00")]

    def test_aware_times_ignore_offset(self):
        times = pd.DatetimeIndex(["2024-01-01 06:00"]).tz_localize("Asia/Thimphu")
        out = TimeConvention(utc_offset=timedelta(hours=-5)).to_utc_start(times)
        assert list(out) == [ts("2024-01-01 00:00")]

    def test_aware_times_in_a_dst_zone(self):
        times = pd.DatetimeIndex(["2024-07-01 12:00"]).tz_localize("America/New_York")
        assert list(TimeConvention().to_utc_start(times)) == [ts("2024-07-01 16:00")]

    def test_series_input(self):
        s = pd.Series(pd.to_datetime(["2024-01-01 01:00", "2024-01-01 00:00"]))
        out = TimeConvention().to_utc_start(s)
        assert isinstance(out, pd.DatetimeIndex)
        assert list(out) == [ts("2024-01-01 01:00"), ts("2024-01-01 00:00")]

    def test_keeps_length_and_order(self):
        times = pd.DatetimeIndex(["2024-01-01 03:00", "2024-01-01 01:00", "2024-01-01 03:00"])
        out = TimeConvention().to_utc_start(times)
        assert list(out) == [ts("2024-01-01 03:00"), ts("2024-01-01 01:00"), ts("2024-01-01 03:00")]

    def test_empty(self):
        out = TimeConvention().to_utc_start(pd.DatetimeIndex([]))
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
