from __future__ import annotations

import hashlib
from datetime import timedelta

import pandas as pd
import pytest

from pointseries.adapters import AdapterError
from pointseries.adapters.base import FetchRequest
from pointseries.adapters.files import FileAdapter
from pointseries.provenance import Licence
from pointseries.schema import CANONICAL_COLUMNS
from pointseries.timeconv import Label, TimeConvention
from pointseries.variables import Kind, Variable
from tests.helpers import (
    BT,
    DAY,
    GELEPHU,
    RAIN,
    TEMP,
    THIMPHU,
    Q,
    grid,
    qualities,
    times,
    ts,
    values,
)

LOAD = Variable("load", "MW", Kind.MEAN, "Feeder load", (0.0, 500.0))
RESEARCH = Licence("Research only", "https://example.org/terms", "Data courtesy of the utility", False)
BHUTAN = TimeConvention(utc_offset=timedelta(hours=6), label=Label.START)

CSV = (
    "Timestamp,Load (kW),Temp (F),Notes\n"
    "2024-01-01 06:00,1500,50,\n"
    "2024-01-01 07:00,1600,,cloudy\n"
    "2024-01-01 08:00,,59,\n"
    "2024-01-01 09:00,1800,68,\n"
)


def write_csv(tmp_path, text=CSV, name="feeder.csv"):
    path = tmp_path / name
    path.write_text(text)
    return path


def make(path, **kw) -> FileAdapter:
    args = dict(
        site=GELEPHU,
        time_column="Timestamp",
        columns={"Load (kW)": ("load", "kW"), "Temp (F)": ("temp_2m", "degF")},
        variables=[LOAD, TEMP],
        time_convention=BHUTAN,
        licence=RESEARCH,
        interval=timedelta(hours=1),
        max_fill_gap=timedelta(hours=3),
    )
    args.update(kw)
    return FileAdapter("feeder_gelephu", path, **args)


DAILY_RAIN = "Date,Rainfall (mm)\n2024-01-01,5\n2024-01-02,\n2024-01-03,7.5\n"


def make_daily(path, **kw) -> FileAdapter:
    """A station file of daily rainfall for Bhutan local days."""
    args = dict(
        site=GELEPHU,
        time_column="Date",
        columns={"Rainfall (mm)": ("precipitation", "mm")},
        variables=[RAIN],
        time_convention=BHUTAN,
        licence=RESEARCH,
        interval=DAY,
        max_fill_gap=timedelta(days=2),
    )
    args.update(kw)
    return FileAdapter("nchm_gelephu_rain", path, **args)


def req(variables=("load", "temp_2m"), start="2024-01-01", end="2024-01-02", site=GELEPHU):
    return FetchRequest(site, tuple(variables), ts(start), ts(end))


class TestConstruction:
    def test_instance_facts(self, tmp_path):
        a = make(write_csv(tmp_path), interval=timedelta(minutes=30), max_fill_gap=timedelta(hours=1), version="2")
        assert a.name == "feeder_gelephu"
        assert a.licence == RESEARCH
        assert a.time_convention == BHUTAN
        assert a.interval == timedelta(minutes=30)
        assert a.max_fill_gap == timedelta(hours=1)
        assert a.version == "2"
        assert {v.name for v in a.variables} == {"load", "temp_2m"}

    def test_interval_and_fill_gap_are_required(self, tmp_path):
        path = write_csv(tmp_path)
        base = dict(
            site=GELEPHU,
            time_column="Timestamp",
            columns={"Load (kW)": ("load", "kW")},
            variables=[LOAD],
            time_convention=BHUTAN,
            licence=RESEARCH,
        )
        with pytest.raises(TypeError):
            FileAdapter("f", path, **base, max_fill_gap=timedelta(hours=3))  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            FileAdapter("f", path, **base, interval=timedelta(hours=1))  # type: ignore[call-arg]

    @pytest.mark.parametrize("interval", [timedelta(0), timedelta(hours=-1)])
    def test_bad_interval(self, tmp_path, interval):
        with pytest.raises(AdapterError):
            make(write_csv(tmp_path), interval=interval)

    def test_step_limits(self, tmp_path):
        assert dict(make(write_csv(tmp_path)).step_limits) == {}
        a = make(write_csv(tmp_path), step_limits={"load": 50.0})
        assert dict(a.step_limits) == {"load": 50.0}

    def test_step_limit_for_unmapped_variable(self, tmp_path):
        with pytest.raises(AdapterError):
            make(write_csv(tmp_path), step_limits={"ghi": 100.0})

    def test_missing_file(self, tmp_path):
        with pytest.raises(AdapterError):
            make(tmp_path / "nope.csv")

    def test_wrong_extension(self, tmp_path):
        with pytest.raises(AdapterError):
            make(write_csv(tmp_path, name="feeder.txt"))

    def test_unmapped_variable(self, tmp_path):
        with pytest.raises(AdapterError):
            make(write_csv(tmp_path), variables=[LOAD])

    def test_unconvertible_unit(self, tmp_path):
        with pytest.raises(AdapterError):
            make(write_csv(tmp_path), columns={"Load (kW)": ("load", "kWh")})


class TestPlan:
    def test_one_request(self, tmp_path):
        a = make(write_csv(tmp_path))
        reqs = a.plan(GELEPHU, ("temp_2m", "load"), ts("2020-01-01"), ts("2030-01-01"))
        assert reqs == [req(("load", "temp_2m"), "2020-01-01", "2030-01-01")]

    def test_wrong_site(self, tmp_path):
        with pytest.raises(AdapterError):
            make(write_csv(tmp_path)).plan(THIMPHU, ("load",), ts("2024-01-01"), ts("2024-01-02"))

    def test_variable_not_in_file(self, tmp_path):
        with pytest.raises(AdapterError):
            make(write_csv(tmp_path)).plan(GELEPHU, ("ghi",), ts("2024-01-01"), ts("2024-01-02"))


class TestDescriptionAndFetch:
    def test_description(self, tmp_path):
        path = write_csv(tmp_path)
        a = make(path)
        d = a.request_description(req())
        assert set(d) == {"file", "sha256", "sheet", "site", "variables", "start", "end"}
        assert d["file"] == "feeder.csv"
        assert str(tmp_path) not in str(d)
        assert d["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert d["sheet"] is None
        assert d["site"] == "gelephu"
        assert list(d["variables"]) == ["load", "temp_2m"]
        assert pd.Timestamp(d["start"]) == ts("2024-01-01") and pd.Timestamp(d["end"]) == ts("2024-01-02")

    def test_editing_the_file_changes_the_hash(self, tmp_path):
        path = write_csv(tmp_path)
        a = make(path)
        before = a.request_description(req())["sha256"]
        path.write_text(CSV.replace("1500", "1501"))
        assert a.request_description(req())["sha256"] != before

    def test_fetch_returns_bytes(self, tmp_path):
        path = write_csv(tmp_path)
        assert make(path).fetch(req(), http=None) == path.read_bytes()  # type: ignore[arg-type]


class TestParse:
    def test_converts_units_and_times(self, tmp_path):
        path = write_csv(tmp_path)
        a = make(path)
        out = a.parse(path.read_bytes(), req())
        assert tuple(out.columns) == CANONICAL_COLUMNS
        load = out[out["variable"] == "load"].sort_values("time_utc")
        temp = out[out["variable"] == "temp_2m"].sort_values("time_utc")
        assert times(load) == list(grid("2024-01-01 00:00", 4))
        assert values(load) == [1.5, 1.6, None, 1.8]
        assert qualities(load) == ["ok", "ok", "missing", "ok"]
        assert values(temp) == [pytest.approx(10.0), None, pytest.approx(15.0), pytest.approx(20.0)]
        assert set(out["unit"][out["variable"] == "load"]) == {"MW"}
        assert set(out["unit"][out["variable"] == "temp_2m"]) == {"degC"}
        assert set(out["dataset_id"]) == {"feeder_gelephu"}
        assert set(out["site"]) == {"gelephu"}

    def test_end_labelled_file(self, tmp_path):
        path = write_csv(tmp_path)
        a = make(path, time_convention=TimeConvention(utc_offset=timedelta(hours=6), label=Label.END))
        out = a.parse(path.read_bytes(), req(("load",), "2023-12-31", "2024-01-02"))
        assert times(out)[0] == ts("2023-12-31 23:00")

    def test_only_requested_variables(self, tmp_path):
        path = write_csv(tmp_path)
        out = make(path).parse(path.read_bytes(), req(("load",)))
        assert set(out["variable"]) == {"load"}

    def test_trims_to_request(self, tmp_path):
        path = write_csv(tmp_path)
        out = make(path).parse(path.read_bytes(), req(("load",), "2024-01-01 01:00", "2024-01-01 03:00"))
        assert times(out) == [ts("2024-01-01 01:00"), ts("2024-01-01 02:00")]

    def test_time_format(self, tmp_path):
        text = "Timestamp,Load (kW)\n01/01/2024 06:00,1500\n01/01/2024 07:00,1600\n"
        path = write_csv(tmp_path, text)
        a = make(path, columns={"Load (kW)": ("load", "kW")}, variables=[LOAD], time_format="%d/%m/%Y %H:%M")
        out = a.parse(path.read_bytes(), req(("load",)))
        assert times(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 01:00")]

    def test_missing_time_column(self, tmp_path):
        path = write_csv(tmp_path, CSV.replace("Timestamp", "When"))
        with pytest.raises(AdapterError):
            make(path).parse(path.read_bytes(), req())

    def test_missing_mapped_column(self, tmp_path):
        path = write_csv(tmp_path, CSV.replace("Load (kW)", "Load"))
        with pytest.raises(AdapterError):
            make(path).parse(path.read_bytes(), req())

    def test_unreadable_timestamp_names_row(self, tmp_path):
        bad = CSV.replace("2024-01-01 08:00", "not a time")
        path = write_csv(tmp_path, bad)
        with pytest.raises(AdapterError) as info:
            make(path).parse(path.read_bytes(), req())
        assert "row 4" in str(info.value)

    def test_daily_file_of_local_days(self, tmp_path):
        path = write_csv(tmp_path, DAILY_RAIN, "rain.csv")
        a = make_daily(path)
        out = a.parse(path.read_bytes(), FetchRequest(GELEPHU, ("precipitation",), ts("2023-12-31 18:00"), ts("2024-01-03 18:00")))
        assert times(out) == [ts("2023-12-31 18:00"), ts("2024-01-01 18:00"), ts("2024-01-02 18:00")]
        assert values(out) == [5.0, None, 7.5]
        assert qualities(out) == ["ok", "missing", "ok"]
        assert set(out["unit"]) == {"mm"}

    def test_end_labelled_daily_file(self, tmp_path):
        path = write_csv(tmp_path, DAILY_RAIN, "rain.csv")
        a = make_daily(path, time_convention=TimeConvention(utc_offset=BT, label=Label.END))
        out = a.parse(path.read_bytes(), FetchRequest(GELEPHU, ("precipitation",), ts("2023-12-30 18:00"), ts("2024-01-03 18:00")))
        assert times(out)[0] == ts("2023-12-30 18:00")

    def test_fifteen_minute_file(self, tmp_path):
        text = "Timestamp,Load (kW)\n2024-01-01 00:15,1000\n2024-01-01 00:30,1100\n2024-01-01 00:45,\n"
        path = write_csv(tmp_path, text)
        a = make(
            path,
            columns={"Load (kW)": ("load", "kW")},
            variables=[LOAD],
            time_convention=TimeConvention(label=Label.END),
            interval=Q,
            max_fill_gap=timedelta(minutes=45),
        )
        out = a.parse(path.read_bytes(), req(("load",)))
        assert times(out) == list(grid("2024-01-01 00:00", 3, "15min"))
        assert values(out) == [1.0, 1.1, None]

    def test_timestamp_off_the_grid_names_row(self, tmp_path):
        path = write_csv(tmp_path, "Date,Rainfall (mm)\n2024-01-01,5\n2024-01-02 12:00,3\n", "rain.csv")
        a = make_daily(path)
        with pytest.raises(AdapterError) as info:
            a.parse(path.read_bytes(), FetchRequest(GELEPHU, ("precipitation",), ts("2023-12-31 18:00"), ts("2024-01-03 18:00")))
        assert "row 3" in str(info.value)

    def test_excel(self, tmp_path):
        pytest.importorskip("openpyxl")
        path = tmp_path / "station.xlsx"
        df = pd.DataFrame(
            {"Timestamp": pd.to_datetime(["2024-01-01 06:00", "2024-01-01 07:00"]), "Temp (F)": [50.0, 59.0]}
        )
        with pd.ExcelWriter(path) as xw:
            pd.DataFrame({"x": [1]}).to_excel(xw, sheet_name="Notes", index=False)
            df.to_excel(xw, sheet_name="Hourly", index=False)
        a = make(path, columns={"Temp (F)": ("temp_2m", "degF")}, variables=[TEMP], sheet="Hourly")
        assert a.request_description(req(("temp_2m",)))["sheet"] == "Hourly"
        out = a.parse(path.read_bytes(), req(("temp_2m",)))
        assert values(out) == [pytest.approx(10.0), pytest.approx(15.0)]
        assert times(out) == [ts("2024-01-01 00:00"), ts("2024-01-01 01:00")]
