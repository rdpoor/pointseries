from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
import respx

from pointseries.adapters import AdapterError
from pointseries.adapters.base import FetchRequest
from pointseries.adapters.open_meteo import API_NAMES, ARCHIVE_URL, OpenMeteoArchive
from pointseries.http import HttpClient
from pointseries.ratelimit import Window
from pointseries.schema import CANONICAL_COLUMNS
from pointseries.timeconv import Label
from pointseries.variables import Kind
from tests.helpers import GELEPHU, grid, qualities, times, ts, values

FIXTURES = Path(__file__).parent.parent / "fixtures" / "open_meteo_archive"
DAY = timedelta(days=1)
VARS = ("ghi", "precipitation", "temp_2m", "wind_speed_100m")


def request(start="2024-01-01", end="2024-01-02", variables=VARS) -> FetchRequest:
    return FetchRequest(GELEPHU, tuple(variables), ts(start), ts(end))


def fixture_bytes(name="gelephu_2024-01-01.json") -> bytes:
    return (FIXTURES / name).read_bytes()


@pytest.fixture
def om():
    return OpenMeteoArchive()


class TestFacts:
    def test_identity(self, om):
        assert om.name == "open_meteo_archive"
        assert om.licence.name == "CC BY 4.0"
        assert om.licence.commercial_use is False
        assert om.licence.attribution == "Weather data by Open-Meteo.com"

    def test_citation(self, om):
        lines = om.licence.citation.splitlines()
        assert len(lines) == 4
        assert lines[0].startswith("Zippenfenig, P. (2023). Open-Meteo.com Weather API")
        assert "https://doi.org/10.5281/ZENODO.7970649" in lines[0]
        assert "https://doi.org/10.24381/cds.adbb2d47" in lines[1] and lines[1].startswith("Hersbach, H.")
        assert "https://doi.org/10.24381/CDS.E2161BAC" in lines[2]
        assert "Copernicus Climate Change Service" in lines[3]

    def test_limits(self, om):
        assert set(om.rate_limits) == {
            Window(600, timedelta(minutes=1)),
            Window(5_000, timedelta(hours=1)),
            Window(10_000, DAY),
        }
        assert om.max_span == timedelta(days=366)
        assert om.provisional_age == timedelta(days=90)
        assert om.credential_env is None

    def test_every_variable_has_an_api_name(self, om):
        assert {v.name for v in om.variables} == set(API_NAMES)

    def test_interval_and_fill_gap(self, om):
        assert om.interval == timedelta(hours=1)
        assert om.max_fill_gap == timedelta(hours=3)

    def test_step_limits_are_hourly_and_name_known_variables(self, om):
        assert dict(om.step_limits) == {"temp_2m": 10.0, "wind_speed_10m": 20.0, "wind_speed_100m": 25.0}
        assert set(om.step_limits) <= {v.name for v in om.variables}

    def test_variable_descriptions_do_not_assume_an_interval(self, om):
        assert all("hour" not in v.description.lower() for v in om.variables)


class TestConvention:
    @pytest.mark.parametrize("var", ["temp_2m", "wind_speed_10m", "wind_speed_100m", "wind_direction_100m", "cloud_cover"])
    def test_instantaneous(self, om, var):
        assert om.variable(var).kind is Kind.INSTANTANEOUS
        assert om.convention_for(var).label is Label.INSTANT

    @pytest.mark.parametrize("var", ["ghi", "dni", "dhi", "precipitation"])
    def test_means_and_sums_are_end_labelled(self, om, var):
        conv = om.convention_for(var)
        assert conv.label is Label.END
        assert conv.utc_offset == timedelta(0)

    def test_every_variable_shares_the_utc_grid(self, om):
        assert {om.convention_for(v.name).utc_offset for v in om.variables} == {timedelta(0)}

    def test_unknown(self, om):
        with pytest.raises(AdapterError):
            om.convention_for("snow_depth")


class TestPlan:
    def test_widens_to_whole_days(self, om):
        reqs = om.plan(GELEPHU, ("temp_2m",), ts("2024-01-01 05:00"), ts("2024-01-03 07:00"))
        assert [(r.start, r.end) for r in reqs] == [(ts("2024-01-01"), ts("2024-01-04"))]

    def test_midnight_end_unchanged(self, om):
        reqs = om.plan(GELEPHU, ("temp_2m",), ts("2024-01-01"), ts("2024-01-03"))
        assert [(r.start, r.end) for r in reqs] == [(ts("2024-01-01"), ts("2024-01-03"))]

    def test_cut_at_max_span(self, om):
        reqs = om.plan(GELEPHU, ("ghi", "temp_2m"), ts("2015-01-01"), ts("2018-01-01"))
        assert reqs[0].start == ts("2015-01-01") and reqs[-1].end == ts("2018-01-01")
        for a, b in zip(reqs, reqs[1:]):
            assert a.end == b.start
        for r in reqs:
            assert r.end - r.start <= timedelta(days=366)
            assert r.start == r.start.normalize() and r.end == r.end.normalize()
        assert len(reqs) == 3

    def test_sorts_variables(self, om):
        reqs = om.plan(GELEPHU, ("temp_2m", "ghi"), ts("2024-01-01"), ts("2024-01-02"))
        assert reqs[0].variables == ("ghi", "temp_2m")


class TestCost:
    @pytest.mark.parametrize(
        "days, variables, expected",
        [
            (1, VARS, 1.0),          # 2 dates asked
            (13, VARS, 1.0),         # 14 dates asked
            (14, VARS, 15 / 14),     # 15 dates asked
            (27, VARS, 2.0),         # 28 dates asked
            (365, ("temp_2m",), 366 / 14),
        ],
    )
    def test_cost(self, om, days, variables, expected):
        r = FetchRequest(GELEPHU, tuple(sorted(variables)), ts("2023-01-01"), ts("2023-01-01") + timedelta(days=days))
        assert om.cost(r) == pytest.approx(expected)

    def test_nine_variables_stay_under_ten(self, om):
        r = FetchRequest(GELEPHU, tuple(sorted(API_NAMES)), ts("2023-01-01"), ts("2023-01-02"))
        assert om.cost(r) == 1.0


class TestRequestDescription:
    def test_keys_and_values(self, om):
        d = om.request_description(request(variables=("temp_2m", "ghi")[::-1]))
        assert d == {
            "url": ARCHIVE_URL,
            "latitude": 26.87,
            "longitude": 90.49,
            "start_date": "2024-01-01",
            "end_date": "2024-01-02",
            "hourly": "shortwave_radiation,temperature_2m",
            "timezone": "GMT",
            "wind_speed_unit": "ms",
        }

    def test_json_plain(self, om):
        json.dumps(om.request_description(request()))

    def test_longer_request(self, om):
        d = om.request_description(request("2024-01-01", "2024-02-01", ("temp_2m",)))
        assert (d["start_date"], d["end_date"]) == ("2024-01-01", "2024-02-01")


class TestFetch:
    def test_sends_the_described_query(self, om):
        req = request()
        expected = {k: str(v) for k, v in om.request_description(req).items() if k != "url"}
        with respx.mock(assert_all_called=True) as mock:
            route = mock.get(ARCHIVE_URL).mock(return_value=httpx.Response(200, content=b"{}"))
            with HttpClient(sleep=lambda s: None) as http:
                assert om.fetch(req, http) == b"{}"
        sent = dict(route.calls.last.request.url.params)
        assert sent == expected

    def test_passes_limiter_and_cost(self, om):
        class Lim:
            costs: list[float] = []

            def acquire(self, cost=1.0):
                self.costs.append(cost)
                return 0.0

        lim = Lim()
        req = request("2024-01-01", "2024-01-28", ("temp_2m",))
        with respx.mock() as mock:
            mock.get(ARCHIVE_URL).mock(return_value=httpx.Response(200, content=b"{}"))
            with HttpClient(sleep=lambda s: None) as http:
                om.fetch(req, http, lim)
        assert lim.costs == [pytest.approx(om.cost(req))]


class TestParse:
    def test_canonical_shape(self, om):
        out = om.parse(fixture_bytes(), request())
        assert tuple(out.columns) == CANONICAL_COLUMNS
        assert len(out) == 24 * 4
        assert set(out["site"]) == {"gelephu"}
        assert set(out["dataset_id"]) == {"open_meteo_archive"}
        units = dict(zip(out["variable"], out["unit"]))
        assert units == {"ghi": "W/m2", "precipitation": "mm", "temp_2m": "degC", "wind_speed_100m": "m/s"}

    def test_instantaneous_times_unshifted(self, om):
        out = om.parse(fixture_bytes(), request())
        temp = out[out["variable"] == "temp_2m"].sort_values("time_utc")
        assert times(temp) == list(grid("2024-01-01", 24))
        assert values(temp)[:3] == [9.1, 7.9, 7.2]

    def test_null_becomes_missing(self, om):
        out = om.parse(fixture_bytes(), request())
        temp = out[out["variable"] == "temp_2m"].sort_values("time_utc")
        assert values(temp)[5] is None and qualities(temp)[5] == "missing"
        assert qualities(temp).count("missing") == 1

    def test_means_shift_back_an_hour(self, om):
        raw = json.loads(fixture_bytes())
        out = om.parse(fixture_bytes(), request())
        ghi = out[out["variable"] == "ghi"].sort_values("time_utc")
        assert times(ghi) == list(grid("2024-01-01", 24))
        # The value labelled 01:00 covers 00:00 to 01:00, so it lands on 00:00.
        assert values(ghi)[0] == raw["hourly"]["shortwave_radiation"][1]
        # The value labelled 2024-01-02T00:00 lands on 2024-01-01T23:00.
        assert values(ghi)[23] == raw["hourly"]["shortwave_radiation"][24]
        # The null labelled 13:00 lands on 12:00.
        assert values(ghi)[12] is None and qualities(ghi)[12] == "missing"

    def test_sums_shift_too(self, om):
        out = om.parse(fixture_bytes(), request())
        rain = out[out["variable"] == "precipitation"].sort_values("time_utc")
        # Rain labelled 20:00 and 21:00 lands on 19:00 and 20:00.
        wet = [t.hour for t, v in zip(times(rain), values(rain)) if v]
        assert wet == [19, 20]

    def test_only_requested_variables(self, om):
        out = om.parse(fixture_bytes(), request(variables=("temp_2m",)))
        assert set(out["variable"]) == {"temp_2m"} and len(out) == 24

    def test_drops_rows_outside_request(self, om):
        out = om.parse(fixture_bytes(), request("2024-01-01 06:00", "2024-01-01 12:00", ("temp_2m",)))
        assert times(out) == list(grid("2024-01-01 06:00", 6))

    def test_error_body(self, om):
        with pytest.raises(AdapterError) as info:
            om.parse(fixture_bytes("error.json"), request())
        assert "tempeture_2m" in str(info.value)

    def test_no_hourly_block(self, om):
        raw = json.loads(fixture_bytes())
        del raw["hourly"]
        with pytest.raises(AdapterError):
            om.parse(json.dumps(raw).encode(), request())

    def test_missing_variable(self, om):
        raw = json.loads(fixture_bytes())
        del raw["hourly"]["precipitation"]
        with pytest.raises(AdapterError):
            om.parse(json.dumps(raw).encode(), request())

    def test_wrong_unit(self, om):
        raw = json.loads(fixture_bytes())
        raw["hourly_units"]["temperature_2m"] = "°F"
        with pytest.raises(AdapterError):
            om.parse(json.dumps(raw, ensure_ascii=False).encode(), request())

    def test_not_json(self, om):
        with pytest.raises(AdapterError):
            om.parse(b"<html>Bad gateway</html>", request())


@pytest.mark.network
def test_live_archive(tmp_path):
    om = OpenMeteoArchive()
    req = request("2024-01-01", "2024-01-02", ("ghi", "temp_2m"))
    with HttpClient() as http:
        raw = om.fetch(req, http, om.limiter(tmp_path))
    out = om.parse(raw, req)
    assert len(out) == 48
