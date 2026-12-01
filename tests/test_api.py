from __future__ import annotations

import json
import shutil
import warnings
from dataclasses import dataclass, field
from datetime import date, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest

from pointseries import (
    FetchReport,
    Handoff,
    LicenceWarning,
    PointSeries,
    SiteRegistry,
    provenance_table,
)
from pointseries.adapters import AdapterError
from pointseries.adapters.files import FileAdapter
from pointseries.adapters.open_meteo import OpenMeteoArchive
from pointseries.cache import RawCache, request_key
from pointseries.http import FetchError, HttpClient
from pointseries.provenance import Licence, Manifest
from pointseries.ratelimit import WaitTooLong, Window
from pointseries.sites import SiteError
from pointseries.timeconv import Label, TimeConvention, TimeConventionError
from pointseries.variables import Kind, Variable
from tests.adapters.dummy import URL, DummyAdapter
from tests.helpers import (
    BT,
    GELEPHU,
    NC_LICENCE,
    RAIN,
    THIMPHU,
    grid,
    qualities,
    times,
    ts,
    values,
)

DAY = timedelta(days=1)
H = timedelta(hours=1)
TEMP_COL = ("dummy", "gelephu", "temp_2m")
GHI_COL = ("dummy", "gelephu", "ghi")


class DailyDummy(DummyAdapter):
    name = "dummy_daily"
    max_span = DAY


class RevisedDummy(DummyAdapter):
    name = "dummy_revised"
    provisional_age = timedelta(days=90)


class LimitedDummy(DummyAdapter):
    name = "dummy_limited"
    max_span = DAY
    rate_limits = (Window(1, DAY),)


class NcDummy(DummyAdapter):
    name = "dummy_nc"
    licence = NC_LICENCE


@dataclass
class Server:
    """Plays the dummy endpoint. Each knob changes what it returns."""

    nulls: dict[str, set[str]] = field(default_factory=dict)     # variable -> {"2024-01-01T05:00"}
    omit: set[str] = field(default_factory=set)                   # timestamps left out of the body
    override: dict[tuple[str, str], float] = field(default_factory=dict)
    fail_starts: set[str] = field(default_factory=set)            # request starts answered with 404
    garbage_starts: set[str] = field(default_factory=set)         # request starts answered with a 200 that is not JSON
    calls: list[dict[str, str]] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith(URL)
        params = dict(request.url.params)
        self.calls.append(params)
        start = pd.Timestamp(params["start"])
        if start.strftime("%Y-%m-%d") in self.fail_starts:
            return httpx.Response(404)
        if start.strftime("%Y-%m-%d") in self.garbage_starts:
            return httpx.Response(200, content=b"<html>Service busy</html>")
        times_ = pd.date_range(start, pd.Timestamp(params["end"]), freq="1h", inclusive="left")
        keys = [t.strftime("%Y-%m-%dT%H:%M") for t in times_]
        keep = [k for k in keys if k not in self.omit]
        doc: dict[str, list] = {"time": [k + "Z" for k in keep]}
        for var in params["variables"].split(","):
            col = []
            for k in keep:
                hour = int(k[11:13])
                if k in self.nulls.get(var, set()):
                    col.append(None)
                elif (var, k) in self.override:
                    col.append(self.override[(var, k)])
                elif var == "temp_2m":
                    col.append(20.0 + hour % 5)
                else:
                    col.append(100.0 * (hour % 10))
            doc[var] = col
        return httpx.Response(200, content=json.dumps(doc).encode())


class Clock:
    def __init__(self, now: str = "2026-12-01"):
        self.now = ts(now)

    def __call__(self) -> pd.Timestamp:
        return self.now


@pytest.fixture
def server():
    return Server()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def make(tmp_path, server, clock):
    opened: list[PointSeries] = []

    def _make(*adapters, commercial=False, root=None):
        http = HttpClient(transport=httpx.MockTransport(server), sleep=lambda s: None)
        ps = PointSeries(
            root or tmp_path / "data",
            SiteRegistry([GELEPHU, THIMPHU]),
            adapters=adapters or (DummyAdapter(),),
            commercial=commercial,
            http=http,
            clock=clock,
        )
        opened.append(ps)
        return ps

    yield _make
    for ps in opened:
        ps.close()


def day_rows(ps, var="temp_2m", dataset="dummy"):
    return ps.series(dataset, "gelephu", var)


class TestFetchReport:
    def test_ok(self):
        assert FetchReport("dummy", "gelephu").ok is True
        r = FetchReport("dummy", "gelephu", failed=[(None, FetchError("u", 404, 1, "HTTP 404"))])  # type: ignore[list-item]
        assert r.ok is False


class TestSession:
    def test_catalogue_includes_builtins(self, make):
        ps = make()
        names = ps.catalogue.names()
        assert {"temp_2m", "ghi", "dni", "precipitation"} <= set(names)

    def test_adapter_lookup(self, make):
        mine = DummyAdapter()
        ps = make(mine)
        assert ps.adapter("dummy") is mine
        om = ps.adapter("open_meteo_archive")
        assert isinstance(om, OpenMeteoArchive)
        assert ps.adapter("open_meteo_archive") is om
        with pytest.raises(AdapterError):
            ps.adapter("nope")

    def test_duplicate_adapter_names(self, make):
        with pytest.raises(ValueError):
            make(DummyAdapter(), DummyAdapter())

    def test_conflicting_variable(self, make):
        class Kelvin(DummyAdapter):
            name = "dummy_kelvin"
            variables = (Variable("temp_2m", "K", Kind.INSTANTANEOUS),)

        with pytest.raises(ValueError):
            make(Kelvin())

    def test_creates_root(self, make, tmp_path):
        make(root=tmp_path / "new" / "root")
        assert (tmp_path / "new" / "root").is_dir()

    def test_close_twice_and_context(self, make):
        ps = make()
        ps.close()
        ps.close()
        with make() as inside:
            assert isinstance(inside, PointSeries)

    def test_passed_client_left_open(self, tmp_path, server, clock):
        http = HttpClient(transport=httpx.MockTransport(server), sleep=lambda s: None)
        with PointSeries(tmp_path, SiteRegistry([GELEPHU]), adapters=[DummyAdapter()], http=http, clock=clock):
            pass
        params = {"site": "gelephu", "variables": "ghi", "start": "2024-01-01T00:00:00+00:00", "end": "2024-01-01T01:00:00+00:00"}
        assert http.get(URL, params=params)
        http.close()


class TestFetch:
    def test_stores_series(self, make, server):
        ps = make()
        report = ps.fetch("dummy", "gelephu", ["temp_2m", "ghi"], "2024-01-01", "2024-01-02")
        assert (report.dataset_id, report.site) == ("dummy", "gelephu")
        assert (report.requests, report.fetched, report.from_cache) == (1, 1, 0)
        assert report.failed == [] and report.ok
        assert report.rows_written == 48
        assert len(server.calls) == 1
        temp = day_rows(ps)
        assert times(temp) == list(grid("2024-01-01", 24))
        assert values(temp)[:6] == [20.0, 21.0, 22.0, 23.0, 24.0, 20.0]
        assert set(qualities(temp)) == {"ok"}
        assert values(day_rows(ps, "ghi"))[:3] == [0.0, 100.0, 200.0]

    def test_manifest(self, make):
        ps = make()
        ps.fetch("dummy", "gelephu", ["temp_2m", "ghi"], "2024-01-01", "2024-01-02")
        m = ps.manifest("dummy", "gelephu", "temp_2m")
        assert (m.dataset_id, m.site, m.variable, m.unit) == ("dummy", "gelephu", "temp_2m", "degC")
        assert (m.adapter, m.adapter_version) == ("dummy", "1")
        assert m.licence == DummyAdapter.licence
        assert len(m.raw) == 1
        req = ps.adapter("dummy").plan(GELEPHU, ("ghi", "temp_2m"), ts("2024-01-01"), ts("2024-01-02"))[0]
        assert m.raw[0].key == request_key("dummy", ps.adapter("dummy").request_description(req))
        assert [s.name for s in m.steps] == ["regularize", "check_range", "check_step_change"]
        # ghi defines no step-change limit, so that check does not run for it.
        assert [s.name for s in ps.manifest("dummy", "gelephu", "ghi").steps] == ["regularize", "check_range"]
        assert ps.manifest("dummy", "gelephu", "dni") is None

    def test_second_fetch_does_nothing(self, make, server):
        ps = make()
        ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        again = ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        assert (again.requests, again.fetched, again.from_cache, again.rows_written) == (0, 0, 0, 0)
        assert len(server.calls) == 1

    def test_fetches_only_what_is_missing(self, make, server):
        ps = make()
        ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        report = ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-03")
        assert report.requests == 1 and report.rows_written == 24
        assert pd.Timestamp(server.calls[-1]["start"]) == ts("2024-01-02")
        assert len(day_rows(ps)) == 48

    def test_steps_read_as_history(self, make):
        ps = make()
        ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-03", "2024-01-04")
        m = ps.manifest("dummy", "gelephu", "temp_2m")
        assert [s.name for s in m.steps] == ["regularize", "check_range", "check_step_change"] * 2
        assert len(m.raw) == 2

    def test_hole_between_fetches_is_not_marked_missing(self, make):
        ps = make()
        ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-03", "2024-01-04")
        assert len(day_rows(ps)) == 48
        report = ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-04")
        assert report.requests == 1

    def test_raw_cache_is_reused(self, make, server, tmp_path):
        ps = make()
        ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        ps.close()
        shutil.rmtree(tmp_path / "data" / "clean")
        ps2 = make()
        report = ps2.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        assert (report.requests, report.from_cache, report.fetched) == (1, 1, 0)
        assert len(server.calls) == 1
        assert len(day_rows(ps2)) == 24

    def test_skipped_hours_stored_as_missing(self, make, server):
        server.omit = {"2024-01-01T00:00", "2024-01-01T05:00", "2024-01-01T23:00"}
        server.nulls = {"temp_2m": {"2024-01-01T10:00"}}
        ps = make()
        report = ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        temp = day_rows(ps)
        assert times(temp) == list(grid("2024-01-01", 24))
        missing = [t.hour for t, q in zip(times(temp), qualities(temp)) if q == "missing"]
        assert missing == [0, 5, 10, 23]
        assert report.rows_written == 24
        assert ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02").requests == 0

    def test_checks_flag_and_keep_values(self, make, server):
        server.override = {("temp_2m", "2024-01-01T03:00"): 99.0}
        ps = make()
        ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        temp = day_rows(ps)
        assert values(temp)[3] == 99.0
        assert qualities(temp)[3] == "suspect_step"   # out of range too; the worse flag wins
        assert qualities(temp)[4] == "suspect_step"   # jumps back down
        steps = {s.name: s.changed for s in ps.manifest("dummy", "gelephu", "temp_2m").steps}
        assert steps["check_range"] == 1

    def test_failed_request_recorded(self, make, server):
        server.fail_starts = {"2024-01-02"}
        ps = make(DailyDummy())
        report = ps.fetch("dummy_daily", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-04")
        assert (report.requests, report.fetched) == (3, 2)
        assert len(report.failed) == 1 and not report.ok
        req, err = report.failed[0]
        assert req.start == ts("2024-01-02") and isinstance(err, FetchError)
        assert len(day_rows(ps, dataset="dummy_daily")) == 48
        server.fail_starts = set()
        retry = ps.fetch("dummy_daily", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-04")
        assert retry.requests == 1 and retry.ok

    def test_unparseable_response_is_quarantined(self, make, server, tmp_path):
        server.garbage_starts = {"2024-01-02"}
        ps = make(DailyDummy())
        report = ps.fetch("dummy_daily", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-04")
        assert (report.requests, report.fetched) == (3, 3)
        assert len(report.failed) == 1 and not report.ok
        req, err = report.failed[0]
        assert req.start == ts("2024-01-02")
        moved = list((tmp_path / "data" / "quarantine" / "dummy_daily").glob("*.bin"))
        assert len(moved) == 1 and moved[0].read_bytes() == b"<html>Service busy</html>"
        assert any(str(moved[0]) in note for note in getattr(err, "__notes__", []))
        assert len(list(RawCache(tmp_path / "data").records("dummy_daily"))) == 2
        assert len(day_rows(ps, dataset="dummy_daily")) == 48

        server.garbage_starts = set()
        retry = ps.fetch("dummy_daily", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-04")
        assert (retry.requests, retry.fetched, retry.from_cache) == (1, 1, 0) and retry.ok
        assert len(day_rows(ps, dataset="dummy_daily")) == 72

    def test_bad_bytes_already_cached_are_quarantined(self, make, server, tmp_path):
        ps = make()
        adapter = ps.adapter("dummy")
        req = adapter.plan(GELEPHU, ("temp_2m",), ts("2024-01-01"), ts("2024-01-02"))[0]
        cache = RawCache(tmp_path / "data")
        cache.put("dummy", adapter.request_description(req), b"truncated {")
        report = ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        assert (report.from_cache, report.fetched, len(report.failed)) == (1, 0, 1)
        assert server.calls == []
        assert not cache.has("dummy", adapter.request_description(req))
        assert len(list((tmp_path / "data" / "quarantine" / "dummy").glob("*.json"))) == 1

        again = ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        assert (again.from_cache, again.fetched) == (0, 1) and again.ok
        assert len(day_rows(ps)) == 24

    def test_wait_too_long_stops_the_run(self, make, server):
        ps = make(LimitedDummy())
        report = ps.fetch("dummy_limited", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-04")
        assert report.requests == 3 and report.fetched == 1
        assert len(report.failed) == 2
        errors = [e for _, e in report.failed]
        assert all(isinstance(e, WaitTooLong) for e in errors)
        assert errors[0] is errors[1]
        assert len(server.calls) == 1
        assert len(day_rows(ps, dataset="dummy_limited")) == 24

    def test_provisional_vintage_and_refresh(self, make, server, clock, tmp_path):
        clock.now = ts("2024-01-10")
        ps = make(RevisedDummy())
        ps.fetch("dummy_revised", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        cache = RawCache(tmp_path / "data")
        assert [r.vintage for r in cache.records("dummy_revised")] == [date(2024, 1, 10)]

        clock.now = ts("2024-01-11")
        plain = ps.fetch("dummy_revised", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        assert plain.requests == 0

        fresh = ps.fetch("dummy_revised", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02", refresh=True)
        assert (fresh.requests, fresh.fetched) == (1, 1)
        assert fresh.rows_written == 0  # same values came back
        assert sorted(r.vintage for r in cache.records("dummy_revised")) == [date(2024, 1, 10), date(2024, 1, 11)]
        assert len(ps.manifest("dummy_revised", "gelephu", "temp_2m").raw) == 2

    def test_settled_data_has_no_vintage(self, make, tmp_path):
        ps = make(RevisedDummy())  # clock at 2026-12-01
        ps.fetch("dummy_revised", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        assert [r.vintage for r in RawCache(tmp_path / "data").records("dummy_revised")] == [None]

    def test_other_site(self, make, server):
        ps = make()
        ps.fetch("dummy", "thimphu", ["ghi"], "2024-01-01", "2024-01-02")
        assert server.calls[0]["site"] == "thimphu"
        assert len(ps.series("dummy", "thimphu", "ghi")) == 24

    def test_series_range(self, make):
        ps = make()
        ps.fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")
        part = ps.series("dummy", "gelephu", "temp_2m", "2024-01-01T06:00Z", "2024-01-01T09:00Z")
        assert times(part) == list(grid("2024-01-01 06:00", 3))

    def test_unknown_site(self, make):
        with pytest.raises(SiteError):
            make().fetch("dummy", "paro", ["temp_2m"], "2024-01-01", "2024-01-02")

    def test_unknown_dataset(self, make):
        with pytest.raises(AdapterError):
            make().fetch("nope", "gelephu", ["temp_2m"], "2024-01-01", "2024-01-02")

    def test_unknown_variable(self, make):
        with pytest.raises(AdapterError):
            make().fetch("dummy", "gelephu", ["dni"], "2024-01-01", "2024-01-02")

    def test_ambiguous_time(self, make):
        with pytest.raises(TimeConventionError):
            make().fetch("dummy", "gelephu", ["temp_2m"], "2024-01-01T05:00", "2024-01-02")

    def test_start_not_before_end(self, make):
        with pytest.raises(ValueError):
            make().fetch("dummy", "gelephu", ["temp_2m"], "2024-01-02", "2024-01-02")

    def test_no_variables(self, make):
        with pytest.raises(ValueError):
            make().fetch("dummy", "gelephu", [], "2024-01-01", "2024-01-02")


@pytest.fixture
def stocked(make, server):
    server.nulls = {"temp_2m": {"2024-01-01T05:00", "2024-01-01T06:00"}}
    ps = make()
    ps.fetch("dummy", "gelephu", ["temp_2m", "ghi"], "2024-01-01", "2024-01-03")
    return ps


class TestFrame:
    def test_shape(self, stocked):
        h = stocked.frame([TEMP_COL, GHI_COL], "2024-01-01", "2024-01-03")
        assert isinstance(h, Handoff)
        assert list(h.frame.index) == list(grid("2024-01-01", 48))
        assert str(h.frame.index.tz) == "UTC"
        assert list(h.frame.columns.names) == ["site", "variable", "dataset_id"]
        assert list(h.frame.columns) == [("gelephu", "temp_2m", "dummy"), ("gelephu", "ghi", "dummy")]
        assert h.quality.shape == h.frame.shape
        assert list(h.quality.columns) == list(h.frame.columns)
        assert list(h.completeness.index) == list(h.frame.columns)
        assert list(h.completeness.columns) == ["ok", "suspect", "filled", "climatology", "missing"]
        assert np.allclose(h.completeness.sum(axis=1), 1.0)
        assert len(h.manifests) == 2 and h.warnings == []

    def test_fills_short_gaps_but_store_stays_unfilled(self, stocked):
        h = stocked.frame([TEMP_COL], "2024-01-01", "2024-01-03")
        col = ("gelephu", "temp_2m", "dummy")
        # 04:00 is 24.0 and 07:00 is 22.0, so 05:00 and 06:00 fill to 23.333 and 22.667.
        assert h.frame[col].iloc[5] == pytest.approx(24.0 - 2.0 / 3.0)
        assert h.frame[col].iloc[6] == pytest.approx(24.0 - 4.0 / 3.0)
        assert list(h.quality[col].iloc[4:8]) == ["ok", "filled", "filled", "ok"]
        assert h.completeness.loc[col, "filled"] == pytest.approx(2 / 48)
        assert qualities(stocked.series(*TEMP_COL))[5] == "missing"

    def test_max_gap_override(self, stocked):
        h = stocked.frame([TEMP_COL], "2024-01-01", "2024-01-03", max_gap=H)
        col = ("gelephu", "temp_2m", "dummy")
        assert list(h.quality[col].iloc[5:7]) == ["missing", "missing"]
        assert np.isnan(h.frame[col].iloc[5])

    def test_manifest_steps(self, stocked):
        h = stocked.frame([TEMP_COL], "2024-01-01", "2024-01-03")
        stored = stocked.manifest(*TEMP_COL)
        m = h.manifests[0]
        assert m.steps[: len(stored.steps)] == stored.steps
        assert [s.name for s in m.steps[len(stored.steps):]] == ["regularize", "fill_gaps"]
        assert m.raw == stored.raw

    def test_climatology_step(self, stocked):
        h = stocked.frame([TEMP_COL], "2024-01-01", "2024-01-03", climatology=True)
        assert [s.name for s in h.manifests[0].steps][-3:] == ["regularize", "fill_gaps", "fill_climatology"]

    def test_unfetched_range_is_missing(self, stocked):
        h = stocked.frame([GHI_COL], "2024-01-01", "2024-01-04")
        col = ("gelephu", "ghi", "dummy")
        assert len(h.frame) == 72
        assert h.frame[col].iloc[48:].isna().all()
        assert set(h.quality[col].iloc[48:]) == {"missing"}
        assert h.completeness.loc[col, "missing"] == pytest.approx(1 / 3)

    def test_resample_daily(self, stocked):
        h = stocked.frame([GHI_COL, TEMP_COL], "2024-01-01", "2024-01-03", interval=DAY)
        assert list(h.frame.index) == [ts("2024-01-01"), ts("2024-01-02")]
        ghi = h.frame[("gelephu", "ghi", "dummy")]
        assert list(ghi) == [pytest.approx(400.0), pytest.approx(400.0)]
        temp = h.frame[("gelephu", "temp_2m", "dummy")]
        assert list(temp) == [20.0, 20.0]  # instantaneous: the value at midnight
        assert h.manifests[0].steps[-1].name == "resample"
        assert h.manifests[0].steps[-1].params == {"from": "PT1H", "to": "P1D", "kind": "mean", "utc_offset": "+00:00"}

    def test_instantaneous_refined_to_the_end(self, stocked):
        h = stocked.frame([TEMP_COL], "2024-01-01", "2024-01-02", interval=timedelta(minutes=30))
        col = ("gelephu", "temp_2m", "dummy")
        assert len(h.frame) == 48
        # 23:00 is 23.0 and midnight is 20.0, so 23:30 interpolates to 21.5.
        assert h.frame[col].iloc[-1] == pytest.approx(21.5)
        assert h.quality[col].iloc[-1] == "ok"
        assert h.manifests[0].steps[-1].params["kind"] == "instantaneous"

    def test_provenance_and_attributions(self, stocked):
        h = stocked.frame([TEMP_COL, GHI_COL], "2024-01-01", "2024-01-03")
        pd.testing.assert_frame_equal(h.provenance(), provenance_table(h.manifests))
        assert h.attributions() == ["Data by Example"]

    def test_citations(self, make):
        class CitedDummy(DummyAdapter):
            name = "dummy_cited"
            licence = Licence("CC BY 4.0", "https://example.org/open", "Data by Example", True, "Example (2024). https://doi.org/10.1/x")

        ps = make(CitedDummy())
        ps.fetch("dummy_cited", "gelephu", ["ghi"], "2024-01-01", "2024-01-02")
        h = ps.frame([("dummy_cited", "gelephu", "ghi")], "2024-01-01", "2024-01-02")
        assert h.citations() == ["Example (2024). https://doi.org/10.1/x"]

    def test_series_holds_the_unfilled_rows_read(self, stocked):
        h = stocked.frame([TEMP_COL, GHI_COL], "2024-01-01", "2024-01-02")
        assert list(h.series.columns) == list(stocked.series(*TEMP_COL).columns)
        temp = h.series[h.series["variable"] == "temp_2m"]
        assert times(temp) == list(grid("2024-01-01", 24))
        assert qualities(temp)[5:7] == ["missing", "missing"]
        assert list(h.series["variable"].drop_duplicates()) == ["temp_2m", "ghi"]

    def test_series_is_whole_for_climatology(self, stocked):
        h = stocked.frame([TEMP_COL], "2024-01-01", "2024-01-02", climatology=True)
        assert len(h.series) == 48

    def test_stored_and_request(self, stocked):
        h = stocked.frame([TEMP_COL], "2024-01-01", "2024-01-03", max_gap=H)
        assert h.stored == [stocked.manifest(*TEMP_COL)]
        assert h.request == {
            "columns": [["dummy", "gelephu", "temp_2m"]],
            "start": "2024-01-01T00:00:00+00:00",
            "end": "2024-01-03T00:00:00+00:00",
            "interval": "PT1H",
            "utc_offset": "+00:00",
            "max_gap": "PT1H",
            "climatology": False,
        }
        assert stocked.frame([TEMP_COL], "2024-01-01", "2024-01-03").request["max_gap"] is None

    def test_commercial_warns_and_records(self, make):
        ps = make(NcDummy(), commercial=True)
        ps.fetch("dummy_nc", "gelephu", ["ghi"], "2024-01-01", "2024-01-02")
        with pytest.warns(LicenceWarning):
            h = ps.frame([("dummy_nc", "gelephu", "ghi")], "2024-01-01", "2024-01-02")
        assert len(h.warnings) == 1
        last = h.manifests[0].steps[-1]
        assert last.name == "licence_check" and last.note == h.warnings[0]

    def test_non_commercial_is_quiet(self, make):
        ps = make(NcDummy())
        ps.fetch("dummy_nc", "gelephu", ["ghi"], "2024-01-01", "2024-01-02")
        with warnings.catch_warnings():
            warnings.simplefilter("error", LicenceWarning)
            h = ps.frame([("dummy_nc", "gelephu", "ghi")], "2024-01-01", "2024-01-02")
        assert h.warnings == []
        assert "licence_check" not in [s.name for s in h.manifests[0].steps]

    def test_never_downloads(self, stocked, server):
        before = len(server.calls)
        stocked.frame([TEMP_COL], "2024-01-01", "2024-01-05")
        assert len(server.calls) == before

    @pytest.mark.parametrize(
        "columns, start, end",
        [
            ([], "2024-01-01", "2024-01-02"),
            ([TEMP_COL, TEMP_COL], "2024-01-01", "2024-01-02"),
            ([TEMP_COL], "2024-01-02", "2024-01-01"),
            ([TEMP_COL], "2024-01-01T00:30Z", "2024-01-02"),
        ],
    )
    def test_value_errors(self, stocked, columns, start, end):
        with pytest.raises(ValueError):
            stocked.frame(columns, start, end)

    def test_unknown_series(self, stocked):
        with pytest.raises(KeyError):
            stocked.frame([("dummy", "gelephu", "dni")], "2024-01-01", "2024-01-02")


RAIN_COL = ("nchm_rain", "gelephu", "precipitation")
STATION_TERMS = Licence("Research only", "https://example.org/station", "Rainfall courtesy of the station", False)


def daily_station(tmp_path) -> FileAdapter:
    """Daily rainfall for Bhutan local days 1 to 3 January 2024; 2 January is blank."""
    path = tmp_path / "rain.csv"
    path.write_text("Date,Rainfall (mm)\n2024-01-01,5\n2024-01-02,\n2024-01-03,7.5\n")
    return FileAdapter(
        "nchm_rain",
        path,
        site=GELEPHU,
        time_column="Date",
        columns={"Rainfall (mm)": ("precipitation", "mm")},
        variables=[RAIN],
        time_convention=TimeConvention(utc_offset=BT, label=Label.START),
        licence=STATION_TERMS,
        interval=DAY,
        max_fill_gap=2 * DAY,
    )


class RainyDummy(DummyAdapter):
    """The dummy endpoint, declaring the shared rainfall variable too, so sessions can mix it with the station."""

    name = "dummy_rainy"
    variables = DummyAdapter.variables + (RAIN,)


@pytest.fixture
def mixed(make, tmp_path):
    """A session holding hourly UTC dummy data and the daily local-day station file."""
    ps = make(DummyAdapter(), daily_station(tmp_path))
    ps.fetch("dummy", "gelephu", ["temp_2m", "ghi"], "2024-01-01", "2024-01-03")
    ps.fetch("nchm_rain", "gelephu", ["precipitation"], "2024-01-01", "2024-01-04")
    return ps


class TestIntervals:
    def test_fetch_widens_to_the_sources_grid(self, mixed):
        rows_ = mixed.series(*RAIN_COL)
        assert times(rows_) == [ts("2023-12-31 18:00"), ts("2024-01-01 18:00"), ts("2024-01-02 18:00"), ts("2024-01-03 18:00")]
        assert values(rows_) == [5.0, None, 7.5, None]
        assert qualities(rows_) == ["ok", "missing", "ok", "missing"]

    def test_stored_regularize_step_records_the_grid(self, mixed):
        step = mixed.manifest(*RAIN_COL).steps[0]
        assert step.name == "regularize"
        assert step.params == {"interval": "P1D", "utc_offset": "+06:00"}

    def test_daily_frame_at_the_columns_own_interval(self, mixed):
        h = mixed.frame([RAIN_COL], "2024-01-01", "2024-01-04", utc_offset=BT)
        assert list(h.frame.index) == [ts("2023-12-31 18:00"), ts("2024-01-01 18:00"), ts("2024-01-02 18:00")]
        col = ("gelephu", "precipitation", "nchm_rain")
        assert list(h.frame[col]) == [5.0, pytest.approx(6.25), 7.5]
        assert list(h.quality[col]) == ["ok", "filled", "ok"]
        assert "resample" not in [s.name for s in h.manifests[0].steps]

    def test_local_days_cannot_become_utc_days(self, mixed):
        with pytest.raises(ValueError) as info:
            mixed.frame([RAIN_COL], "2024-01-01", "2024-01-04")
        assert "nchm_rain" in str(info.value)

    def test_start_off_the_frames_grid(self, mixed):
        with pytest.raises(ValueError):
            mixed.frame([RAIN_COL], "2024-01-01T00:00Z", "2024-01-03T18:00Z", utc_offset=BT)

    def test_mixed_intervals_need_an_interval(self, mixed):
        with pytest.raises(ValueError):
            mixed.frame([RAIN_COL, GHI_COL], "2024-01-01", "2024-01-03", utc_offset=BT)

    def test_hourly_utc_resampled_into_local_days(self, mixed):
        h = mixed.frame([RAIN_COL, GHI_COL], "2024-01-01", "2024-01-03", interval=DAY, utc_offset=BT)
        assert list(h.frame.index) == [ts("2023-12-31 18:00"), ts("2024-01-01 18:00")]
        rain = h.frame[("gelephu", "precipitation", "nchm_rain")]
        assert rain.iloc[0] == 5.0 and np.isnan(rain.iloc[1])  # a gap at the edge of the range is not filled
        ghi = h.frame[("gelephu", "ghi", "dummy")]
        assert np.isnan(ghi.iloc[0])  # its first six hours were never fetched
        assert ghi.iloc[1] == pytest.approx(400.0)
        assert list(h.quality[("gelephu", "ghi", "dummy")]) == ["missing", "ok"]
        assert h.manifests[1].steps[-1].params == {"from": "PT1H", "to": "P1D", "kind": "mean", "utc_offset": "+06:00"}

    def test_same_timestamps_need_no_resample(self, mixed):
        h = mixed.frame([TEMP_COL], "2024-01-01T06:00+06:00", "2024-01-03T06:00+06:00", utc_offset=BT)
        assert list(h.frame.index) == list(grid("2024-01-01", 48))
        assert "resample" not in [s.name for s in h.manifests[0].steps]

    def test_plain_dates_read_on_the_frames_clock(self, mixed):
        h = mixed.frame([TEMP_COL], "2024-01-02", "2024-01-03", utc_offset=BT)
        assert h.frame.index[0] == ts("2024-01-01 18:00") and len(h.frame) == 24

    def test_shared_variable_across_intervals(self, make, tmp_path):
        ps = make(RainyDummy(), daily_station(tmp_path))
        assert ps.catalogue.get("precipitation") == RAIN

    def test_climatology_reads_months_on_the_sources_clock(self, mixed):
        h = mixed.frame([RAIN_COL], "2024-01-01", "2024-01-04", utc_offset=BT, climatology=True)
        assert h.manifests[0].steps[-1].params == {"min_years": 3, "utc_offset": "+06:00"}


LOAD_105_COL = ("feeder_105", "gelephu", "load")


def feeder_105(tmp_path) -> FileAdapter:
    """Mean load every 105 minutes in UTC, from 00:15 on 1 January 2024 (on the 105-minute grid)."""
    times_ = pd.date_range(ts("2024-01-01 00:15"), periods=40, freq="105min")
    lines = ["Timestamp,Load (MW)"] + [f"{t:%Y-%m-%d %H:%M},{10 + i % 3}" for i, t in enumerate(times_)]
    path = tmp_path / "feeder_105.csv"
    path.write_text("\n".join(lines) + "\n")
    return FileAdapter(
        "feeder_105",
        path,
        site=GELEPHU,
        time_column="Timestamp",
        columns={"Load (MW)": ("load", "MW")},
        variables=[Variable("load", "MW", Kind.MEAN, "Feeder load", (0.0, 500.0))],
        time_convention=TimeConvention(),
        licence=STATION_TERMS,
        interval=timedelta(minutes=105),
        max_fill_gap=timedelta(hours=4),
    )


class TestIntervalsThatDoNotDivideADay:
    @pytest.fixture
    def ps(self, make, tmp_path):
        ps = make(feeder_105(tmp_path))
        ps.fetch("feeder_105", "gelephu", ["load"], "2024-01-01", "2024-01-04")
        return ps

    def test_stored_on_its_own_grid(self, ps):
        # fetch widens 1 to 4 January outward to the 105-minute grid: 22:30 UTC on 31 December.
        rows_ = ps.series(*LOAD_105_COL)
        assert times(rows_)[:2] == [ts("2023-12-31 22:30"), ts("2024-01-01 00:15")]
        assert qualities(rows_)[:2] == ["missing", "ok"]
        assert times(rows_)[-1] == ts("2024-01-03 22:15")

    def test_frame_at_its_own_interval(self, ps):
        h = ps.frame([LOAD_105_COL], "2024-01-01T00:15Z", "2024-01-02T00:45Z")
        assert len(h.frame) == 14 and h.frame.index[-1] == ts("2024-01-01 23:00")

    def test_daily_frame_refused_naming_the_column(self, ps):
        with pytest.raises(ValueError) as info:
            ps.frame([LOAD_105_COL], "2024-01-01", "2024-01-03", interval=DAY)
        assert "feeder_105" in str(info.value)

    def test_frame_start_off_its_grid(self, ps):
        with pytest.raises(ValueError):
            ps.frame([LOAD_105_COL], "2024-01-01", "2024-01-02")


EXPORT_FILES = {
    "frame.csv", "quality.csv", "completeness.csv", "provenance.csv", "series.csv", "request.json",
    "sites.yaml", "methods.md", "sources.md", "environment.json", "SHA256SUMS",
    "manifests/01_dummy__gelephu__temp_2m.json", "manifests/02_dummy__gelephu__ghi.json",
}


def files_under(folder):
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def read_wide(path):
    out = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    out.index = pd.to_datetime(out.index, utc=True).as_unit("us")
    return out


class TestExport:
    @pytest.fixture
    def handoff(self, stocked):
        return stocked.frame([TEMP_COL, GHI_COL], "2024-01-01", "2024-01-03")

    def test_files(self, stocked, handoff, tmp_path):
        out = stocked.export(handoff, tmp_path / "archive")
        assert out == tmp_path / "archive"
        found = files_under(out)
        top = {f for f in found if not f.startswith(("clean/", "raw/"))}
        assert top == EXPORT_FILES
        assert not any(f.startswith("raw/") for f in found)
        assert {f for f in found if f.startswith("clean/")} >= {
            "clean/dummy/gelephu/temp_2m/manifest.json", "clean/dummy/gelephu/ghi/manifest.json"}

    def test_tables_read_back_exactly(self, stocked, handoff, tmp_path):
        out = stocked.export(handoff, tmp_path / "archive")
        frame = read_wide(out / "frame.csv")
        assert list(frame.columns) == list(handoff.frame.columns)
        assert list(frame.columns.names) == ["site", "variable", "dataset_id"]
        assert list(frame.index) == list(handoff.frame.index)
        assert np.array_equal(frame.to_numpy(), handoff.frame.to_numpy(), equal_nan=True)
        quality = read_wide(out / "quality.csv")
        assert (quality.to_numpy() == handoff.quality.to_numpy().astype(object)).all()
        assert (out / "frame.csv").read_text().splitlines()[4].startswith("2024-01-01T00:00:00Z,")
        series = pd.read_csv(out / "series.csv")
        assert len(series) == len(handoff.series)
        assert list(series.columns) == list(handoff.series.columns)

    def test_manifests_request_and_sites(self, stocked, handoff, tmp_path):
        out = stocked.export(handoff, tmp_path / "archive")
        for i, m in enumerate(handoff.manifests, start=1):
            path = out / "manifests" / f"{i:02d}_{m.dataset_id}__{m.site}__{m.variable}.json"
            assert Manifest.from_json(path.read_text(encoding="utf-8")) == m
        assert json.loads((out / "request.json").read_text()) == handoff.request
        assert SiteRegistry.from_yaml(out / "sites.yaml").names() == ["gelephu"]
        assert SiteRegistry.from_yaml(out / "sites.yaml").get("gelephu") == GELEPHU

    def test_methods_and_sources(self, stocked, handoff, tmp_path):
        out = stocked.export(handoff, tmp_path / "archive")
        methods = (out / "methods.md").read_text(encoding="utf-8")
        for name in ("regularize", "check_range", "check_step_change", "fill_gaps"):
            assert f"`{name}`" in methods
        assert "dummy/gelephu/temp_2m (degC)" in methods and "max_gap=PT3H" in methods
        sources = (out / "sources.md").read_text(encoding="utf-8")
        for text in ("dummy", "CC BY 4.0", "https://example.org/open", "Data by Example",
                     "2026-12-01T00:00:00Z", "Data availability"):
            assert text in sources

    def test_environment(self, stocked, handoff, tmp_path):
        out = stocked.export(handoff, tmp_path / "archive")
        env = json.loads((out / "environment.json").read_text())
        assert set(env) == {"pointseries", "python", "platform", "packages", "exported_at"}
        assert env["exported_at"] == "2026-12-01T00:00:00Z"
        assert "pandas" in env["packages"] and env["packages"]["pandas"] == pd.__version__

    def test_checksums(self, stocked, handoff, tmp_path):
        import hashlib

        out = stocked.export(handoff, tmp_path / "archive")
        lines = (out / "SHA256SUMS").read_text().splitlines()
        listed = {}
        for line in lines:
            digest, name = line.split("  ", 1)
            listed[name] = digest
        assert set(listed) == files_under(out) - {"SHA256SUMS"}
        for name, digest in listed.items():
            assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest

    def test_same_handoff_same_files(self, stocked, handoff, tmp_path):
        a = stocked.export(handoff, tmp_path / "a")
        b = stocked.export(handoff, tmp_path / "b")
        assert files_under(a) == files_under(b)
        for name in files_under(a):
            assert (a / name).read_bytes() == (b / name).read_bytes(), name

    def test_folder_rebuilds_the_handoff(self, stocked, handoff, tmp_path, server, clock):
        out = stocked.export(handoff, tmp_path / "archive")
        http = HttpClient(transport=httpx.MockTransport(server), sleep=lambda s: None)
        with PointSeries(out, SiteRegistry.from_yaml(out / "sites.yaml"), adapters=[DummyAdapter()], http=http, clock=clock) as again:
            h = again.frame([TEMP_COL, GHI_COL], "2024-01-01", "2024-01-03")
        pd.testing.assert_frame_equal(h.frame, handoff.frame, check_exact=True)
        pd.testing.assert_frame_equal(h.quality, handoff.quality)
        assert h.manifests == handoff.manifests
        http.close()

    def test_climatology_handoff_rebuilds(self, stocked, tmp_path, server, clock):
        handoff = stocked.frame([TEMP_COL], "2024-01-01", "2024-01-02", climatology=True)
        out = stocked.export(handoff, tmp_path / "archive")
        with PointSeries(out, SiteRegistry([GELEPHU]), adapters=[DummyAdapter()], clock=clock) as again:
            h = again.frame([TEMP_COL], "2024-01-01", "2024-01-02", climatology=True)
        pd.testing.assert_frame_equal(h.frame, handoff.frame, check_exact=True)
        assert h.manifests == handoff.manifests

    def test_raw_included_and_replayable(self, stocked, handoff, tmp_path, clock):
        out = stocked.export(handoff, tmp_path / "archive", include_raw=True)
        cache = RawCache(out)
        refs = {r.key for m in handoff.manifests for r in m.raw}
        assert {r.key for r in cache.records("dummy")} == refs
        for m in handoff.manifests:
            for r in m.raw:
                assert cache.record("dummy", r.request, r.vintage).sha256 == r.sha256
        # A fresh store answered only from the archived responses: the source refuses every call.
        refusing = HttpClient(transport=httpx.MockTransport(lambda request: httpx.Response(403)), sleep=lambda s: None)
        replay_root = tmp_path / "replay"
        shutil.copytree(out / "raw", replay_root / "raw")
        with PointSeries(replay_root, SiteRegistry([GELEPHU]), adapters=[DummyAdapter()], http=refusing, clock=clock) as again:
            report = again.fetch("dummy", "gelephu", ["temp_2m", "ghi"], "2024-01-01", "2024-01-03")
            assert report.ok and report.from_cache == report.requests == 1
            for col in (TEMP_COL, GHI_COL):
                pd.testing.assert_frame_equal(again.series(*col), stocked.series(*col))
        refusing.close()

    def test_missing_raw_leaves_nothing(self, stocked, handoff, tmp_path):
        shutil.rmtree(tmp_path / "data" / "raw")
        from pointseries.cache import CacheMiss

        with pytest.raises(CacheMiss):
            stocked.export(handoff, tmp_path / "archive", include_raw=True)
        assert not (tmp_path / "archive").exists()
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    def test_corrupt_raw(self, stocked, handoff, tmp_path):
        from pointseries.cache import CacheCorrupt

        record = next(RawCache(tmp_path / "data").records("dummy"))
        record.path.write_bytes(b"tampered")
        with pytest.raises(CacheCorrupt):
            stocked.export(handoff, tmp_path / "archive", include_raw=True)

    def test_existing_folder(self, stocked, handoff, tmp_path):
        (tmp_path / "empty").mkdir()
        assert stocked.export(handoff, tmp_path / "empty") == tmp_path / "empty"
        (tmp_path / "full").mkdir()
        (tmp_path / "full" / "x.txt").write_text("x")
        with pytest.raises(FileExistsError):
            stocked.export(handoff, tmp_path / "full")


class TestRebuild:
    def test_same_handoff(self, stocked):
        h = stocked.frame([TEMP_COL, GHI_COL], "2024-01-01", "2024-01-03")
        again = stocked.rebuild(h.request)
        pd.testing.assert_frame_equal(again.frame, h.frame, check_exact=True)
        pd.testing.assert_frame_equal(again.quality, h.quality)
        assert again.manifests == h.manifests
        assert again.request == h.request

    def test_every_option(self, stocked):
        h = stocked.frame(
            [TEMP_COL, GHI_COL], "2024-01-01", "2024-01-03",
            interval=DAY, utc_offset=timedelta(hours=6), max_gap=timedelta(hours=1), climatology=True,
        )
        again = stocked.rebuild(h.request)
        assert again.request == h.request
        pd.testing.assert_frame_equal(again.frame, h.frame, check_exact=True)
        assert again.manifests == h.manifests

    def test_from_an_exported_folder(self, stocked, tmp_path, clock):
        h = stocked.frame([TEMP_COL, GHI_COL], "2024-01-01", "2024-01-03", max_gap=timedelta(hours=1))
        out = stocked.export(h, tmp_path / "archive")
        request = json.loads((out / "request.json").read_text(encoding="utf-8"))
        with PointSeries(out, SiteRegistry.from_yaml(out / "sites.yaml"), adapters=[DummyAdapter()], clock=clock) as again:
            rebuilt = again.rebuild(request)
        pd.testing.assert_frame_equal(rebuilt.frame, h.frame, check_exact=True)
        pd.testing.assert_frame_equal(rebuilt.quality, h.quality)
        assert rebuilt.manifests == h.manifests

    @pytest.mark.parametrize("key", ["columns", "start", "end", "interval", "utc_offset", "max_gap", "climatology"])
    def test_missing_key(self, stocked, key):
        request = dict(stocked.frame([TEMP_COL], "2024-01-01", "2024-01-02").request)
        del request[key]
        with pytest.raises(ValueError, match=key):
            stocked.rebuild(request)

    @pytest.mark.parametrize(
        "key, value",
        [("interval", "P1M"), ("interval", 3600), ("utc_offset", "6"), ("max_gap", "soon"), ("columns", ["temp_2m"])],
    )
    def test_unreadable_value(self, stocked, key, value):
        request = dict(stocked.frame([TEMP_COL], "2024-01-01", "2024-01-02").request)
        request[key] = value
        with pytest.raises(ValueError):
            stocked.rebuild(request)
