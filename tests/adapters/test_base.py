from __future__ import annotations

import json
from datetime import timedelta

import pandas as pd
import pytest

from pointseries.adapters.base import Adapter, AdapterError, FetchRequest
from pointseries.ratelimit import RateLimiter, Window
from pointseries.timeconv import Label, TimeConvention
from tests.adapters.dummy import DummyAdapter
from tests.helpers import GELEPHU, GHI, TEMP, ts

DAY = timedelta(days=1)


class TestFetchRequest:
    def test_good(self):
        r = FetchRequest(GELEPHU, ("ghi", "temp_2m"), ts("2024-01-01"), ts("2024-01-02"))
        assert r.variables == ("ghi", "temp_2m")

    @pytest.mark.parametrize("variables", [(), ("temp_2m", "ghi"), ("ghi", "ghi")])
    def test_bad_variables(self, variables):
        with pytest.raises(ValueError):
            FetchRequest(GELEPHU, variables, ts("2024-01-01"), ts("2024-01-02"))

    def test_start_not_before_end(self):
        with pytest.raises(ValueError):
            FetchRequest(GELEPHU, ("ghi",), ts("2024-01-02"), ts("2024-01-02"))

    def test_naive_times(self):
        with pytest.raises(ValueError):
            FetchRequest(GELEPHU, ("ghi",), pd.Timestamp("2024-01-01"), ts("2024-01-02"))

    def test_non_utc_times(self):
        start = pd.Timestamp("2024-01-01 06:00", tz="Asia/Thimphu")
        with pytest.raises(ValueError):
            FetchRequest(GELEPHU, ("ghi",), start, ts("2024-01-02"))


class TestDefaults:
    def test_class_attribute_defaults(self):
        a = DummyAdapter()
        assert a.rate_limits == ()
        assert a.credential_env is None
        assert a.max_span is None
        assert a.provisional_age is None
        assert dict(Adapter.step_limits) == {}

    def test_no_default_interval_or_fill_gap(self):
        # Nothing about a source's step can be assumed, so each adapter declares both.
        assert not hasattr(Adapter, "interval")
        assert not hasattr(Adapter, "max_fill_gap")

    def test_abstract(self):
        with pytest.raises(TypeError):
            Adapter()  # type: ignore[abstract]

    def test_variable(self):
        assert DummyAdapter().variable("ghi") == GHI

    def test_unknown_variable_lists_known(self):
        with pytest.raises(AdapterError) as info:
            DummyAdapter().variable("dni")
        assert "ghi" in str(info.value) and "temp_2m" in str(info.value)

    def test_convention_for_defaults_to_class_convention(self):
        assert DummyAdapter().convention_for("ghi") == TimeConvention()

    def test_cost_default(self):
        r = FetchRequest(GELEPHU, ("ghi",), ts("2024-01-01"), ts("2025-01-01"))
        assert DummyAdapter().cost(r) == 1.0


class Spanned(DummyAdapter):
    name = "dummy_spanned"
    max_span = timedelta(days=10)


class TestPlan:
    def test_one_request_without_max_span(self):
        reqs = DummyAdapter().plan(GELEPHU, ("temp_2m", "ghi", "ghi"), ts("2024-01-01"), ts("2025-01-01"))
        assert reqs == [FetchRequest(GELEPHU, ("ghi", "temp_2m"), ts("2024-01-01"), ts("2025-01-01"))]

    def test_cut_by_max_span(self):
        reqs = Spanned().plan(GELEPHU, ("ghi",), ts("2024-01-01"), ts("2024-01-26"))
        assert [(r.start, r.end) for r in reqs] == [
            (ts("2024-01-01"), ts("2024-01-11")),
            (ts("2024-01-11"), ts("2024-01-21")),
            (ts("2024-01-21"), ts("2024-01-26")),
        ]
        assert all(r.variables == ("ghi",) for r in reqs)

    def test_exact_multiple(self):
        reqs = Spanned().plan(GELEPHU, ("ghi",), ts("2024-01-01"), ts("2024-01-21"))
        assert len(reqs) == 2

    def test_unknown_variable(self):
        with pytest.raises(AdapterError):
            DummyAdapter().plan(GELEPHU, ("dni",), ts("2024-01-01"), ts("2024-01-02"))

    def test_bad_times(self):
        with pytest.raises(ValueError):
            DummyAdapter().plan(GELEPHU, ("ghi",), ts("2024-01-02"), ts("2024-01-01"))


class Revised(DummyAdapter):
    name = "dummy_revised"
    provisional_age = timedelta(days=90)


class TestProvisional:
    def req(self, start, end):
        return FetchRequest(GELEPHU, ("ghi",), ts(start), ts(end))

    def test_never_without_age(self):
        assert not DummyAdapter().is_provisional(self.req("2026-11-01", "2026-12-01"), ts("2026-12-01"))

    def test_recent_is_provisional(self):
        now = ts("2026-12-01")
        a = Revised()
        assert a.is_provisional(self.req("2026-11-01", "2026-11-02"), now)
        assert a.is_provisional(self.req("2025-01-01", "2026-10-01"), now)  # its tail is recent
        assert not a.is_provisional(self.req("2025-01-01", "2025-02-01"), now)

    def test_boundary(self):
        now = ts("2026-12-01")
        cutoff = now - timedelta(days=90)
        a = Revised()
        assert not a.is_provisional(FetchRequest(GELEPHU, ("ghi",), cutoff - DAY, cutoff), now)
        assert a.is_provisional(FetchRequest(GELEPHU, ("ghi",), cutoff - DAY, cutoff + timedelta(hours=1)), now)


class Keyed(DummyAdapter):
    name = "dummy_keyed"
    credential_env = "POINTSERIES_TEST_KEY"


class TestCredential:
    def test_none_needed(self):
        assert DummyAdapter().credential() is None

    def test_reads_env(self, monkeypatch):
        monkeypatch.setenv("POINTSERIES_TEST_KEY", "abc123")
        assert Keyed().credential() == "abc123"

    @pytest.mark.parametrize("value", [None, ""])
    def test_missing_or_empty(self, monkeypatch, value):
        if value is None:
            monkeypatch.delenv("POINTSERIES_TEST_KEY", raising=False)
        else:
            monkeypatch.setenv("POINTSERIES_TEST_KEY", value)
        with pytest.raises(AdapterError) as info:
            Keyed().credential()
        assert "POINTSERIES_TEST_KEY" in str(info.value)


class Limited(DummyAdapter):
    name = "dummy_limited"
    rate_limits = (Window(5, timedelta(minutes=1)), Window(100, DAY))


class TestLimiter:
    def test_built_from_rate_limits(self):
        lim = Limited().limiter()
        assert isinstance(lim, RateLimiter)
        assert set(lim.remaining()) == set(Limited.rate_limits)

    def test_state_file(self, tmp_path):
        lim = Limited().limiter(tmp_path)
        lim.acquire()
        path = tmp_path / "dummy_limited.json"
        assert path.is_file()
        json.loads(path.read_text())
        again = Limited().limiter(tmp_path)
        assert again.remaining()[Window(100, DAY)] == pytest.approx(99.0)

    def test_no_limits(self):
        assert DummyAdapter().limiter().remaining() == {}


def test_variables_are_declared():
    assert DummyAdapter.variables == (TEMP, GHI)
    assert Label.START == DummyAdapter.time_convention.label
