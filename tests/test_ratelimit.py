from __future__ import annotations

import threading
from datetime import timedelta

import pytest

from pointseries.ratelimit import RateLimiter, RateLimitError, WaitTooLong, Window

MINUTE = timedelta(minutes=1)
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)


class FakeTime:
    """A clock that only moves when something sleeps or the test says so."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def limiter(windows, t: FakeTime, **kw) -> RateLimiter:
    return RateLimiter("test", windows, clock=t.clock, sleep=t.sleep, **kw)


class TestWindow:
    @pytest.mark.parametrize("limit, period", [(0, MINUTE), (-1, MINUTE), (1, timedelta(0)), (1, -MINUTE)])
    def test_must_be_positive(self, limit, period):
        with pytest.raises(ValueError):
            Window(limit, period)

    def test_hashable(self):
        assert {Window(1, MINUTE): 1}[Window(1, MINUTE)] == 1


class TestErrors:
    def test_wait_too_long_fields(self):
        w = Window(1, DAY)
        err = WaitTooLong(3600.0, w)
        assert err.wait_seconds == 3600.0 and err.window == w
        assert isinstance(err, RateLimitError)


class TestAcquire:
    def test_no_windows_never_waits(self):
        t = FakeTime()
        rl = limiter([], t)
        for _ in range(1000):
            assert rl.acquire() == 0
        assert t.slept == []
        assert rl.remaining() == {}

    def test_within_limit_no_wait(self):
        t = FakeTime()
        rl = limiter([Window(3, MINUTE)], t)
        assert [rl.acquire() for _ in range(3)] == [0, 0, 0]
        assert t.slept == []

    def test_waits_for_oldest_call_to_leave_window(self):
        t = FakeTime()
        rl = limiter([Window(2, MINUTE)], t, max_wait=120)
        rl.acquire()
        t.now += 10
        rl.acquire()
        waited = rl.acquire()
        assert waited == pytest.approx(50.0)
        assert t.slept and sum(t.slept) == pytest.approx(50.0)

    def test_every_window_is_honoured(self):
        t = FakeTime()
        rl = limiter([Window(10, MINUTE), Window(12, HOUR)], t, max_wait=10_000)
        for _ in range(10):
            rl.acquire()
        # The minute window is full: wait one minute.
        assert rl.would_wait() == pytest.approx(60.0)
        t.now += 60
        rl.acquire()
        rl.acquire()
        # Now the hour window is full: 12 calls, the oldest made an hour ago minus 60 s.
        assert rl.would_wait() == pytest.approx(3600.0 - 60.0)

    def test_fractional_cost(self):
        t = FakeTime()
        w = Window(3, MINUTE)
        rl = limiter([w], t)
        rl.acquire(1.5)
        rl.acquire(1.5)
        assert rl.remaining()[w] == pytest.approx(0.0)
        assert rl.would_wait(0.5) == pytest.approx(60.0)

    def test_would_wait_changes_nothing(self):
        t = FakeTime()
        w = Window(2, MINUTE)
        rl = limiter([w], t)
        rl.acquire()
        before = rl.remaining()
        rl.would_wait()
        rl.would_wait(2)
        assert rl.remaining() == before
        assert t.slept == []

    @pytest.mark.parametrize("cost", [0, -1])
    def test_cost_must_be_positive(self, cost):
        rl = limiter([Window(2, MINUTE)], FakeTime())
        with pytest.raises(ValueError):
            rl.would_wait(cost)
        with pytest.raises(ValueError):
            rl.acquire(cost)

    def test_cost_above_a_window_limit(self):
        rl = limiter([Window(10, MINUTE), Window(2, HOUR)], FakeTime())
        with pytest.raises(ValueError):
            rl.acquire(3)

    def test_wait_too_long_records_nothing(self):
        t = FakeTime()
        w = Window(1, DAY)
        rl = limiter([w], t, max_wait=60)
        rl.acquire()
        with pytest.raises(WaitTooLong) as info:
            rl.acquire()
        assert info.value.window == w
        assert info.value.wait_seconds == pytest.approx(86400.0)
        assert t.slept == []
        assert rl.remaining()[w] == pytest.approx(0.0)

    def test_wait_equal_to_max_wait_is_allowed(self):
        t = FakeTime()
        rl = limiter([Window(1, MINUTE)], t, max_wait=60)
        rl.acquire()
        assert rl.acquire() == pytest.approx(60.0)

    def test_remaining(self):
        t = FakeTime()
        a, b = Window(10, MINUTE), Window(100, HOUR)
        rl = limiter([a, b], t)
        rl.acquire(2)
        assert rl.remaining() == {a: pytest.approx(8.0), b: pytest.approx(98.0)}
        t.now += 61
        assert rl.remaining() == {a: pytest.approx(10.0), b: pytest.approx(98.0)}

    def test_thread_safe(self):
        t = FakeTime()
        w = Window(10_000, HOUR)
        rl = limiter([w], t)

        def work():
            for _ in range(250):
                rl.acquire()

        threads = [threading.Thread(target=work) for _ in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert rl.remaining()[w] == pytest.approx(10_000 - 2_000)


class TestState:
    def test_survives_restart(self, tmp_path):
        path = tmp_path / "state.json"
        t = FakeTime()
        w = Window(10, DAY)
        rl = limiter([w], t, state_path=path)
        for _ in range(4):
            rl.acquire()
        assert path.exists()
        again = limiter([w], t, state_path=path)
        assert again.remaining()[w] == pytest.approx(6.0)

    def test_old_calls_dropped_on_load(self, tmp_path):
        path = tmp_path / "state.json"
        t = FakeTime()
        w = Window(10, DAY)
        rl = limiter([w], t, state_path=path)
        rl.acquire(3)
        t.now += 86400 + 1
        rl2 = limiter([w], t, state_path=path)
        assert rl2.remaining()[w] == pytest.approx(10.0)

    def test_missing_file_starts_empty(self, tmp_path):
        w = Window(5, MINUTE)
        rl = limiter([w], FakeTime(), state_path=tmp_path / "nope.json")
        assert rl.remaining()[w] == pytest.approx(5.0)

    @pytest.mark.parametrize("text", ["not json", '{"calls": "x"}', "[1, 2"])
    def test_bad_file(self, tmp_path, text):
        path = tmp_path / "state.json"
        path.write_text(text)
        with pytest.raises(ValueError):
            limiter([Window(5, MINUTE)], FakeTime(), state_path=path)
        assert path.read_text() == text

    def test_saved_after_each_call(self, tmp_path):
        path = tmp_path / "state.json"
        t = FakeTime()
        w = Window(10, DAY)
        rl = limiter([w], t, state_path=path)
        rl.acquire()
        first = path.read_text()
        rl.acquire()
        assert path.read_text() != first
