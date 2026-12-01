from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timedelta, timezone

import pytest

from pointseries.cache import (
    CacheConflict,
    CacheCorrupt,
    CacheError,
    CacheMiss,
    RawCache,
    RawRecord,
    request_key,
)
from tests.helpers import utc

REQ = {"latitude": 26.87, "longitude": 90.49, "hourly": "temperature_2m", "dates": ["2024-01-01", "2024-01-02"]}


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class TestRequestKey:
    def test_shape(self):
        assert re.fullmatch(r"[0-9a-f]{64}", request_key("src", REQ))

    def test_matches_documented_encoding(self):
        expected = hashlib.sha256(canonical({"source": "src", "request": REQ, "vintage": None}).encode()).hexdigest()
        assert request_key("src", REQ) == expected

    def test_vintage_encoding(self):
        doc = {"source": "src", "request": REQ, "vintage": "2026-11-30"}
        expected = hashlib.sha256(canonical(doc).encode()).hexdigest()
        assert request_key("src", REQ, date(2026, 11, 30)) == expected

    def test_dict_order_does_not_matter(self):
        a = {"b": 1, "a": {"y": 2, "x": 3}}
        b = {"a": {"x": 3, "y": 2}, "b": 1}
        assert request_key("src", a) == request_key("src", b)

    def test_everything_counts(self):
        base = request_key("src", REQ)
        assert request_key("other", REQ) != base
        assert request_key("src", {**REQ, "latitude": 26.88}) != base
        assert request_key("src", REQ, date(2026, 11, 30)) != base
        assert request_key("src", REQ, date(2026, 11, 30)) != request_key("src", REQ, date(2026, 12, 1))

    @pytest.mark.parametrize("bad", [{"when": datetime(2024, 1, 1)}, {"s": {1, 2}}, {"b": b"x"}])
    def test_non_json_values(self, bad):
        with pytest.raises(TypeError):
            request_key("src", bad)


class TestRawCache:
    def test_creates_root(self, tmp_path):
        RawCache(tmp_path / "new" / "dir")
        assert (tmp_path / "new" / "dir").is_dir()

    def test_put_get(self, tmp_path):
        cache = RawCache(tmp_path)
        data = b"hello \x00 world"
        rec = cache.put("src", REQ, data, fetched_at=utc("2026-12-01T10:00:00"))
        assert isinstance(rec, RawRecord)
        assert rec.key == request_key("src", REQ)
        assert rec.source == "src"
        assert rec.request == REQ
        assert rec.vintage is None
        assert rec.fetched_at == utc("2026-12-01T10:00:00")
        assert rec.sha256 == hashlib.sha256(data).hexdigest()
        assert rec.size == len(data)
        assert rec.path.read_bytes() == data
        assert cache.has("src", REQ)
        assert cache.get("src", REQ) == data
        assert cache.record("src", REQ) == rec

    def test_layout(self, tmp_path):
        cache = RawCache(tmp_path)
        rec = cache.put("src", REQ, b"x")
        key = rec.key
        base = tmp_path / "raw" / "src" / key[:2]
        assert rec.path == base / f"{key}.bin"
        assert (base / f"{key}.json").is_file()

    def test_no_temp_files_left(self, tmp_path):
        cache = RawCache(tmp_path)
        rec = cache.put("src", REQ, b"x")
        assert sorted(p.name for p in rec.path.parent.iterdir()) == sorted([f"{rec.key}.bin", f"{rec.key}.json"])

    def test_fetched_at_defaults_to_now(self, tmp_path):
        before = datetime.now(timezone.utc)
        rec = RawCache(tmp_path).put("src", REQ, b"x")
        after = datetime.now(timezone.utc)
        assert before - timedelta(seconds=1) <= rec.fetched_at <= after + timedelta(seconds=1)
        assert rec.fetched_at.utcoffset() == timedelta(0)

    def test_fetched_at_stored_in_utc(self, tmp_path):
        bhutan = timezone(timedelta(hours=6))
        rec = RawCache(tmp_path).put("src", REQ, b"x", fetched_at=datetime(2026, 12, 1, 16, 0, tzinfo=bhutan))
        assert rec.fetched_at == utc("2026-12-01T10:00:00")
        assert rec.fetched_at.utcoffset() == timedelta(0)

    def test_naive_fetched_at(self, tmp_path):
        with pytest.raises(ValueError):
            RawCache(tmp_path).put("src", REQ, b"x", fetched_at=datetime(2026, 12, 1, 10, 0))

    def test_same_bytes_is_noop(self, tmp_path):
        cache = RawCache(tmp_path)
        first = cache.put("src", REQ, b"x", fetched_at=utc("2026-01-01T00:00:00"))
        second = cache.put("src", REQ, b"x", fetched_at=utc("2026-06-01T00:00:00"))
        assert second == first
        assert second.fetched_at == utc("2026-01-01T00:00:00")

    def test_different_bytes_conflict(self, tmp_path):
        cache = RawCache(tmp_path)
        cache.put("src", REQ, b"x")
        with pytest.raises(CacheConflict):
            cache.put("src", REQ, b"y")
        assert cache.get("src", REQ) == b"x"

    def test_vintage_gives_its_own_entry(self, tmp_path):
        cache = RawCache(tmp_path)
        cache.put("src", REQ, b"v1", vintage=date(2026, 11, 1))
        cache.put("src", REQ, b"v2", vintage=date(2026, 12, 1))
        assert cache.get("src", REQ, date(2026, 11, 1)) == b"v1"
        assert cache.get("src", REQ, date(2026, 12, 1)) == b"v2"
        assert not cache.has("src", REQ)
        assert cache.record("src", REQ, date(2026, 12, 1)).vintage == date(2026, 12, 1)

    def test_miss(self, tmp_path):
        cache = RawCache(tmp_path)
        assert not cache.has("src", REQ)
        with pytest.raises(CacheMiss):
            cache.get("src", REQ)
        with pytest.raises(CacheMiss):
            cache.record("src", REQ)

    def test_miss_is_key_error(self):
        assert issubclass(CacheMiss, KeyError) and issubclass(CacheMiss, CacheError)

    def test_data_without_sidecar_counts_as_absent(self, tmp_path):
        cache = RawCache(tmp_path)
        rec = cache.put("src", REQ, b"x")
        rec.path.with_suffix(".json").unlink()
        assert not cache.has("src", REQ)
        with pytest.raises(CacheMiss):
            cache.get("src", REQ)
        assert list(cache.records()) == []

    def test_corrupt(self, tmp_path):
        cache = RawCache(tmp_path)
        rec = cache.put("src", REQ, b"original")
        rec.path.write_bytes(b"tampered")
        with pytest.raises(CacheCorrupt):
            cache.get("src", REQ)

    def test_survives_a_new_instance(self, tmp_path):
        rec = RawCache(tmp_path).put("src", REQ, b"x", vintage=date(2026, 12, 1))
        again = RawCache(tmp_path)
        assert again.record("src", REQ, date(2026, 12, 1)) == rec
        assert again.get("src", REQ, date(2026, 12, 1)) == b"x"

    def test_records(self, tmp_path):
        cache = RawCache(tmp_path)
        made = [
            cache.put("b_src", {"n": 1}, b"1"),
            cache.put("a_src", {"n": 2}, b"2"),
            cache.put("a_src", {"n": 3}, b"3"),
            cache.put("b_src", {"n": 4}, b"4"),
        ]
        expected = sorted(made, key=lambda r: (r.source, r.key))
        assert list(cache.records()) == expected
        assert list(cache.records("a_src")) == [r for r in expected if r.source == "a_src"]
        assert list(cache.records("nothing")) == []


class TestQuarantine:
    AT = utc("2026-12-01T14:30:05.123456")

    @pytest.fixture
    def cache(self, tmp_path):
        c = RawCache(tmp_path)
        c.put("src", REQ, b"<html>error</html>", fetched_at=utc("2026-12-01T14:00:00"))
        return c

    def test_moves_bytes_and_sidecar(self, cache, tmp_path):
        key = request_key("src", REQ)
        moved = cache.quarantine("src", REQ, reason="not JSON", at=self.AT)
        assert moved == tmp_path / "quarantine" / "src" / f"{key}-20261201T143005123456Z.bin"
        assert moved.read_bytes() == b"<html>error</html>"
        assert not (tmp_path / "raw" / "src" / key[:2] / f"{key}.bin").exists()
        assert not (tmp_path / "raw" / "src" / key[:2] / f"{key}.json").exists()

    def test_sidecar_keeps_fields_and_adds_why(self, cache):
        moved = cache.quarantine("src", REQ, reason="not JSON", at=self.AT)
        doc = json.loads(moved.with_suffix(".json").read_text())
        assert doc["key"] == request_key("src", REQ)
        assert doc["sha256"] == hashlib.sha256(b"<html>error</html>").hexdigest()
        assert doc["request"] == REQ and doc["source"] == "src"
        assert doc["fetched_at"] == "2026-12-01T14:00:00+00:00"
        assert doc["reason"] == "not JSON"
        assert datetime.fromisoformat(doc["quarantined_at"]) == self.AT

    def test_key_is_free_again(self, cache):
        cache.quarantine("src", REQ, reason="not JSON", at=self.AT)
        assert not cache.has("src", REQ)
        assert list(cache.records()) == []
        with pytest.raises(CacheMiss):
            cache.get("src", REQ)
        record = cache.put("src", REQ, b'{"ok": true}')
        assert cache.get("src", REQ) == b'{"ok": true}' and record.size == 12

    def test_same_moment_twice_gets_distinct_names(self, cache):
        first = cache.quarantine("src", REQ, reason="one", at=self.AT)
        cache.put("src", REQ, b"<html>again</html>")
        second = cache.quarantine("src", REQ, reason="two", at=self.AT)
        assert first != second and first.exists() and second.exists()
        assert second.name.endswith("Z-2.bin")
        assert json.loads(second.with_suffix(".json").read_text())["reason"] == "two"

    def test_vintage(self, tmp_path):
        c = RawCache(tmp_path)
        c.put("src", REQ, b"x", vintage=date(2026, 11, 30))
        c.put("src", REQ, b"y")
        c.quarantine("src", REQ, date(2026, 11, 30), reason="bad", at=self.AT)
        assert not c.has("src", REQ, date(2026, 11, 30))
        assert c.has("src", REQ)

    def test_default_time_is_now(self, cache):
        before = datetime.now(timezone.utc)
        moved = cache.quarantine("src", REQ, reason="bad")
        when = datetime.fromisoformat(json.loads(moved.with_suffix(".json").read_text())["quarantined_at"])
        assert before <= when <= datetime.now(timezone.utc)

    def test_nothing_stored(self, tmp_path):
        with pytest.raises(CacheMiss):
            RawCache(tmp_path).quarantine("src", REQ, reason="bad")

    def test_naive_time(self, cache):
        with pytest.raises(ValueError):
            cache.quarantine("src", REQ, reason="bad", at=datetime(2026, 12, 1, 14, 30))
        assert cache.has("src", REQ)
