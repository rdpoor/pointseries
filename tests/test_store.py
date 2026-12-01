from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from pointseries.provenance import Manifest, Step
from pointseries.schema import CANONICAL_COLUMNS, SchemaError
from pointseries.store import CleanStore
from tests.helpers import (
    grid,
    make_frame,
    make_manifest,
    raw_ref,
    rows,
    times,
    ts,
    values,
)

H = timedelta(hours=1)
SID = ("test", "gelephu", "temp_2m")


def series_dir(root):
    return root / "clean" / "test" / "gelephu" / "temp_2m"


@pytest.fixture
def store(tmp_path):
    return CleanStore(tmp_path)


class TestWriteRead:
    def test_creates_root(self, tmp_path):
        CleanStore(tmp_path / "a" / "b")
        assert (tmp_path / "a" / "b").is_dir()

    def test_round_trip(self, store):
        f = make_frame(grid("2024-01-01", 5), [1.0, 2.0, np.nan, 4.0, 5.0])
        store.write(f, make_manifest())
        got = store.read(*SID)
        assert tuple(got.columns) == CANONICAL_COLUMNS
        assert rows(got) == rows(f)
        assert str(got["time_utc"].dt.tz) == "UTC"
        assert got["value"].dtype == np.float64

    def test_read_sorted(self, store):
        t = grid("2024-01-01", 4)
        f = make_frame(t[::-1], [4.0, 3.0, 2.0, 1.0])
        store.write(f, make_manifest())
        assert values(store.read(*SID)) == [1.0, 2.0, 3.0, 4.0]

    def test_read_range_is_half_open(self, store):
        store.write(make_frame(grid("2024-01-01", 6), range(6)), make_manifest())
        got = store.read(*SID, ts("2024-01-01 01:00"), ts("2024-01-01 04:00"))
        assert times(got) == list(grid("2024-01-01 01:00", 3))
        assert values(store.read(*SID, start=ts("2024-01-01 04:00"))) == [4.0, 5.0]
        assert values(store.read(*SID, end=ts("2024-01-01 02:00"))) == [0.0, 1.0]

    def test_read_missing_series_is_empty(self, store):
        got = store.read("nope", "gelephu", "temp_2m")
        assert tuple(got.columns) == CANONICAL_COLUMNS and len(got) == 0

    def test_read_out_of_range_is_empty(self, store):
        store.write(make_frame(grid("2024-01-01", 3), [1.0, 2.0, 3.0]), make_manifest())
        assert len(store.read(*SID, ts("2025-01-01"), ts("2025-02-01"))) == 0

    def test_new_rows_replace_same_times_and_keep_others(self, store):
        store.write(make_frame(grid("2024-01-01", 4), [1.0, 2.0, 3.0, 4.0]), make_manifest())
        store.write(make_frame(grid("2024-01-01 02:00", 3), [30.0, 40.0, 50.0]), make_manifest())
        assert values(store.read(*SID)) == [1.0, 2.0, 30.0, 40.0, 50.0]

    def test_year_files(self, store, tmp_path):
        t = pd.DatetimeIndex([ts("2023-12-31 23:00"), ts("2024-01-01 00:00")])
        store.write(make_frame(t, [1.0, 2.0]), make_manifest())
        names = sorted(p.name for p in series_dir(tmp_path).iterdir())
        assert names == ["2023.parquet", "2024.parquet", "manifest.json"]

    def test_only_touched_years_rewritten(self, store, tmp_path):
        t = pd.DatetimeIndex([ts("2023-06-01 00:00"), ts("2024-06-01 00:00")])
        store.write(make_frame(t, [1.0, 2.0]), make_manifest())
        old = (series_dir(tmp_path) / "2023.parquet").stat()
        store.write(make_frame([ts("2024-06-01 01:00")], [3.0]), make_manifest())
        new = (series_dir(tmp_path) / "2023.parquet").stat()
        assert (new.st_ino, new.st_mtime_ns, new.st_size) == (old.st_ino, old.st_mtime_ns, old.st_size)
        assert values(store.read(*SID)) == [1.0, 2.0, 3.0]

    def test_no_temp_files_left(self, store, tmp_path):
        store.write(make_frame(grid("2024-01-01", 2), [1.0, 2.0]), make_manifest())
        names = sorted(p.name for p in series_dir(tmp_path).iterdir())
        assert names == ["2024.parquet", "manifest.json"]

    def test_parquet_carries_manifest(self, store, tmp_path):
        m = make_manifest(raw=(raw_ref("a"),), steps=(Step("regularize", {"interval": "PT1H"}, 0),))
        store.write(make_frame(grid("2024-01-01", 2), [1.0, 2.0]), m)
        meta = pq.read_schema(series_dir(tmp_path) / "2024.parquet").metadata
        assert Manifest.from_json(meta[b"pointseries.manifest"].decode()) == m

    def test_manifest(self, store):
        m = make_manifest(raw=(raw_ref("a"),))
        store.write(make_frame(grid("2024-01-01", 2), [1.0, 2.0]), m)
        assert store.manifest(*SID) == m
        assert store.manifest("nope", "gelephu", "temp_2m") is None

    def test_manifest_replaced(self, store):
        store.write(make_frame(grid("2024-01-01", 2), [1.0, 2.0]), make_manifest(raw=(raw_ref("a"),)))
        m2 = make_manifest(raw=(raw_ref("b"),))
        store.write(make_frame(grid("2024-01-01 02:00", 1), [3.0]), m2)
        assert store.manifest(*SID) == m2

    def test_empty_frame_sets_manifest_only(self, store):
        f = make_frame(grid("2024-01-01", 2), [1.0, 2.0])
        store.write(f, make_manifest())
        m2 = make_manifest(raw=(raw_ref("z"),))
        store.write(f.iloc[0:0], m2)
        assert store.manifest(*SID) == m2
        assert values(store.read(*SID)) == [1.0, 2.0]

    def test_empty_frame_creates_series(self, store):
        f = make_frame(grid("2024-01-01", 1), [1.0]).iloc[0:0]
        store.write(f, make_manifest())
        assert store.series_ids() == [SID]
        assert len(store.read(*SID)) == 0

    def test_series_ids(self, store):
        store.write(make_frame(grid("2024-01-01", 1), [1.0], site="thimphu"), make_manifest(site="thimphu"))
        store.write(make_frame(grid("2024-01-01", 1), [1.0]), make_manifest())
        store.write(
            make_frame(grid("2024-01-01", 1), [1.0], variable="ghi", unit="W/m2"),
            make_manifest(variable="ghi", unit="W/m2"),
        )
        assert store.series_ids() == [("test", "gelephu", "ghi"), ("test", "gelephu", "temp_2m"), ("test", "thimphu", "temp_2m")]

    def test_series_ids_empty(self, store):
        assert store.series_ids() == []


class TestWriteErrors:
    def test_not_canonical(self, store):
        f = make_frame(grid("2024-01-01", 2), [1.0, 2.0]).drop(columns=["unit"])
        with pytest.raises(SchemaError):
            store.write(f, make_manifest())

    def test_two_series(self, store):
        t = grid("2024-01-01", 1)
        f = pd.concat([make_frame(t, [1.0]), make_frame(t, [1.0], site="thimphu")], ignore_index=True)
        with pytest.raises(ValueError):
            store.write(f, make_manifest())

    @pytest.mark.parametrize(
        "manifest_change",
        [{"site": "thimphu"}, {"variable": "ghi"}, {"dataset_id": "other"}, {"unit": "K"}],
    )
    def test_manifest_mismatch(self, store, manifest_change):
        f = make_frame(grid("2024-01-01", 2), [1.0, 2.0])
        with pytest.raises(ValueError):
            store.write(f, make_manifest(**manifest_change))
        assert store.series_ids() == []

    def test_two_units_in_frame(self, store):
        f = make_frame(grid("2024-01-01", 2), [1.0, 2.0])
        f.loc[1, "unit"] = "K"
        with pytest.raises(ValueError):
            store.write(f, make_manifest())


class TestCoverage:
    def test_merged_spans(self, store):
        t = pd.DatetimeIndex(
            [ts("2024-01-01 00:00"), ts("2024-01-01 01:00"), ts("2024-01-01 02:00"), ts("2024-01-01 05:00"), ts("2024-01-01 06:00")]
        )
        store.write(make_frame(t, [1.0, np.nan, 3.0, 4.0, 5.0]), make_manifest())
        assert store.coverage(*SID, H) == [
            (ts("2024-01-01 00:00"), ts("2024-01-01 03:00")),
            (ts("2024-01-01 05:00"), ts("2024-01-01 07:00")),
        ]

    def test_missing_rows_count_as_covered(self, store):
        store.write(make_frame(grid("2024-01-01", 3), [np.nan, np.nan, np.nan]), make_manifest())
        assert store.coverage(*SID, H) == [(ts("2024-01-01 00:00"), ts("2024-01-01 03:00"))]

    def test_coverage_of_missing_series(self, store):
        assert store.coverage("nope", "gelephu", "temp_2m", H) == []

    def test_missing_ranges(self, store):
        t = pd.DatetimeIndex([ts("2024-01-01 02:00"), ts("2024-01-01 03:00"), ts("2024-01-01 06:00")])
        store.write(make_frame(t, [1.0, 2.0, 3.0]), make_manifest())
        got = store.missing_ranges(*SID, ts("2024-01-01 00:00"), ts("2024-01-01 10:00"), H)
        assert got == [
            (ts("2024-01-01 00:00"), ts("2024-01-01 02:00")),
            (ts("2024-01-01 04:00"), ts("2024-01-01 06:00")),
            (ts("2024-01-01 07:00"), ts("2024-01-01 10:00")),
        ]

    def test_missing_ranges_fully_covered(self, store):
        store.write(make_frame(grid("2024-01-01", 24), range(24)), make_manifest())
        assert store.missing_ranges(*SID, ts("2024-01-01 03:00"), ts("2024-01-01 09:00"), H) == []

    def test_missing_ranges_clipped_to_request(self, store):
        store.write(make_frame(grid("2024-01-01 05:00", 3), [1.0, 2.0, 3.0]), make_manifest())
        got = store.missing_ranges(*SID, ts("2024-01-01 06:00"), ts("2024-01-01 12:00"), H)
        assert got == [(ts("2024-01-01 08:00"), ts("2024-01-01 12:00"))]

    def test_missing_ranges_of_missing_series(self, store):
        start, end = ts("2024-01-01"), ts("2024-02-01")
        assert store.missing_ranges("nope", "gelephu", "temp_2m", start, end, H) == [(start, end)]

    @pytest.mark.parametrize("start, end", [("2024-01-02", "2024-01-01"), ("2024-01-01", "2024-01-01")])
    def test_missing_ranges_bad_range(self, store, start, end):
        with pytest.raises(ValueError):
            store.missing_ranges(*SID, ts(start), ts(end), H)
