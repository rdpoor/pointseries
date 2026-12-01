from __future__ import annotations

import json
import re
import warnings
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version

import pandas as pd
import pytest

from pointseries.provenance import (
    Licence,
    LicenceWarning,
    Manifest,
    RawRef,
    Step,
    attributions,
    check_licences,
    citations,
    derive,
    framework_revision,
    provenance_table,
)
from tests.helpers import NC_LICENCE, OPEN_LICENCE, make_manifest, raw_ref, utc


def full_manifest() -> Manifest:
    return make_manifest(
        raw=(
            raw_ref("a", "2024-01-01T00:00:00"),
            RawRef("b" * 64, "c" * 64, {"lat": 1.5, "vars": ["x", "y"]}, utc("2024-02-01T00:00:00"), date(2024, 2, 1)),
        ),
        steps=(Step("regularize", {"interval": "PT1H"}, 3), Step("check_range", {"low": -90.0, "high": 60.0}, 1, "note")),
        parents=("d" * 64,),
        synthetic=True,
        pointseries_version="0.1.0",
        created_at=utc("2026-12-01T10:00:00"),
    )


class TestManifest:
    def test_defaults(self):
        m = make_manifest()
        assert m.synthetic is False
        assert m.raw == () and m.steps == () and m.parents == ()
        assert m.created_at is None

    def test_digest_shape_and_stability(self):
        m = full_manifest()
        assert re.fullmatch(r"[0-9a-f]{64}", m.digest())
        assert m.digest() == full_manifest().digest()

    def test_digest_ignores_created_at(self):
        m = full_manifest()
        assert replace(m, created_at=utc("2030-01-01T00:00:00")).digest() == m.digest()
        assert replace(m, created_at=None).digest() == m.digest()

    def test_digest_sees_content(self):
        m = full_manifest()
        assert replace(m, unit="K").digest() != m.digest()
        assert m.with_step(Step("x")).digest() != m.digest()
        assert replace(m, licence=NC_LICENCE).digest() != m.digest()

    def test_json_round_trip(self):
        m = full_manifest()
        text = m.to_json()
        json.loads(text)
        assert Manifest.from_json(text) == m

    def test_json_round_trip_minimal(self):
        m = make_manifest()
        assert Manifest.from_json(m.to_json()) == m

    def test_json_datetimes_are_utc_iso(self):
        bhutan = timezone(timedelta(hours=6))
        m = make_manifest(created_at=datetime(2026, 12, 1, 16, 0, tzinfo=bhutan))
        doc = json.loads(m.to_json())
        assert datetime.fromisoformat(doc["created_at"]) == utc("2026-12-01T10:00:00")
        assert datetime.fromisoformat(doc["created_at"]).utcoffset() == timedelta(0)

    @pytest.mark.parametrize("text", ["not json", "[]", '{"dataset_id": "x"}', "{}"])
    def test_from_json_rejects(self, text):
        with pytest.raises(ValueError):
            Manifest.from_json(text)

    def test_with_step(self):
        m = make_manifest(steps=(Step("a"),))
        out = m.with_step(Step("b", {"k": 1}, 2))
        assert out.steps == (Step("a"), Step("b", {"k": 1}, 2))
        assert m.steps == (Step("a"),)

    def test_merge_raw(self):
        a = raw_ref("a", "2024-03-01T00:00:00")
        b = raw_ref("b", "2024-01-01T00:00:00")
        c = raw_ref("c", "2024-02-01T00:00:00")
        mine = make_manifest(raw=(a, b), steps=(Step("mine"),), adapter_version="2")
        theirs = make_manifest(raw=(b, c), steps=(Step("theirs"),), adapter_version="1")
        out = mine.merge_raw(theirs)
        assert out.raw == (b, c, a)
        assert out.steps == (Step("mine"),)
        assert out.adapter_version == "2"

    @pytest.mark.parametrize(
        "change",
        [{"dataset_id": "other"}, {"site": "thimphu"}, {"variable": "ghi"}, {"adapter": "other"}, {"unit": "K"}],
    )
    def test_merge_raw_rejects_other_series(self, change):
        with pytest.raises(ValueError):
            make_manifest().merge_raw(make_manifest(**change))


class TestDerive:
    def test_basics(self):
        p1 = make_manifest(variable="dni", unit="W/m2")
        p2 = make_manifest(variable="dhi", unit="W/m2")
        s = Step("poa", {"tilt": 25})
        m = derive([p1, p2], dataset_id="derived_poa", site="gelephu", variable="poa", unit="W/m2", step=s)
        assert m.adapter == "derived"
        assert m.parents == (p1.digest(), p2.digest())
        assert m.steps == (s,)
        assert (m.dataset_id, m.site, m.variable, m.unit) == ("derived_poa", "gelephu", "poa", "W/m2")
        assert m.synthetic is False
        assert m.licence == OPEN_LICENCE

    def test_synthetic_spreads(self):
        m = derive(
            [make_manifest(), make_manifest(synthetic=True)],
            dataset_id="d", site="gelephu", variable="v", unit="degC", step=Step("s"),
        )
        assert m.synthetic is True

    def test_most_restrictive_licence(self):
        third = Licence("CC BY 4.0", "https://example.org/x", "Data by Third", True)
        m = derive(
            [make_manifest(licence=OPEN_LICENCE), make_manifest(licence=NC_LICENCE), make_manifest(licence=third)],
            dataset_id="d", site="gelephu", variable="v", unit="degC", step=Step("s"),
        )
        assert m.licence.commercial_use is False
        assert m.licence.name == "CC BY 4.0; CC BY-NC 4.0"
        assert m.licence.attribution == "Data by Example; Data by Other; Data by Third"

    def test_citations_combined(self):
        a = replace(OPEN_LICENCE, citation="Ref A\nRef B")
        b = replace(NC_LICENCE, citation="Ref B\n\nRef C ")
        m = derive([make_manifest(licence=a), make_manifest(licence=b)],
                   dataset_id="d", site="gelephu", variable="v", unit="degC", step=Step("s"))
        assert m.licence.citation == "Ref A\nRef B\nRef C"

    def test_empty_parents(self):
        with pytest.raises(ValueError):
            derive([], dataset_id="d", site="gelephu", variable="v", unit="degC", step=Step("s"))


class TestLicences:
    def test_commercial_warns_per_manifest(self):
        ms = [
            make_manifest(licence=NC_LICENCE),
            make_manifest(licence=OPEN_LICENCE, variable="ghi"),
            make_manifest(licence=NC_LICENCE, site="thimphu", variable="dni"),
        ]
        with pytest.warns(LicenceWarning) as record:
            texts = check_licences(ms, commercial=True)
        assert len(record) == 2 and len(texts) == 2
        assert [str(w.message) for w in record] == texts
        assert all(t for t in texts)
        first, second = texts
        for part in ("test", "gelephu", "temp_2m", "CC BY-NC 4.0"):
            assert part in first
        for part in ("thimphu", "dni"):
            assert part in second

    def test_non_commercial_run_is_silent(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert check_licences([make_manifest(licence=NC_LICENCE)], commercial=False) == []

    def test_all_commercial_is_silent(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert check_licences([make_manifest()], commercial=True) == []

    def test_warning_class(self):
        assert issubclass(LicenceWarning, UserWarning)

    def test_citation_defaults_to_empty(self):
        assert Licence("x", "https://example.org", "y", True).citation == ""

    def test_citation_survives_json(self):
        lic = replace(OPEN_LICENCE, citation="Ref A (2023). https://doi.org/10.1/x\nRef B")
        m = make_manifest(licence=lic)
        assert Manifest.from_json(m.to_json()).licence.citation == lic.citation

    def test_manifest_without_citation_reads(self):
        doc = json.loads(make_manifest().to_json())
        del doc["licence"]["citation"]
        assert Manifest.from_json(json.dumps(doc)).licence.citation == ""

    def test_citations(self):
        a = replace(OPEN_LICENCE, citation="Ref A\n  Ref B  \n")
        b = replace(NC_LICENCE, citation="Ref B\n\nRef C")
        ms = [make_manifest(licence=a), make_manifest(), make_manifest(licence=b)]
        assert citations(ms) == ["Ref A", "Ref B", "Ref C"]
        assert citations([make_manifest()]) == []

    def test_attributions(self):
        ms = [make_manifest(licence=NC_LICENCE), make_manifest(), make_manifest(licence=NC_LICENCE)]
        assert attributions(ms) == ["Data by Other", "Data by Example"]
        assert attributions([]) == []


class TestProvenanceTable:
    COLUMNS = [
        "dataset_id", "site", "variable", "unit", "adapter", "adapter_version", "licence", "commercial_use",
        "attribution", "synthetic", "raw_files", "first_fetched", "last_fetched", "steps", "digest",
    ]

    def test_columns_and_rows(self):
        m1 = full_manifest()
        m2 = make_manifest(variable="ghi", unit="W/m2", licence=NC_LICENCE)
        table = provenance_table([m1, m2])
        assert list(table.columns) == self.COLUMNS
        assert len(table) == 2
        r1, r2 = table.iloc[0], table.iloc[1]
        assert r1["variable"] == "temp_2m" and r2["variable"] == "ghi"
        assert r1["licence"] == "CC BY 4.0" and bool(r1["commercial_use"]) is True
        assert r2["attribution"] == "Data by Other" and bool(r2["commercial_use"]) is False
        assert bool(r1["synthetic"]) is True
        assert r1["raw_files"] == 2 and r2["raw_files"] == 0
        assert r1["first_fetched"] == pd.Timestamp("2024-01-01", tz="UTC")
        assert r1["last_fetched"] == pd.Timestamp("2024-02-01", tz="UTC")
        assert pd.isna(r2["first_fetched"]) and pd.isna(r2["last_fetched"])
        assert r1["steps"] == "regularize > check_range"
        assert r2["steps"] == ""
        assert r1["digest"] == m1.digest()[:12]

    def test_empty(self):
        table = provenance_table([])
        assert list(table.columns) == self.COLUMNS and len(table) == 0


class TestFrameworkRevision:
    def test_format(self):
        rev = framework_revision()
        assert rev.split("+")[0] == version("pointseries")
        assert re.fullmatch(r"\d+\.\d+\.\d+(\+g[0-9a-f]{7})?", rev)
