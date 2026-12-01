from __future__ import annotations

import pytest

from pointseries.sites import Site, SiteError, SiteRegistry
from tests.helpers import GELEPHU, THIMPHU


class TestSite:
    def test_defaults(self):
        site = Site("paro", 27.4, 89.4)
        assert site.elevation_m is None
        assert site.timezone == "UTC"
        assert site.tags == ()

    @pytest.mark.parametrize("name", ["gelephu", "site_2", "a-b", "x"])
    def test_good_names(self, name):
        assert Site(name, 0.0, 0.0).name == name

    @pytest.mark.parametrize("name", ["Gelephu", "2site", "_site", "-site", "gel ephu", "gelephu!", ""])
    def test_bad_names(self, name):
        with pytest.raises(SiteError):
            Site(name, 0.0, 0.0)

    @pytest.mark.parametrize("lat, lon", [(90.0, 0.0), (-90.0, 0.0), (0.0, 180.0), (0.0, -180.0)])
    def test_coordinate_limits_are_inclusive(self, lat, lon):
        Site("edge", lat, lon)

    @pytest.mark.parametrize("lat, lon", [(90.01, 0.0), (-90.01, 0.0), (0.0, 180.01), (0.0, -180.01)])
    def test_coordinates_out_of_range(self, lat, lon):
        with pytest.raises(SiteError):
            Site("edge", lat, lon)

    def test_known_timezone(self):
        assert Site("thimphu", 27.47, 89.64, timezone="Asia/Thimphu").timezone == "Asia/Thimphu"

    def test_unknown_timezone(self):
        with pytest.raises(SiteError):
            Site("thimphu", 27.47, 89.64, timezone="Asia/Atlantis")

    def test_frozen(self):
        with pytest.raises(AttributeError):
            GELEPHU.latitude = 0.0  # type: ignore[misc]

    def test_site_error_is_value_error(self):
        assert issubclass(SiteError, ValueError)


class TestSiteRegistry:
    def test_order_and_lookup(self):
        reg = SiteRegistry([THIMPHU, GELEPHU])
        assert reg.names() == ["thimphu", "gelephu"]
        assert list(reg) == [THIMPHU, GELEPHU]
        assert len(reg) == 2
        assert reg.get("gelephu") is GELEPHU
        assert "gelephu" in reg
        assert "paro" not in reg

    def test_duplicate_names(self):
        with pytest.raises(SiteError):
            SiteRegistry([GELEPHU, Site("gelephu", 0.0, 0.0)])

    def test_unknown_name_lists_known(self):
        reg = SiteRegistry([THIMPHU, GELEPHU])
        with pytest.raises(SiteError) as info:
            reg.get("paro")
        assert "thimphu" in str(info.value) and "gelephu" in str(info.value)

    def test_with_tag(self):
        reg = SiteRegistry([THIMPHU, GELEPHU])
        assert reg.with_tag("bhutan") == [THIMPHU, GELEPHU]
        assert reg.with_tag("lowland") == [GELEPHU]
        assert reg.with_tag("nowhere") == []

    def test_empty(self):
        reg = SiteRegistry([])
        assert len(reg) == 0 and reg.names() == []

    def test_from_dicts(self):
        reg = SiteRegistry.from_dicts(
            [
                {"name": "gelephu", "latitude": 26.87, "longitude": 90.49, "elevation_m": 230,
                 "timezone": "Asia/Thimphu", "tags": ["bhutan", "lowland"]},
                {"name": "thimphu", "latitude": 27.47, "longitude": 89.64},
            ]
        )
        assert reg.names() == ["gelephu", "thimphu"]
        site = reg.get("gelephu")
        assert site.tags == ("bhutan", "lowland")
        assert isinstance(site.tags, tuple)
        assert site.elevation_m == 230
        assert reg.get("thimphu").timezone == "UTC"

    def test_from_dicts_unknown_key(self):
        with pytest.raises(SiteError):
            SiteRegistry.from_dicts([{"name": "gelephu", "latitdue": 26.87, "longitude": 90.49}])

    def test_from_dicts_invalid_site(self):
        with pytest.raises(SiteError):
            SiteRegistry.from_dicts([{"name": "gelephu", "latitude": 126.87, "longitude": 90.49}])

    def test_from_yaml(self, tmp_path):
        path = tmp_path / "sites.yaml"
        path.write_text(
            "- name: gelephu\n"
            "  latitude: 26.87\n"
            "  longitude: 90.49\n"
            "  elevation_m: 230\n"
            "  timezone: Asia/Thimphu\n"
            "  tags: [bhutan, lowland]\n"
            "- name: thimphu\n"
            "  latitude: 27.47\n"
            "  longitude: 89.64\n"
            "  timezone: Asia/Thimphu\n"
        )
        reg = SiteRegistry.from_yaml(path)
        assert reg.names() == ["gelephu", "thimphu"]
        assert reg.get("gelephu") == GELEPHU
        assert SiteRegistry.from_yaml(str(path)).names() == reg.names()

    @pytest.mark.parametrize("text", ["name: gelephu\n", "- just a string\n", "42\n"])
    def test_from_yaml_not_a_list_of_mappings(self, tmp_path, text):
        path = tmp_path / "sites.yaml"
        path.write_text(text)
        with pytest.raises(SiteError):
            SiteRegistry.from_yaml(path)

    def test_from_yaml_invalid_entry(self, tmp_path):
        path = tmp_path / "sites.yaml"
        path.write_text("- name: Gelephu\n  latitude: 26.87\n  longitude: 90.49\n")
        with pytest.raises(SiteError):
            SiteRegistry.from_yaml(path)
