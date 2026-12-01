from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_citation_file_matches_the_package():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert cff["cff-version"] == "1.2.0"
    assert cff["type"] == "software"
    assert cff["title"].startswith("pointseries")
    assert cff["version"] == project["version"]
    assert cff["authors"] and all("family-names" in a for a in cff["authors"])
    assert cff["repository-code"].startswith("https://github.com/")


def test_mit_licence_everywhere():
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert licence.startswith("MIT License\n")
    assert "Copyright (c) 2026 Robert D. Poor" in licence
    assert "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND" in licence
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["license"] == "MIT"


def test_doi_in_citation_and_readme():
    concept, v010 = "10.5281/zenodo.24721718", "10.5281/zenodo.24721719"
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["doi"] == concept
    ids = {i["value"]: i for i in cff["identifiers"]}
    assert ids[concept]["type"] == ids[v010]["type"] == "doi"
    assert "all versions" in ids[concept]["description"]
    assert "0.1.0" in ids[v010]["description"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    badge = f"[![DOI](https://zenodo.org/badge/DOI/{concept}.svg)](https://doi.org/{concept})"
    assert readme.splitlines()[2] == badge
    assert readme.count(f"https://doi.org/{concept}") >= 2
    assert f"https://doi.org/{v010}" in readme


def test_author_name_everywhere():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["authors"] == [
        {"family-names": "Poor", "given-names": "Robert D.", "orcid": "https://orcid.org/0009-0007-6434-8750"}
    ]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["authors"] == [{"name": "Robert D. Poor"}]


def test_orcid_check_digit():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    digits = cff["authors"][0]["orcid"].removeprefix("https://orcid.org/").replace("-", "")
    total = 0
    for d in digits[:-1]:
        total = (total + int(d)) * 2
    check = (12 - total % 11) % 11
    assert digits[-1] == ("X" if check == 10 else str(check))
