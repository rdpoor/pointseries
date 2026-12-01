"""pointseries: fetch, clean, cache and normalize point time series, with provenance.

The names most projects need are importable from here. See ``README.md``
for a tour, and each module's docstring for the rules it follows.
"""

from pointseries.api import FetchReport, Handoff, PointSeries
from pointseries.provenance import Licence, LicenceWarning, Manifest, provenance_table
from pointseries.schema import Quality
from pointseries.sites import Site, SiteRegistry
from pointseries.timeconv import Label, TimeConvention
from pointseries.variables import Kind, Variable

__all__ = [
    "FetchReport",
    "Handoff",
    "Kind",
    "Label",
    "Licence",
    "LicenceWarning",
    "Manifest",
    "PointSeries",
    "Quality",
    "Site",
    "SiteRegistry",
    "TimeConvention",
    "Variable",
    "provenance_table",
]
