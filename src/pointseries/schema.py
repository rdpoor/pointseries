"""The canonical long table and its quality flags.

Every series, whatever its source, ends up in one shape: one row per time
step, per site, per variable, per dataset.

==============  ===========================  ================================
Column          Type                         Meaning
==============  ===========================  ================================
``time_utc``    datetime64, UTC              Interval start, or the instant
                                             for instantaneous variables
``site``        string                       Site name
``variable``    string                       Canonical variable name
``value``       float64                      Value in ``unit``; NaN if absent
``unit``        string                       Canonical unit of the variable
``quality``     string, a ``Quality`` value  What happened to this value
``dataset_id``  string                       Adapter name that produced it
==============  ===========================  ================================

Rows are unique on ``(dataset_id, site, variable, time_utc)``.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

import pandas as pd

CANONICAL_COLUMNS: tuple[str, ...] = (
    "time_utc",
    "site",
    "variable",
    "value",
    "unit",
    "quality",
    "dataset_id",
)
"""Column names of the canonical table, in order."""

KEY_COLUMNS: tuple[str, ...] = ("dataset_id", "site", "variable", "time_utc")
"""Columns that together identify a row."""


class SchemaError(ValueError):
    """Raised when a frame does not match the canonical table."""


class Quality(StrEnum):
    """What happened to a value, from best to worst.

    The order matters: when values combine (in resampling, say), the result
    carries the worst quality among its inputs.

    * ``OK``: as the source gave it, after unit and time conversion.
    * ``SUSPECT_RANGE``: outside the variable's physical range. Kept.
    * ``SUSPECT_STEP``: jumped more than the variable's believable change
      from the previous value. Kept.
    * ``FILLED``: interpolated across a short gap.
    * ``CLIMATOLOGY``: filled from the average of other years.
    * ``MISSING``: no value; ``value`` is NaN.
    """

    OK = "ok"
    SUSPECT_RANGE = "suspect_range"
    SUSPECT_STEP = "suspect_step"
    FILLED = "filled"
    CLIMATOLOGY = "climatology"
    MISSING = "missing"

    @property
    def severity(self) -> int:
        """Position in the best-to-worst order: 0 for ``OK``, 5 for ``MISSING``."""
        raise NotImplementedError


def worst(qualities: Iterable[Quality | str]) -> Quality:
    """Return the worst quality in ``qualities``.

    Accepts ``Quality`` members or their string values.

    Raises:
        ValueError: If ``qualities`` is empty or holds an unknown value.
    """
    raise NotImplementedError


def empty_frame() -> pd.DataFrame:
    """Return a canonical table with no rows and the right column types."""
    raise NotImplementedError


def validate(frame: pd.DataFrame) -> None:
    """Check that ``frame`` is a canonical table; return nothing if it is.

    Checks, in order: the column names match ``CANONICAL_COLUMNS`` exactly,
    in the same order (extra columns are an error too); ``time_utc`` is timezone-aware UTC;
    ``value`` is float64; every ``quality`` is a ``Quality`` value; rows
    with ``quality == "missing"`` have NaN values and NaN values carry
    ``"missing"``; and no two rows share the key columns.

    Raises:
        SchemaError: At the first failed check. The message names the check
            and shows up to five offending rows.
    """
    raise NotImplementedError
