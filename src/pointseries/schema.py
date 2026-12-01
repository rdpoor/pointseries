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

import numpy as np
import pandas as pd

from pointseries.timeconv import TIME_UNIT

_STRING_COLUMNS = ("site", "variable", "unit", "quality", "dataset_id")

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
        return _ORDER.index(self)


def worst(qualities: Iterable[Quality | str]) -> Quality:
    """Return the worst quality in ``qualities``.

    Accepts ``Quality`` members or their string values.

    Raises:
        ValueError: If ``qualities`` is empty or holds an unknown value.
    """
    found = [Quality(q) for q in qualities]
    if not found:
        raise ValueError("worst() needs at least one quality")
    return max(found, key=lambda q: q.severity)


def empty_frame() -> pd.DataFrame:
    """Return a canonical table with no rows and the right column types."""
    return pd.DataFrame(
        {
            "time_utc": pd.DatetimeIndex([], tz="UTC").as_unit(TIME_UNIT),
            "site": pd.Series([], dtype="str"),
            "variable": pd.Series([], dtype="str"),
            "value": pd.Series([], dtype="float64"),
            "unit": pd.Series([], dtype="str"),
            "quality": pd.Series([], dtype="str"),
            "dataset_id": pd.Series([], dtype="str"),
        }
    )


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
    if tuple(frame.columns) != CANONICAL_COLUMNS:
        raise SchemaError(
            f"columns must be exactly {list(CANONICAL_COLUMNS)} in that order; got {list(frame.columns)}"
        )
    time_dtype = frame["time_utc"].dtype
    if not isinstance(time_dtype, pd.DatetimeTZDtype) or str(time_dtype.tz) != "UTC":
        raise SchemaError(f"time_utc must be timezone-aware UTC; got dtype {time_dtype}")
    if frame["value"].dtype != np.float64:
        raise SchemaError(f"value must be float64; got dtype {frame['value'].dtype}")
    known = {q.value for q in Quality}
    bad = ~frame["quality"].astype(object).isin(known)
    if bad.any():
        raise SchemaError(f"unknown quality values {sorted(set(frame.loc[bad, 'quality']))}:\n{_show(frame, bad)}")
    is_nan = frame["value"].isna()
    is_missing = frame["quality"] == Quality.MISSING.value
    bad = is_missing & ~is_nan
    if bad.any():
        raise SchemaError(f"rows marked missing must have NaN values:\n{_show(frame, bad)}")
    bad = is_nan & ~is_missing
    if bad.any():
        raise SchemaError(f"NaN values must be marked missing:\n{_show(frame, bad)}")
    bad = frame.duplicated(list(KEY_COLUMNS), keep=False)
    if bad.any():
        raise SchemaError(f"duplicate keys {list(KEY_COLUMNS)}:\n{_show(frame, bad)}")


def _show(frame: pd.DataFrame, mask: pd.Series) -> str:
    """Up to five rows of ``frame`` where ``mask`` holds, as text."""
    return frame.loc[mask].head(5).to_string()


_ORDER: tuple[Quality, ...] = tuple(Quality)
