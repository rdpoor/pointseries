"""The raw layer: response bytes, stored exactly as received, never overwritten.

Keeping the raw bytes means a parser bug is fixed by parsing again, not by
downloading again, and any number downstream traces back to a file whose
SHA-256 is on record.

Rules:

* **Keyed by the request, not the date.** The key is a SHA-256 of the
  source name and the request (``request_key``), so fetching 2019 again
  next year finds the same file. Recent data that sources still revise is
  the exception: the adapter passes a ``vintage`` (the fetch date) for
  those requests, which gives each revision its own key.
* **Write-once.** Putting different bytes under an existing key raises
  ``CacheConflict``. Putting the same bytes again is a no-op.
* **Atomic.** Bytes go to a temporary file in the same directory, are
  checked against their hash, then renamed into place. The sidecar JSON is
  written the same way, after the data. A data file without a sidecar
  counts as absent, so a crash between the two steps costs one re-fetch,
  never a half-written file served as good.
* **No secrets.** Requests are described by the adapter without API keys,
  so keys never reach a file name or a sidecar.

Layout under ``root``::

    raw/<source>/<key[:2]>/<key>.bin    the bytes
    raw/<source>/<key[:2]>/<key>.json   the sidecar: a RawRecord
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any


class CacheError(RuntimeError):
    """Base class for raw-cache errors."""


class CacheMiss(CacheError, KeyError):
    """Raised when asking for bytes that are not cached."""


class CacheConflict(CacheError):
    """Raised when different bytes are put under an existing key."""


class CacheCorrupt(CacheError):
    """Raised when stored bytes no longer match their recorded SHA-256."""


def request_key(source: str, request: Mapping[str, Any], vintage: date | None = None) -> str:
    """Return the cache key for a request, as 64 lowercase hex characters.

    The key is the SHA-256 of a canonical JSON encoding of
    ``{"source": source, "request": request, "vintage": vintage}``: keys
    sorted at every level, no whitespace, ``vintage`` as ``"YYYY-MM-DD"`` or
    ``null``. The same inputs give the same key whatever the dict order.

    Raises:
        TypeError: If ``request`` holds a value JSON cannot represent
            (strings, numbers, booleans, ``None``, lists and dicts only).
    """
    raise NotImplementedError


@dataclass(frozen=True)
class RawRecord:
    """What the sidecar says about one cached response.

    Attributes:
        key: The cache key.
        source: Adapter name.
        request: The request description the key was made from.
        vintage: Fetch date for provisional data, else ``None``.
        fetched_at: When the bytes arrived, timezone-aware UTC.
        sha256: Hex digest of the bytes.
        size: Length of the bytes.
        path: Where the bytes live.
    """

    key: str
    source: str
    request: dict[str, Any]
    vintage: date | None
    fetched_at: datetime
    sha256: str
    size: int
    path: Path


class RawCache:
    """Write-once store of response bytes under ``root/raw``."""

    def __init__(self, root: str | Path) -> None:
        """Use ``root`` as the cache directory, creating it if needed."""
        raise NotImplementedError

    def has(self, source: str, request: Mapping[str, Any], vintage: date | None = None) -> bool:
        """True if both the bytes and their sidecar are present."""
        raise NotImplementedError

    def put(
        self,
        source: str,
        request: Mapping[str, Any],
        data: bytes,
        *,
        vintage: date | None = None,
        fetched_at: datetime | None = None,
    ) -> RawRecord:
        """Store ``data`` for this request and return its record.

        Args:
            fetched_at: When the bytes arrived. Defaults to now. Must be
                timezone-aware; stored in UTC.

        Returns:
            The new record, or the existing one unchanged (original
            ``fetched_at`` included) if identical bytes were already stored.

        Raises:
            CacheConflict: If different bytes are already stored under the
                key.
            ValueError: If ``fetched_at`` is naive.
        """
        raise NotImplementedError

    def get(self, source: str, request: Mapping[str, Any], vintage: date | None = None) -> bytes:
        """Return the stored bytes after checking them against their hash.

        Raises:
            CacheMiss: If nothing is stored for this request.
            CacheCorrupt: If the bytes no longer match the recorded SHA-256.
        """
        raise NotImplementedError

    def record(self, source: str, request: Mapping[str, Any], vintage: date | None = None) -> RawRecord:
        """Return the sidecar record for this request.

        Raises:
            CacheMiss: If nothing is stored for this request.
        """
        raise NotImplementedError

    def records(self, source: str | None = None) -> Iterator[RawRecord]:
        """Yield every complete record, or only those for ``source``.

        Order is by source, then key. Data files without a sidecar are
        skipped.
        """
        raise NotImplementedError
