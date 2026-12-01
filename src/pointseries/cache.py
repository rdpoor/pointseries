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
  ``CacheConflict``. Putting the same bytes again is a no-op. The one way
  to clear a key is ``quarantine``, for bytes that turn out to be
  unusable, such as an error page served with status 200: it moves them
  aside, with the reason, so the next fetch asks the source again.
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
    quarantine/<source>/<key>-<when>.bin    bytes moved aside
    quarantine/<source>/<key>-<when>.json   their sidecar, plus why and when
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

_SOURCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def _write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to a temporary file beside ``path``, then rename it into place."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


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
    doc = {"source": source, "request": request, "vintage": vintage.isoformat() if vintage else None}
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    """Write-once store of response bytes under ``root/raw``.

    A source name becomes a directory, so it must start with a letter or
    digit and hold only letters, digits, ``_``, ``.`` and ``-``; any other
    name raises ``ValueError``.
    """

    def __init__(self, root: str | Path) -> None:
        """Use ``root`` as the cache directory, creating it if needed."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, source: str, key: str) -> tuple[Path, Path]:
        """Data and sidecar paths for a key."""
        if not isinstance(source, str) or not _SOURCE.match(source):
            raise ValueError(f"invalid source name {source!r} for the raw cache")
        base = self.root / "raw" / source / key[:2]
        return base / f"{key}.bin", base / f"{key}.json"

    def _load(self, data_path: Path, side_path: Path) -> RawRecord:
        """Read a sidecar into a record."""
        doc = json.loads(side_path.read_text(encoding="utf-8"))
        return RawRecord(
            key=doc["key"],
            source=doc["source"],
            request=doc["request"],
            vintage=date.fromisoformat(doc["vintage"]) if doc.get("vintage") else None,
            fetched_at=datetime.fromisoformat(doc["fetched_at"]),
            sha256=doc["sha256"],
            size=int(doc["size"]),
            path=data_path,
        )

    def has(self, source: str, request: Mapping[str, Any], vintage: date | None = None) -> bool:
        """True if both the bytes and their sidecar are present."""
        data_path, side_path = self._paths(source, request_key(source, request, vintage))
        return data_path.is_file() and side_path.is_file()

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
        if fetched_at is None:
            fetched_at = datetime.now(UTC)
        elif fetched_at.tzinfo is None:
            raise ValueError(f"fetched_at {fetched_at} has no time zone")
        fetched_at = fetched_at.astimezone(UTC)
        key = request_key(source, request, vintage)
        data_path, side_path = self._paths(source, key)
        digest = hashlib.sha256(data).hexdigest()
        if data_path.is_file() and side_path.is_file():
            existing = self._load(data_path, side_path)
            if existing.sha256 == digest:
                return existing
            raise CacheConflict(
                f"{source}: different bytes already cached under key {key} "
                f"(stored sha256 {existing.sha256[:12]}, new {digest[:12]})"
            )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(data_path, data)
        if hashlib.sha256(data_path.read_bytes()).hexdigest() != digest:
            data_path.unlink(missing_ok=True)
            raise CacheCorrupt(f"{source}: bytes written for key {key} do not match their hash")
        record = RawRecord(
            key=key,
            source=source,
            request=json.loads(json.dumps(dict(request))),
            vintage=vintage,
            fetched_at=fetched_at,
            sha256=digest,
            size=len(data),
            path=data_path,
        )
        sidecar = {
            "key": key,
            "source": source,
            "request": record.request,
            "vintage": vintage.isoformat() if vintage else None,
            "fetched_at": fetched_at.isoformat(),
            "sha256": digest,
            "size": len(data),
        }
        _write_atomic(side_path, json.dumps(sidecar, indent=2, ensure_ascii=False).encode("utf-8"))
        return record

    def get(self, source: str, request: Mapping[str, Any], vintage: date | None = None) -> bytes:
        """Return the stored bytes after checking them against their hash.

        Raises:
            CacheMiss: If nothing is stored for this request.
            CacheCorrupt: If the bytes no longer match the recorded SHA-256.
        """
        record = self.record(source, request, vintage)
        data = record.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record.sha256:
            raise CacheCorrupt(f"{source}: cached bytes at {record.path} no longer match their SHA-256")
        return data

    def record(self, source: str, request: Mapping[str, Any], vintage: date | None = None) -> RawRecord:
        """Return the sidecar record for this request.

        Raises:
            CacheMiss: If nothing is stored for this request.
        """
        key = request_key(source, request, vintage)
        data_path, side_path = self._paths(source, key)
        if not (data_path.is_file() and side_path.is_file()):
            raise CacheMiss(f"{source}: nothing cached for key {key}")
        return self._load(data_path, side_path)

    def quarantine(
        self,
        source: str,
        request: Mapping[str, Any],
        vintage: date | None = None,
        *,
        reason: str,
        at: datetime | None = None,
    ) -> Path:
        """Move a stored response out of the cache so the request is fetched again.

        For bytes that are unusable, such as a response that cannot be
        parsed. The bytes and their sidecar move to
        ``root/quarantine/<source>/``, named ``<key>-<when>`` where
        ``<when>`` is ``at`` in UTC as ``YYYYMMDDTHHMMSSffffffZ`` (with
        ``-2``, ``-3`` and so on added if that name is taken). The moved
        sidecar keeps every field and gains ``reason`` and
        ``quarantined_at``. The sidecar moves first, so the key reads as
        absent from that moment. Afterwards ``has`` is false, ``records``
        no longer lists the file, and ``put`` stores fresh bytes under the
        key.

        Args:
            reason: Why the bytes were moved, kept in the sidecar.
            at: When. Defaults to now. Must be timezone-aware.

        Returns:
            The new path of the bytes.

        Raises:
            CacheMiss: If nothing is stored for this request.
            ValueError: If ``at`` is naive.
        """
        if at is None:
            at = datetime.now(UTC)
        elif at.tzinfo is None:
            raise ValueError(f"at {at} has no time zone")
        at = at.astimezone(UTC)
        record = self.record(source, request, vintage)
        data_path, side_path = self._paths(source, record.key)
        folder = self.root / "quarantine" / source
        folder.mkdir(parents=True, exist_ok=True)
        base = f"{record.key}-{at.strftime('%Y%m%dT%H%M%S%fZ')}"
        name, n = base, 1
        while (folder / f"{name}.bin").exists() or (folder / f"{name}.json").exists():
            n += 1
            name = f"{base}-{n}"
        doc = json.loads(side_path.read_text(encoding="utf-8"))
        doc["reason"] = reason
        doc["quarantined_at"] = at.isoformat()
        _write_atomic(folder / f"{name}.json", json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8"))
        side_path.unlink()
        moved = folder / f"{name}.bin"
        os.replace(data_path, moved)
        return moved

    def records(self, source: str | None = None) -> Iterator[RawRecord]:
        """Yield every complete record, or only those for ``source``.

        Order is by source, then key. Data files without a sidecar are
        skipped.
        """
        raw = self.root / "raw"
        if not raw.is_dir():
            return
        sources = [source] if source is not None else sorted(p.name for p in raw.iterdir() if p.is_dir())
        for name in sources:
            base = raw / name
            if not base.is_dir():
                continue
            for data_path in sorted(base.glob("*/*.bin"), key=lambda p: p.stem):
                side_path = data_path.with_suffix(".json")
                if side_path.is_file():
                    yield self._load(data_path, side_path)
