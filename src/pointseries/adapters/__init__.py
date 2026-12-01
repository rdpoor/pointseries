"""Adapters for data sources, and a registry to create them by name.

Built-in adapters are known by name from the start and imported only when
first created:

* ``open_meteo_archive``: hourly ERA5-based reanalysis at any point, from
  Open-Meteo's historical weather API.

``FileAdapter`` (in ``pointseries.adapters.files``) is not registered: each
file it reads is its own dataset, created with its own name and settings.
"""

from __future__ import annotations

from typing import Any

from pointseries.adapters.base import Adapter, AdapterError, FetchRequest


def register(adapter_class: type[Adapter]) -> type[Adapter]:
    """Register an adapter class under its ``name``. Usable as a decorator.

    Returns the class unchanged.

    Raises:
        ValueError: If another class is already registered under the name,
            built-in names included. Registering the same class twice does
            nothing.
    """
    raise NotImplementedError


def create(name: str, **config: Any) -> Adapter:
    """Create the adapter registered as ``name``, passing ``config`` to it.

    Raises:
        AdapterError: If no adapter has this name. The message lists the
            registered names.
    """
    raise NotImplementedError


def available() -> list[str]:
    """Return registered adapter names, sorted."""
    raise NotImplementedError


__all__ = ["Adapter", "AdapterError", "FetchRequest", "available", "create", "register"]
