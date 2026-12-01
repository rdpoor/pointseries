"""Adapters for data sources, and a registry to create them by name.

Built-in adapters are known by name from the start and imported only when
first created:

* ``open_meteo_archive``: hourly ERA5-based reanalysis at any point, from
  Open-Meteo's historical weather API.

``FileAdapter`` (in ``pointseries.adapters.files``) is not registered: each
file it reads is its own dataset, created with its own name and settings.
"""

from __future__ import annotations

import importlib
from typing import Any

from pointseries.adapters.base import Adapter, AdapterError, FetchRequest

_BUILTINS: dict[str, tuple[str, str]] = {
    "open_meteo_archive": ("pointseries.adapters.open_meteo", "OpenMeteoArchive"),
}
_registry: dict[str, type[Adapter]] = {}


def _load_builtin(name: str) -> type[Adapter]:
    """Import a built-in adapter and record it under its name."""
    module, attr = _BUILTINS[name]
    cls = getattr(importlib.import_module(module), attr)
    _registry.setdefault(name, cls)
    return _registry[name]


def register(adapter_class: type[Adapter]) -> type[Adapter]:
    """Register an adapter class under its ``name``. Usable as a decorator.

    Returns the class unchanged.

    Raises:
        ValueError: If another class is already registered under the name,
            built-in names included. Registering the same class twice does
            nothing.
    """
    name = adapter_class.name
    existing = _registry.get(name)
    if existing is None and name in _BUILTINS:
        module, attr = _BUILTINS[name]
        if adapter_class.__module__ == module and adapter_class.__qualname__ == attr:
            existing = _registry.setdefault(name, adapter_class)
        else:
            existing = _load_builtin(name)
    if existing is None:
        _registry[name] = adapter_class
    elif existing is not adapter_class:
        raise ValueError(f"adapter name {name!r} is already registered to {existing.__module__}.{existing.__qualname__}")
    return adapter_class


def create(name: str, **config: Any) -> Adapter:
    """Create the adapter registered as ``name``, passing ``config`` to it.

    Raises:
        AdapterError: If no adapter has this name. The message lists the
            registered names.
    """
    cls = _registry.get(name)
    if cls is None and name in _BUILTINS:
        cls = _load_builtin(name)
    if cls is None:
        raise AdapterError(f"no adapter named {name!r}; registered adapters: {available()}")
    return cls(**config)


def available() -> list[str]:
    """Return registered adapter names, sorted."""
    return sorted(set(_registry) | set(_BUILTINS))


__all__ = ["Adapter", "AdapterError", "FetchRequest", "available", "create", "register"]
