from __future__ import annotations

import pytest

from pointseries import adapters
from pointseries.adapters import AdapterError, available, create, register
from pointseries.adapters.open_meteo import OpenMeteoArchive
from tests.adapters.dummy import DummyAdapter


def make_class(name: str):
    return type(f"Adapter_{name}", (DummyAdapter,), {"name": name})


def test_builtins_are_available():
    assert "open_meteo_archive" in available()
    assert available() == sorted(available())


def test_create_builtin():
    assert isinstance(create("open_meteo_archive"), OpenMeteoArchive)


def test_register_returns_class_and_creates():
    cls = make_class("registry_test_a")
    assert register(cls) is cls
    assert "registry_test_a" in available()
    assert isinstance(create("registry_test_a"), cls)


def test_register_as_decorator():
    @register
    class Decorated(DummyAdapter):
        name = "registry_test_b"

    assert isinstance(create("registry_test_b"), Decorated)


def test_same_class_twice_is_noop():
    cls = make_class("registry_test_c")
    register(cls)
    register(cls)
    assert available().count("registry_test_c") == 1


def test_other_class_same_name():
    register(make_class("registry_test_d"))
    with pytest.raises(ValueError):
        register(make_class("registry_test_d"))


def test_builtin_name_is_taken():
    with pytest.raises(ValueError):
        register(make_class("open_meteo_archive"))


def test_create_passes_config():
    class Configurable(DummyAdapter):
        name = "registry_test_e"

        def __init__(self, scale: float = 1.0) -> None:
            self.scale = scale

    register(Configurable)
    assert create("registry_test_e", scale=2.5).scale == 2.5


def test_unknown_name_lists_registered():
    with pytest.raises(AdapterError) as info:
        create("no_such_adapter")
    assert "open_meteo_archive" in str(info.value)


def test_exports():
    assert {"Adapter", "AdapterError", "FetchRequest", "available", "create", "register"} <= set(adapters.__all__)
