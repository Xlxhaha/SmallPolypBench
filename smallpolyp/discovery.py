"""Automatic discovery of built-in and user-provided components."""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Iterable


BUILTIN_PACKAGES = (
    "smallpolyp.data",
    "smallpolyp.models",
    "smallpolyp.losses",
    "smallpolyp.algorithms",
)

_DISCOVERED: set[str] = set()


def import_submodules(package_name: str) -> None:
    """Import every module in a package so decorators can register components."""
    if package_name in _DISCOVERED:
        return

    package = importlib.import_module(package_name)
    package_path = getattr(package, "__path__", None)
    if package_path is not None:
        prefix = f"{package.__name__}."
        for module in pkgutil.walk_packages(package_path, prefix):
            importlib.import_module(module.name)

    _DISCOVERED.add(package_name)


def discover_components(plugin_modules: Iterable[str] | None = None) -> None:
    """Load built-ins and optional external plugin modules from configuration."""
    for package_name in BUILTIN_PACKAGES:
        import_submodules(package_name)

    for module_name in plugin_modules or ():
        importlib.import_module(module_name)
