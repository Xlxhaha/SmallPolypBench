"""YAML configuration loading and command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    if not isinstance(config, dict):
        raise TypeError("The root YAML value must be a mapping.")
    return config


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply dotted overrides such as ``trainer.epochs=10``."""
    updated = copy.deepcopy(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override '{override}'. Expected key=value.")
        dotted_key, raw_value = override.split("=", 1)
        keys = [key for key in dotted_key.split(".") if key]
        if not keys:
            raise ValueError(f"Invalid override key in '{override}'.")

        target: dict[str, Any] = updated
        for key in keys[:-1]:
            value = target.setdefault(key, {})
            if not isinstance(value, dict):
                raise TypeError(f"Cannot descend into non-mapping config key '{key}'.")
            target = value
        target[keys[-1]] = yaml.safe_load(raw_value)
    return updated


def require_sections(config: dict[str, Any], *sections: str) -> None:
    missing = [section for section in sections if section not in config]
    if missing:
        raise KeyError(f"Missing required config section(s): {', '.join(missing)}")


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged
