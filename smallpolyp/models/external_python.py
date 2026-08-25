"""Adapter for research-only models kept in their official repositories."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import nn

from smallpolyp.registry import MODELS


def _resolve_path(value: str) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(value))
    return Path(expanded).resolve()


@contextmanager
def _repository_import_context(root: Path) -> Iterator[None]:
    old_cwd = Path.cwd()
    root_text = str(root)
    sys.path.insert(0, root_text)
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(old_cwd)
        if sys.path and sys.path[0] == root_text:
            sys.path.pop(0)


def _nested_module(root: nn.Module, dotted_path: str) -> nn.Module:
    current: Any = root
    for part in dotted_path.split("."):
        current = getattr(current, part)
    if not isinstance(current, nn.Module):
        raise TypeError(f"Initialization target '{dotted_path}' is not an nn.Module")
    return current


def _extract_state_dict(payload: Any, key: str | None) -> dict[str, torch.Tensor]:
    if key:
        for part in key.split("."):
            payload = payload[part]
    if not isinstance(payload, dict):
        raise TypeError("The selected checkpoint value is not a state dictionary")
    if payload and all(isinstance(value, torch.Tensor) for value in payload.values()):
        return payload
    for candidate in ("state_dict", "model", "model_state_dict"):
        value = payload.get(candidate)
        if isinstance(value, dict):
            return value
    raise TypeError("Could not locate a tensor state dictionary in the checkpoint")


@MODELS.register("external_python")
class ExternalPythonModel(nn.Module):
    """Construct a model class from an untouched official source repository.

    This keeps research-only third-party code out of SmallPolypBench while the
    unified trainer still controls data, validation, checkpoints and metrics.
    Run one external repository per Python process because many official polyp
    projects use generic top-level package names such as ``lib``.
    """

    def __init__(
        self,
        source_root: str,
        module: str,
        class_name: str,
        kwargs: dict[str, Any] | None = None,
        initialization: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.source_root = _resolve_path(source_root)
        if not self.source_root.is_dir():
            raise FileNotFoundError(
                f"Official model repository not found: {self.source_root}. "
                "Follow docs/BASELINE_MODELS_CN.md to clone it."
            )

        with _repository_import_context(self.source_root):
            imported = importlib.import_module(module)
            constructor = getattr(imported, class_name)
            self.model = constructor(**dict(kwargs or {}))

        if not isinstance(self.model, nn.Module):
            raise TypeError(f"{module}.{class_name} did not construct an nn.Module")
        if initialization:
            self._load_initialization(dict(initialization))

    def _load_initialization(self, config: dict[str, Any]) -> None:
        path = _resolve_path(str(config.pop("path")))
        key = config.pop("key", None)
        target_path = str(config.pop("target", "")).strip()
        strict = bool(config.pop("strict", True))
        strip_prefix = str(config.pop("strip_prefix", ""))
        if config:
            raise KeyError(f"Unknown initialization options: {sorted(config)}")
        if not path.is_file():
            raise FileNotFoundError(f"Initialization checkpoint not found: {path}")

        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = _extract_state_dict(payload, key)
        if strip_prefix:
            state = {
                name.removeprefix(strip_prefix): value
                for name, value in state.items()
            }
        target = _nested_module(self.model, target_path) if target_path else self.model
        target.load_state_dict(state, strict=strict)

    def forward(self, images: torch.Tensor):
        return self.model(images)
