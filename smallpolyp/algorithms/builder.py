"""Build algorithms through the public registry."""

from __future__ import annotations

from typing import Any

import torch

from smallpolyp.registry import ALGORITHMS


def build_algorithm(config: dict[str, Any], device: torch.device):
    algorithm_config = dict(config)
    algorithm_name = algorithm_config.pop("name")
    algorithm_class = ALGORITHMS.get(algorithm_name)
    return algorithm_class.from_config(algorithm_config, device=device)
