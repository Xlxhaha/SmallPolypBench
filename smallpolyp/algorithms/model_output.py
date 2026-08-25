"""Normalize single- and multi-output segmentation networks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch


def _tensor_sequence(value: Any, label: str) -> tuple[torch.Tensor, ...]:
    if isinstance(value, torch.Tensor):
        return (value,)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        tensors = tuple(value)
        if tensors and all(isinstance(item, torch.Tensor) for item in tensors):
            return tensors
    raise TypeError(f"{label} must be a tensor or a non-empty sequence of tensors")


def _select_inference(
    outputs: tuple[torch.Tensor, ...], inference: str | int
) -> torch.Tensor:
    if isinstance(inference, int):
        return outputs[inference]
    mode = str(inference).lower()
    if mode == "first":
        return outputs[0]
    if mode == "last":
        return outputs[-1]
    if mode == "sum":
        return torch.stack(outputs, dim=0).sum(dim=0)
    if mode == "mean":
        return torch.stack(outputs, dim=0).mean(dim=0)
    if mode.lstrip("-").isdigit():
        return outputs[int(mode)]
    raise ValueError("output.inference must be first, last, sum, mean or an index")


def normalize_model_output(
    raw_output: Any, config: Mapping[str, Any] | None = None
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Return ``(inference_logits, supervised_logits)``.

    Native models may return a tensor or ``{"logits", "loss_logits"}``. Untouched
    official models commonly return a tuple, whose interpretation is specified
    by ``output.inference`` and ``output.loss_indices`` in YAML.
    """

    options = dict(config or {})
    inference = options.pop("inference", "last")
    loss_indices = options.pop("loss_indices", "all")
    if options:
        raise KeyError(f"Unknown output options: {sorted(options)}")

    if isinstance(raw_output, Mapping):
        if "logits" not in raw_output:
            raise KeyError("Model output mapping must contain 'logits'")
        inference_logits = _tensor_sequence(raw_output["logits"], "logits")[0]
        supervised = _tensor_sequence(
            raw_output.get("loss_logits", inference_logits), "loss_logits"
        )
        return inference_logits, supervised

    outputs = _tensor_sequence(raw_output, "model output")
    inference_logits = _select_inference(outputs, inference)
    if loss_indices == "all":
        supervised = outputs
    elif isinstance(loss_indices, int):
        supervised = (outputs[loss_indices],)
    elif isinstance(loss_indices, Sequence) and not isinstance(loss_indices, (str, bytes)):
        supervised = tuple(outputs[int(index)] for index in loss_indices)
    else:
        raise TypeError("output.loss_indices must be 'all', an index or a list of indices")
    if not supervised:
        raise ValueError("At least one supervised output is required")
    return inference_logits, supervised
