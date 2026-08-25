"""Algorithm contract consumed by Trainer and Evaluator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch

from smallpolyp.data.base import SegmentationBatch


class BaseAlgorithm(ABC):
    """New algorithms only need to satisfy this interface."""

    @classmethod
    @abstractmethod
    def from_config(
        cls, config: dict[str, Any], device: torch.device
    ) -> "BaseAlgorithm":
        raise NotImplementedError

    @abstractmethod
    def train_step(self, batch: SegmentationBatch) -> dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def predict(self, batch: SegmentationBatch) -> torch.Tensor:
        """Return binary segmentation logits."""
        raise NotImplementedError

    @abstractmethod
    def train_mode(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def eval_mode(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
        raise NotImplementedError

    def on_epoch_start(self, epoch: int) -> None:
        """Optional hook called before an epoch starts."""

    def on_epoch_end(self, epoch: int) -> None:
        """Optional hook called after validation for an epoch."""
