"""The standard supervised segmentation baseline."""

from __future__ import annotations

from typing import Any

import torch

from smallpolyp.algorithms.base import BaseAlgorithm
from smallpolyp.data.base import SegmentationBatch
from smallpolyp.registry import ALGORITHMS, LOSSES, MODELS


def build_optimizer(config: dict[str, Any], parameters):
    optimizer_config = dict(config)
    name = str(optimizer_config.pop("name", "adamw")).lower()
    if name == "adamw":
        return torch.optim.AdamW(parameters, **optimizer_config)
    if name == "adam":
        return torch.optim.Adam(parameters, **optimizer_config)
    if name == "sgd":
        return torch.optim.SGD(parameters, **optimizer_config)
    raise KeyError("Unknown optimizer '%s'. Available: adamw, adam, sgd." % name)


@ALGORITHMS.register("supervised")
class SupervisedSegmentation(BaseAlgorithm):
    def __init__(self, model, loss, optimizer, device: torch.device) -> None:
        self.model = model.to(device)
        self.loss = loss.to(device)
        self.optimizer = optimizer
        self.device = device

    @classmethod
    def from_config(
        cls, config: dict[str, Any], device: torch.device
    ) -> "SupervisedSegmentation":
        model_config = dict(config.get("model", {}))
        model_name = model_config.pop("name")
        model = MODELS.build(model_name, **model_config)

        loss_config = dict(config.get("loss", {}))
        loss_name = loss_config.pop("name", "bce_dice")
        loss = LOSSES.build(loss_name, **loss_config)

        optimizer = build_optimizer(config.get("optimizer", {}), model.parameters())
        return cls(model=model, loss=loss, optimizer=optimizer, device=device)

    def train_step(self, batch: SegmentationBatch) -> dict[str, float]:
        batch = batch.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(batch.images)
        loss = self.loss(logits, batch.masks)
        loss.backward()
        self.optimizer.step()
        return {"loss": float(loss.detach().cpu().item())}

    def predict(self, batch: SegmentationBatch) -> torch.Tensor:
        batch = batch.to(self.device)
        return self.model(batch.images)

    def train_mode(self) -> None:
        self.model.train()

    def eval_mode(self) -> None:
        self.model.eval()

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
        self.model.load_state_dict(state["model"], strict=strict)
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
