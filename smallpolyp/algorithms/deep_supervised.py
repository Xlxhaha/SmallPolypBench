"""Unified training for PraNet-family multi-output segmentation models."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from smallpolyp.algorithms.base import BaseAlgorithm
from smallpolyp.algorithms.model_output import normalize_model_output
from smallpolyp.algorithms.supervised import build_optimizer
from smallpolyp.data.base import SegmentationBatch
from smallpolyp.registry import ALGORITHMS, LOSSES, MODELS


def _scaled_size(height: int, width: int, rate: float, stride: int) -> tuple[int, int]:
    def rounded(value: int) -> int:
        return max(stride, int(round(value * rate / stride) * stride))

    return rounded(height), rounded(width)


@ALGORITHMS.register("deep_supervised")
class DeepSupervisedSegmentation(BaseAlgorithm):
    """Deep supervision, multi-scale training and gradient clipping.

    The implementation intentionally performs one optimizer update per scale,
    matching the public PraNet/CaraNet/Polyp-PVT training scripts.
    """

    def __init__(
        self,
        model,
        loss,
        optimizer,
        device: torch.device,
        output_config: dict[str, Any] | None = None,
        loss_weights: list[float] | tuple[float, ...] | None = None,
        scale_rates: list[float] | tuple[float, ...] = (1.0,),
        scale_stride: int = 32,
        gradient_clip: float | None = None,
        amp: bool = False,
    ) -> None:
        self.model = model.to(device)
        self.loss = loss.to(device)
        self.optimizer = optimizer
        self.device = device
        self.output_config = dict(output_config or {})
        self.loss_weights = None if loss_weights is None else tuple(map(float, loss_weights))
        self.scale_rates = tuple(map(float, scale_rates))
        self.scale_stride = int(scale_stride)
        self.gradient_clip = None if gradient_clip is None else float(gradient_clip)
        self.amp_enabled = bool(amp and device.type == "cuda")
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp_enabled)
        if not self.scale_rates or any(rate <= 0 for rate in self.scale_rates):
            raise ValueError("scale_rates must contain positive values")
        if self.scale_stride <= 0:
            raise ValueError("scale_stride must be positive")

    @classmethod
    def from_config(
        cls, config: dict[str, Any], device: torch.device
    ) -> DeepSupervisedSegmentation:
        model_config = dict(config.get("model", {}))
        model_name = model_config.pop("name")
        model = MODELS.build(model_name, **model_config)

        loss_config = dict(config.get("loss", {}))
        loss_name = loss_config.pop("name", "structure")
        loss = LOSSES.build(loss_name, **loss_config)
        optimizer = build_optimizer(config.get("optimizer", {}), model.parameters())
        training = dict(config.get("training", {}))
        return cls(
            model=model,
            loss=loss,
            optimizer=optimizer,
            device=device,
            output_config=config.get("output", {}),
            loss_weights=training.get("loss_weights"),
            scale_rates=training.get("scale_rates", (1.0,)),
            scale_stride=training.get("scale_stride", 32),
            gradient_clip=training.get("gradient_clip"),
            amp=training.get("amp", False),
        )

    def _loss_for(self, raw_output: Any, targets: torch.Tensor) -> torch.Tensor:
        _, supervised = normalize_model_output(raw_output, self.output_config)
        if self.loss_weights is None:
            weights = (1.0,) * len(supervised)
        else:
            weights = self.loss_weights
            if len(weights) != len(supervised):
                raise ValueError(
                    f"training.loss_weights has {len(weights)} values, "
                    f"but the model has {len(supervised)} supervised outputs"
                )

        total = targets.new_zeros(())
        for weight, logits in zip(weights, supervised, strict=True):
            if logits.shape[-2:] != targets.shape[-2:]:
                logits = F.interpolate(
                    logits,
                    size=targets.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            total = total + weight * self.loss(logits, targets)
        return total

    def train_step(self, batch: SegmentationBatch) -> dict[str, float]:
        batch = batch.to(self.device)
        height, width = batch.images.shape[-2:]
        losses: list[float] = []
        for rate in self.scale_rates:
            size = _scaled_size(height, width, rate, self.scale_stride)
            if size == (height, width):
                images, targets = batch.images, batch.masks
            else:
                images = F.interpolate(
                    batch.images, size=size, mode="bilinear", align_corners=True
                )
                targets = F.interpolate(
                    batch.masks, size=size, mode="bilinear", align_corners=True
                )

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.amp_enabled):
                loss = self._loss_for(self.model(images), targets)
            self.scaler.scale(loss).backward()
            if self.gradient_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_value_(self.model.parameters(), self.gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            losses.append(float(loss.detach().cpu().item()))
        return {"loss": sum(losses) / len(losses)}

    def predict(self, batch: SegmentationBatch) -> torch.Tensor:
        batch = batch.to(self.device)
        logits, _ = normalize_model_output(self.model(batch.images), self.output_config)
        if logits.shape[-2:] != batch.images.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=batch.images.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return logits

    def train_mode(self) -> None:
        self.model.train()

    def eval_mode(self) -> None:
        self.model.eval()

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
        self.model.load_state_dict(state["model"], strict=strict)
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
