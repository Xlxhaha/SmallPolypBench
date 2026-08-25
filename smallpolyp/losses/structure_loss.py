"""Boundary-aware structure loss used by PraNet-family baselines."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from smallpolyp.registry import LOSSES


@LOSSES.register("structure")
class StructureLoss(nn.Module):
    """Weighted BCE plus weighted IoU from the official PraNet protocol."""

    def __init__(self, kernel_size: int = 31, boundary_weight: float = 5.0) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.boundary_weight = float(boundary_weight)
        if self.kernel_size <= 0 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        padding = self.kernel_size // 2
        weights = 1.0 + self.boundary_weight * torch.abs(
            F.avg_pool2d(targets, self.kernel_size, stride=1, padding=padding) - targets
        )
        weighted_bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        weighted_bce = (weights * weighted_bce).sum(dim=(2, 3)) / weights.sum(dim=(2, 3))

        probabilities = logits.sigmoid()
        intersection = (probabilities * targets * weights).sum(dim=(2, 3))
        union = ((probabilities + targets) * weights).sum(dim=(2, 3))
        weighted_iou = 1.0 - (intersection + 1.0) / (union - intersection + 1.0)
        return (weighted_bce + weighted_iou).mean()
