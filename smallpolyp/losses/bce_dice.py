"""Binary cross-entropy plus soft Dice loss."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from smallpolyp.registry import LOSSES


@LOSSES.register("bce_dice")
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        probabilities = logits.sigmoid()
        dimensions = tuple(range(1, targets.ndim))
        intersection = (probabilities * targets).sum(dim=dimensions)
        denominator = probabilities.sum(dim=dimensions) + targets.sum(dim=dimensions)
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (denominator + self.smooth))
        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice_loss.mean()
