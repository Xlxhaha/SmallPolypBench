"""Copy this file into smallpolyp/models/ and replace the example network."""

import torch
from torch import nn

from smallpolyp.registry import MODELS


@MODELS.register("my_model")
class MyModel(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1) -> None:
        super().__init__()
        self.network = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return logits shaped [B, 1, H, W]; do not apply sigmoid here."""
        return self.network(images)
