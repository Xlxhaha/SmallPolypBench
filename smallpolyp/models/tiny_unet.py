"""A compact U-Net used as the built-in baseline."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from smallpolyp.registry import MODELS


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


@MODELS.register("tiny_unet")
class TinyUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        c = int(base_channels)
        self.encoder1 = ConvBlock(in_channels, c)
        self.encoder2 = ConvBlock(c, c * 2)
        self.bottleneck = ConvBlock(c * 2, c * 4)
        self.decoder2 = ConvBlock(c * 4 + c * 2, c * 2)
        self.decoder1 = ConvBlock(c * 2 + c, c)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        hidden = self.bottleneck(self.pool(skip2))

        hidden = F.interpolate(hidden, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        hidden = self.decoder2(torch.cat((hidden, skip2), dim=1))
        hidden = F.interpolate(hidden, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        hidden = self.decoder1(torch.cat((hidden, skip1), dim=1))
        return self.head(hidden)
