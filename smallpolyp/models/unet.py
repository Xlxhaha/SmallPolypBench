"""A full five-level U-Net baseline for paper experiments."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from smallpolyp.registry import MODELS


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, hidden: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        hidden = F.interpolate(
            hidden,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.conv(torch.cat((hidden, skip), dim=1))


@MODELS.register("unet")
class UNet(nn.Module):
    """Standard U-Net with configurable width.

    ``base_channels=64`` is the paper baseline. Smaller widths are useful only
    for CPU smoke tests.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        c = int(base_channels)
        if c <= 0:
            raise ValueError("base_channels must be positive")

        self.encoder1 = DoubleConv(in_channels, c)
        self.encoder2 = DoubleConv(c, c * 2)
        self.encoder3 = DoubleConv(c * 2, c * 4)
        self.encoder4 = DoubleConv(c * 4, c * 8)
        self.bottleneck = DoubleConv(c * 8, c * 16)
        self.decoder4 = UpBlock(c * 16, c * 8, c * 8)
        self.decoder3 = UpBlock(c * 8, c * 4, c * 4)
        self.decoder2 = UpBlock(c * 4, c * 2, c * 2)
        self.decoder1 = UpBlock(c * 2, c, c)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        skip1 = self.encoder1(images)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))
        hidden = self.bottleneck(self.pool(skip4))
        hidden = self.decoder4(hidden, skip4)
        hidden = self.decoder3(hidden, skip3)
        hidden = self.decoder2(hidden, skip2)
        hidden = self.decoder1(hidden, skip1)
        return self.head(hidden)
