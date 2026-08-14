"""Deterministic synthetic data for smoke tests and examples."""

from __future__ import annotations

import math

import torch
from torch.utils.data import Dataset

from smallpolyp.registry import DATASETS


@DATASETS.register("toy")
class ToySmallPolypDataset(Dataset):
    """Generate small circular foregrounds on noisy RGB backgrounds."""

    def __init__(
        self,
        split: str,
        length: int = 32,
        image_size: list[int] | tuple[int, int] = (64, 64),
        seed: int = 13,
        min_radius: int = 2,
        max_radius: int = 6,
    ) -> None:
        self.split = split
        self.length = int(length)
        self.height, self.width = map(int, image_size)
        self.seed = int(seed)
        self.min_radius = int(min_radius)
        self.max_radius = int(max_radius)
        if self.length <= 0:
            raise ValueError("length must be positive.")
        if self.min_radius <= 0 or self.max_radius < self.min_radius:
            raise ValueError("Invalid radius range.")
        if min(self.height, self.width) <= 2 * self.max_radius:
            raise ValueError("image_size must be larger than twice max_radius.")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        split_offset = 0 if self.split == "train" else 100_000
        generator = torch.Generator().manual_seed(self.seed + split_offset + index)

        radius = int(
            torch.randint(
                self.min_radius, self.max_radius + 1, (1,), generator=generator
            ).item()
        )
        center_y = int(
            torch.randint(radius, self.height - radius, (1,), generator=generator).item()
        )
        center_x = int(
            torch.randint(radius, self.width - radius, (1,), generator=generator).item()
        )

        yy, xx = torch.meshgrid(
            torch.arange(self.height), torch.arange(self.width), indexing="ij"
        )
        mask = (((yy - center_y) ** 2 + (xx - center_x) ** 2) <= radius**2).float()
        mask = mask.unsqueeze(0)

        image = torch.rand((3, self.height, self.width), generator=generator) * 0.25
        color = torch.rand((3, 1, 1), generator=generator) * 0.35 + 0.55
        image = (image + mask * color).clamp(0.0, 1.0)
        area_ratio = float(mask.mean().item())

        return {
            "image": image,
            "mask": mask,
            "id": f"toy-{self.split}-{index:05d}",
            "metadata": {
                "dataset": "toy",
                "split": self.split,
                "area_ratio": area_ratio,
                "radius": radius,
                "approx_area": math.pi * radius**2,
            },
        }
