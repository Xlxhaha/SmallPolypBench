"""Shared segmentation batch types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class SegmentationBatch:
    """The only batch contract required by algorithms and evaluators."""

    images: torch.Tensor
    masks: torch.Tensor
    sample_ids: list[str]
    metadata: list[dict[str, Any]]

    def to(self, device: torch.device | str) -> "SegmentationBatch":
        return SegmentationBatch(
            images=self.images.to(device, non_blocking=True),
            masks=self.masks.to(device, non_blocking=True),
            sample_ids=self.sample_ids,
            metadata=self.metadata,
        )


def segmentation_collate(samples: list[dict[str, Any]]) -> SegmentationBatch:
    required = {"image", "mask", "id"}
    for index, sample in enumerate(samples):
        missing = required.difference(sample)
        if missing:
            raise KeyError(f"Sample {index} is missing fields: {sorted(missing)}")

    return SegmentationBatch(
        images=torch.stack([sample["image"] for sample in samples]),
        masks=torch.stack([sample["mask"] for sample in samples]),
        sample_ids=[str(sample["id"]) for sample in samples],
        metadata=[dict(sample.get("metadata", {})) for sample in samples],
    )
