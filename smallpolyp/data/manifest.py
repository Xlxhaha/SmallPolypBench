"""CSV-manifest dataset used by the reproducible project splits."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from smallpolyp.registry import DATASETS


def _read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"image_path", "mask_path"}
    if not rows:
        raise RuntimeError(f"Manifest is empty: {path}")
    missing = required.difference(rows[0])
    if missing:
        raise KeyError(f"Manifest {path} is missing columns: {sorted(missing)}")
    return rows


def _normalise_dataset_filter(value: str | list[str] | tuple[str, ...] | None) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {item.strip() for item in value.split(",") if item.strip()}
    return {str(item).strip() for item in value if str(item).strip()}


@DATASETS.register("manifest")
class ManifestPolypDataset(Dataset):
    """Load image/mask pairs and metadata directly from a CSV manifest.

    A separate manifest may be configured for each split. No data copying or
    train/val/test folder rearrangement is required.
    """

    def __init__(
        self,
        split: str,
        manifest_path: str,
        image_size: list[int] | tuple[int, int] = (352, 352),
        normalize: bool = True,
        include_datasets: str | list[str] | tuple[str, ...] | None = None,
        max_samples: int = 0,
        horizontal_flip_probability: float = 0.0,
        vertical_flip_probability: float = 0.0,
    ) -> None:
        self.split = str(split)
        self.manifest_path = Path(manifest_path)
        self.height, self.width = map(int, image_size)
        self.normalize = bool(normalize)
        self.horizontal_flip_probability = float(horizontal_flip_probability)
        self.vertical_flip_probability = float(vertical_flip_probability)
        if self.height <= 0 or self.width <= 0:
            raise ValueError("image_size must contain positive dimensions")
        for probability in (
            self.horizontal_flip_probability,
            self.vertical_flip_probability,
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError("flip probabilities must be between zero and one")

        rows = _read_manifest(self.manifest_path)
        selected_datasets = _normalise_dataset_filter(include_datasets)
        if selected_datasets:
            rows = [row for row in rows if row.get("dataset", "") in selected_datasets]
        if int(max_samples) > 0:
            rows = rows[: int(max_samples)]
        if not rows:
            raise RuntimeError(f"No rows remain in {self.manifest_path} after dataset filtering")

        self.samples: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for index, row in enumerate(rows):
            image_path = Path(row["image_path"])
            mask_path = Path(row["mask_path"])
            if not image_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(
                    f"Missing image/mask in row {index}: {image_path}, {mask_path}"
                )
            sample_id = row.get("sample_id") or f"{row.get('dataset', 'data')}/{image_path.stem}"
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample_id in manifest: {sample_id}")
            seen_ids.add(sample_id)
            self.samples.append(
                {
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "sample_id": sample_id,
                    "row": dict(row),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        with Image.open(sample["image_path"]) as handle:
            image_pil = handle.convert("RGB")
            original_size = image_pil.size
            image_pil = image_pil.resize((self.width, self.height), Image.Resampling.BILINEAR)
        with Image.open(sample["mask_path"]) as handle:
            mask_pil = handle.convert("L").resize(
                (self.width, self.height), Image.Resampling.NEAREST
            )

        if self.split == "train":
            if random.random() < self.horizontal_flip_probability:
                image_pil = image_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask_pil = mask_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < self.vertical_flip_probability:
                image_pil = image_pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask_pil = mask_pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        image_array = np.array(image_pil, dtype=np.float32, copy=True) / 255.0
        image = torch.from_numpy(image_array).permute(2, 0, 1).contiguous()
        mask_array = np.array(mask_pil, dtype=np.float32, copy=True) / 255.0
        mask = (torch.from_numpy(mask_array) >= 0.5).float().unsqueeze(0)

        if self.normalize:
            mean = image.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
            std = image.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
            image = (image - mean) / std

        metadata = dict(sample["row"])
        metadata.update(
            {
                "dataset": metadata.get("dataset", "manifest"),
                "split": self.split,
                "image_path": str(sample["image_path"]),
                "mask_path": str(sample["mask_path"]),
                "original_size": original_size,
                "area_ratio": float(mask.mean().item()),
            }
        )
        return {
            "image": image,
            "mask": mask,
            "id": sample["sample_id"],
            "metadata": metadata,
        }
