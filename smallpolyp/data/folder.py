"""A conventional image-folder/mask-folder polyp dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from smallpolyp.registry import DATASETS


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@DATASETS.register("folder")
class FolderPolypDataset(Dataset):
    """Match images and masks by filename stem."""

    def __init__(
        self,
        split: str,
        image_dir: str,
        mask_dir: str,
        image_size: list[int] | tuple[int, int] = (352, 352),
        recursive: bool = False,
        normalize: bool = True,
    ) -> None:
        self.split = split
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.height, self.width = map(int, image_size)
        self.normalize = bool(normalize)

        if not self.image_dir.is_dir() or not self.mask_dir.is_dir():
            raise FileNotFoundError(
                f"Expected image_dir and mask_dir directories, got "
                f"'{self.image_dir}' and '{self.mask_dir}'."
            )

        globber = self.image_dir.rglob if recursive else self.image_dir.glob
        image_paths = sorted(
            path for path in globber("*") if path.suffix.lower() in VALID_SUFFIXES
        )
        mask_paths = {
            path.stem: path
            for path in self.mask_dir.rglob("*")
            if path.suffix.lower() in VALID_SUFFIXES
        }
        self.samples = [(path, mask_paths[path.stem]) for path in image_paths if path.stem in mask_paths]
        missing_masks = [path.name for path in image_paths if path.stem not in mask_paths]

        if missing_masks:
            preview = ", ".join(missing_masks[:5])
            raise FileNotFoundError(f"Missing masks for {len(missing_masks)} image(s): {preview}")
        if not self.samples:
            raise RuntimeError(f"No image/mask pairs found under '{self.image_dir}'.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as handle:
            image_pil = handle.convert("RGB")
            original_size = image_pil.size
            image_pil = image_pil.resize((self.width, self.height), Image.Resampling.BILINEAR)
            image_array = np.array(image_pil, dtype=np.float32, copy=True) / 255.0
            image = torch.from_numpy(image_array)
            image = image.permute(2, 0, 1).contiguous()

        with Image.open(mask_path) as handle:
            mask_pil = handle.convert("L")
            mask_pil = mask_pil.resize((self.width, self.height), Image.Resampling.NEAREST)
            mask_array = np.array(mask_pil, dtype=np.float32, copy=True) / 255.0
            mask = torch.from_numpy(mask_array)
            mask = (mask >= 0.5).float().unsqueeze(0)

        if self.normalize:
            mean = image.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
            std = image.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
            image = (image - mean) / std

        return {
            "image": image,
            "mask": mask,
            "id": image_path.stem,
            "metadata": {
                "dataset": "folder",
                "split": self.split,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "original_size": original_size,
                "area_ratio": float(mask.mean().item()),
            },
        }
