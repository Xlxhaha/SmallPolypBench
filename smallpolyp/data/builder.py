"""Configuration-driven dataset and DataLoader construction."""

from __future__ import annotations

from typing import Any

from torch.utils.data import DataLoader

from smallpolyp.config import deep_merge
from smallpolyp.data.base import segmentation_collate
from smallpolyp.registry import DATASETS


def build_dataset(data_config: dict[str, Any], split: str):
    split_config = dict(data_config.get(split, {}))
    dataset_name = split_config.pop("name", data_config.get("name"))
    if not dataset_name:
        raise KeyError(f"Dataset name is missing for split '{split}'.")

    parameters = deep_merge(data_config.get("common", {}), split_config)
    return DATASETS.build(dataset_name, split=split, **parameters)


def build_dataloader(data_config: dict[str, Any], split: str) -> DataLoader:
    dataset = build_dataset(data_config, split)
    loader_config = deep_merge(
        data_config.get("loader", {}), data_config.get(f"{split}_loader", {})
    )
    loader_config.setdefault("batch_size", 4)
    loader_config.setdefault("num_workers", 0)
    loader_config.setdefault("pin_memory", False)
    loader_config.setdefault("drop_last", False)
    loader_config.setdefault("shuffle", split == "train")

    return DataLoader(dataset, collate_fn=segmentation_collate, **loader_config)
