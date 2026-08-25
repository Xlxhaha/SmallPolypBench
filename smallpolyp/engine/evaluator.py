"""Algorithm-agnostic evaluation loop."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm.auto import tqdm

from smallpolyp.metrics.segmentation import SegmentationMetrics


def _original_target(mask_path: str) -> torch.Tensor:
    with Image.open(mask_path) as handle:
        mask = np.asarray(handle.convert("L"), dtype=np.uint8) >= 128
    return torch.from_numpy(mask.copy()).float().unsqueeze(0).unsqueeze(0)


def evaluate(
    algorithm,
    dataloader,
    metric_config: dict[str, Any] | None = None,
    progress_description: str = "Evaluate",
):
    config = dict(metric_config or {})
    original_resolution = bool(config.pop("original_resolution", False))
    show_progress = bool(config.pop("progress_bar", True))
    tracker = SegmentationMetrics(**config)
    algorithm.eval_mode()
    with torch.inference_mode():
        progress = tqdm(
            dataloader,
            total=len(dataloader),
            desc=progress_description,
            unit="batch",
            dynamic_ncols=True,
            ascii=True,
            disable=not show_progress,
        )
        for batch in progress:
            logits = algorithm.predict(batch)
            if not original_resolution:
                tracker.update(
                    logits,
                    batch.masks,
                    metadata=batch.metadata,
                    sample_ids=batch.sample_ids,
                )
                continue

            for index, (metadata, sample_id) in enumerate(
                zip(batch.metadata, batch.sample_ids, strict=True)
            ):
                mask_path = metadata.get("mask_path")
                if not mask_path:
                    raise KeyError("metrics.original_resolution requires mask_path metadata")
                target = _original_target(str(mask_path))
                resized_logits = F.interpolate(
                    logits[index : index + 1].detach().cpu(),
                    size=target.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                tracker.update(
                    resized_logits,
                    target,
                    metadata=[metadata],
                    sample_ids=[sample_id],
                )
        progress.close()
    return tracker.compute()
