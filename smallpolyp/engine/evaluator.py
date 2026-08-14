"""Algorithm-agnostic evaluation loop."""

from __future__ import annotations

from typing import Any

import torch

from smallpolyp.metrics.segmentation import SegmentationMetrics


def evaluate(algorithm, dataloader, metric_config: dict[str, Any] | None = None):
    tracker = SegmentationMetrics(**(metric_config or {}))
    algorithm.eval_mode()
    with torch.inference_mode():
        for batch in dataloader:
            logits = algorithm.predict(batch)
            tracker.update(logits, batch.masks)
    return tracker.compute()
