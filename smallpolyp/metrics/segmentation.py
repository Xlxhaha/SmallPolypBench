"""Size-aware binary segmentation metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch


DEFAULT_SIZE_BINS = {
    "tiny": (0.0, 0.01),
    "small": (0.01, 0.05),
    "medium": (0.05, 0.15),
    "large": (0.15, 1.01),
}


def size_group(area_ratio: float, bins: dict[str, tuple[float, float]]) -> str:
    for name, (lower, upper) in bins.items():
        if lower <= area_ratio < upper:
            return name
    return "unassigned"


class SegmentationMetrics:
    """Accumulate per-image metrics and report object-size subgroups."""

    def __init__(
        self,
        threshold: float = 0.5,
        size_bins: dict[str, list[float] | tuple[float, float]] | None = None,
        epsilon: float = 1e-7,
    ) -> None:
        self.threshold = float(threshold)
        self.epsilon = float(epsilon)
        source_bins = size_bins or DEFAULT_SIZE_BINS
        self.size_bins = {
            name: (float(bounds[0]), float(bounds[1]))
            for name, bounds in source_bins.items()
        }
        self.reset()

    def reset(self) -> None:
        self.records: list[dict[str, Any]] = []

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        predictions = (logits.detach().sigmoid().cpu() >= self.threshold).float()
        targets = (targets.detach().cpu() >= 0.5).float()

        for prediction, target in zip(predictions, targets, strict=True):
            prediction = prediction.reshape(-1)
            target = target.reshape(-1)
            pred_sum = float(prediction.sum().item())
            target_sum = float(target.sum().item())
            intersection = float((prediction * target).sum().item())
            union = pred_sum + target_sum - intersection
            area_ratio = target_sum / float(target.numel())

            if target_sum == 0.0:
                self.records.append(
                    {
                        "positive": False,
                        "false_positive": float(pred_sum > 0.0),
                        "predicted_area": pred_sum / float(target.numel()),
                    }
                )
                continue

            dice = (2.0 * intersection + self.epsilon) / (
                pred_sum + target_sum + self.epsilon
            )
            iou = intersection / union if union > 0.0 else 0.0
            precision = intersection / pred_sum if pred_sum > 0.0 else 0.0
            recall = intersection / target_sum
            self.records.append(
                {
                    "positive": True,
                    "dice": dice,
                    "iou": iou,
                    "precision": precision,
                    "recall": recall,
                    "area_ratio": area_ratio,
                    "size_group": size_group(area_ratio, self.size_bins),
                }
            )

    @staticmethod
    def _mean(records: list[dict[str, Any]], key: str) -> float:
        values = [float(record[key]) for record in records if key in record]
        return sum(values) / len(values) if values else 0.0

    def compute(self) -> dict[str, float]:
        positive_records = [record for record in self.records if record["positive"]]
        negative_records = [record for record in self.records if not record["positive"]]
        output = {
            "overall/images": float(len(self.records)),
            "overall/positive_images": float(len(positive_records)),
            "overall/dice": self._mean(positive_records, "dice"),
            "overall/iou": self._mean(positive_records, "iou"),
            "overall/precision": self._mean(positive_records, "precision"),
            "overall/recall": self._mean(positive_records, "recall"),
            "background/empty_images": float(len(negative_records)),
            "background/false_positive_rate": self._mean(
                negative_records, "false_positive"
            ),
            "background/mean_predicted_area": self._mean(
                negative_records, "predicted_area"
            ),
        }

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in positive_records:
            grouped[str(record["size_group"])].append(record)

        for name in self.size_bins:
            records = grouped.get(name, [])
            output[f"size/{name}/count"] = float(len(records))
            for metric in ("dice", "iou", "precision", "recall"):
                output[f"size/{name}/{metric}"] = self._mean(records, metric)
        return output
