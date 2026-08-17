"""Frame-level segmentation and object-level small-polyp metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

# Primary paper protocol: one GT component area / original image area.
DEFAULT_SIZE_BINS = {
    "small": (0.0, 0.05),
    "medium": (0.05, 0.15),
    "large": (0.15, 1.01),
}
TINY_THRESHOLD = 0.01
NON_SMALL_THRESHOLD = 0.05


def size_group(area_ratio: float, bins: dict[str, tuple[float, float]]) -> str:
    for name, (lower, upper) in bins.items():
        # Half-open intervals implement <5%, 5%-15%, and >=15% exactly.
        if lower <= area_ratio < upper:
            return name
    return "unassigned"


def component_labels(binary_mask: np.ndarray, min_area: int):
    """Label 8-connected components using row runs and union-find.

    Keeping this implementation local avoids a mandatory SciPy/OpenCV binary
    dependency, which makes the benchmark easier to install across machines.
    """
    binary_mask = np.asarray(binary_mask, dtype=bool)
    parent: list[int] = []
    runs: list[tuple[int, int, int, int]] = []
    previous: list[tuple[int, int, int]] = []

    def find(label: int) -> int:
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for y, row in enumerate(binary_mask):
        transitions = np.diff(np.pad(row.astype(np.int8), (1, 1)))
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1) - 1
        current: list[tuple[int, int, int]] = []
        for x0, x1 in zip(starts, ends, strict=True):
            label = len(parent)
            parent.append(label)
            for previous_x0, previous_x1, previous_label in previous:
                if previous_x1 < x0 - 1:
                    continue
                if previous_x0 > x1 + 1:
                    break
                union(label, previous_label)
            current.append((int(x0), int(x1), label))
            runs.append((y, int(x0), int(x1), label))
        previous = current

    if not runs:
        return np.zeros(binary_mask.shape, dtype=np.int32), np.empty(0, dtype=np.int64)
    areas_by_root: dict[int, int] = {}
    for _, x0, x1, label in runs:
        root = find(label)
        areas_by_root[root] = areas_by_root.get(root, 0) + x1 - x0 + 1
    kept_roots = [root for root, area in areas_by_root.items() if area >= int(min_area)]
    kept_roots.sort()
    root_to_output = {root: index + 1 for index, root in enumerate(kept_roots)}
    labels = np.zeros(binary_mask.shape, dtype=np.int32)
    for y, x0, x1, label in runs:
        output_label = root_to_output.get(find(label), 0)
        if output_label:
            labels[y, x0 : x1 + 1] = output_label
    areas = np.asarray([areas_by_root[root] for root in kept_roots], dtype=np.int64)
    return labels, areas


def match_components(
    gt_labels: np.ndarray,
    gt_areas: np.ndarray,
    pred_labels: np.ndarray,
    pred_areas: np.ndarray,
    iou_threshold: float,
):
    gt_count = len(gt_areas)
    pred_count = len(pred_areas)
    best_gt_ious = np.zeros(gt_count, dtype=np.float64)
    if gt_count == 0 or pred_count == 0:
        return [], best_gt_ious

    encoded = gt_labels.astype(np.int64) * (pred_count + 1)
    encoded += pred_labels.astype(np.int64)
    intersections = np.bincount(
        encoded.ravel(), minlength=(gt_count + 1) * (pred_count + 1)
    ).reshape(gt_count + 1, pred_count + 1)[1:, 1:]
    unions = gt_areas[:, None] + pred_areas[None, :] - intersections
    ious = intersections / np.maximum(unions, 1)
    best_gt_ious = ious.max(axis=1)
    # Maximum-cardinality bipartite matching. Candidate predictions are ordered
    # by IoU so equal-cardinality solutions prefer better overlaps locally.
    adjacency = {
        gt_index: sorted(
            [
                pred_index
                for pred_index in range(pred_count)
                if ious[gt_index, pred_index] >= iou_threshold
            ],
            key=lambda pred_index: float(ious[gt_index, pred_index]),
            reverse=True,
        )
        for gt_index in range(gt_count)
    }
    pred_to_gt: dict[int, int] = {}

    def augment(gt_index: int, visited: set[int]) -> bool:
        for pred_index in adjacency[gt_index]:
            if pred_index in visited:
                continue
            visited.add(pred_index)
            if pred_index not in pred_to_gt or augment(pred_to_gt[pred_index], visited):
                pred_to_gt[pred_index] = gt_index
                return True
        return False

    for gt_index in sorted(range(gt_count), key=lambda index: len(adjacency[index])):
        augment(gt_index, set())
    matches = [
        (gt_index, pred_index, float(ious[gt_index, pred_index]))
        for pred_index, gt_index in pred_to_gt.items()
    ]
    return matches, best_gt_ious


def dice_from_iou(iou: float) -> float:
    return 2.0 * iou / (1.0 + iou)


class SegmentationMetrics:
    """Accumulate frame metrics and one-to-one object detection metrics.

    ``overall/*`` remains pixel/frame based. ``object/*`` and ``size/*`` are
    component based, so an image containing several polyps contributes one
    record per GT object rather than one record for the merged frame mask.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        size_bins: dict[str, list[float] | tuple[float, float]] | None = None,
        detection_iou: float = 0.1,
        min_gt_area: int = 1,
        min_prediction_area: int = 4,
        epsilon: float = 1e-7,
    ) -> None:
        self.threshold = float(threshold)
        self.detection_iou = float(detection_iou)
        self.min_gt_area = int(min_gt_area)
        self.min_prediction_area = int(min_prediction_area)
        self.epsilon = float(epsilon)
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be between zero and one")
        if not 0.0 <= self.detection_iou <= 1.0:
            raise ValueError("detection_iou must be between zero and one")
        source_bins = size_bins or DEFAULT_SIZE_BINS
        self.size_bins = {
            name: (float(bounds[0]), float(bounds[1])) for name, bounds in source_bins.items()
        }
        self.reset()

    def reset(self) -> None:
        self.frame_records: list[dict[str, Any]] = []
        self.object_records: list[dict[str, Any]] = []

    def update(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        metadata: list[dict[str, Any]] | None = None,
        sample_ids: list[str] | None = None,
    ) -> None:
        predictions = (logits.detach().sigmoid().cpu() >= self.threshold).numpy()
        target_arrays = (targets.detach().cpu() >= 0.5).numpy()
        batch_size = len(predictions)
        metadata = metadata or [{} for _ in range(batch_size)]
        sample_ids = sample_ids or [str(index) for index in range(batch_size)]

        for prediction, target, sample_metadata, sample_id in zip(
            predictions, target_arrays, metadata, sample_ids, strict=True
        ):
            prediction = np.asarray(prediction).squeeze().astype(bool)
            target = np.asarray(target).squeeze().astype(bool)
            dataset = str(sample_metadata.get("dataset", "unknown"))
            pred_sum = int(prediction.sum())
            target_sum = int(target.sum())
            intersection = int(np.logical_and(prediction, target).sum())
            union = pred_sum + target_sum - intersection

            gt_labels, gt_areas = component_labels(target, self.min_gt_area)
            pred_labels, pred_areas = component_labels(prediction, self.min_prediction_area)
            matches, best_gt_ious = match_components(
                gt_labels,
                gt_areas,
                pred_labels,
                pred_areas,
                self.detection_iou,
            )
            matched_gt = {gt_index: iou for gt_index, _, iou in matches}
            for gt_index, area in enumerate(gt_areas):
                best_iou = float(best_gt_ious[gt_index])
                matched_iou = matched_gt.get(gt_index)
                detection_aware_iou = 0.0 if matched_iou is None else float(matched_iou)
                ratio = float(area) / float(target.size)
                self.object_records.append(
                    {
                        "dataset": dataset,
                        "sample_id": str(sample_id),
                        "area_ratio": ratio,
                        "size_group": size_group(ratio, self.size_bins),
                        "matched": matched_iou is not None,
                        "best_iou": best_iou,
                        "all_gt_iou": detection_aware_iou,
                        "all_gt_dice": dice_from_iou(detection_aware_iou),
                        "matched_iou": matched_iou,
                        "detected_dice": (
                            None if matched_iou is None else dice_from_iou(matched_iou)
                        ),
                    }
                )

            positive = target_sum > 0
            frame = {
                "dataset": dataset,
                "sample_id": str(sample_id),
                "positive": positive,
                "gt_objects": len(gt_areas),
                "pred_objects": len(pred_areas),
                "tp_objects": len(matches),
                "fp_objects": len(pred_areas) - len(matches),
            }
            if positive:
                frame.update(
                    {
                        "dice": (2.0 * intersection + self.epsilon)
                        / (pred_sum + target_sum + self.epsilon),
                        "iou": intersection / union if union > 0 else 0.0,
                        "precision": intersection / pred_sum if pred_sum > 0 else 0.0,
                        "recall": intersection / target_sum,
                    }
                )
            else:
                frame.update(
                    {
                        "false_positive": float(len(pred_areas) > 0),
                        "predicted_area": pred_sum / float(target.size),
                    }
                )
            self.frame_records.append(frame)

    @staticmethod
    def _mean(records: list[dict[str, Any]], key: str) -> float:
        values = [float(record[key]) for record in records if record.get(key) is not None]
        return sum(values) / len(values) if values else 0.0

    def _compute_scope(
        self,
        frame_records: list[dict[str, Any]],
        object_records: list[dict[str, Any]],
        prefix: str,
    ) -> dict[str, float]:
        positive = [record for record in frame_records if record["positive"]]
        negative = [record for record in frame_records if not record["positive"]]
        tp = sum(int(record["matched"]) for record in object_records)
        gt_count = len(object_records)
        pred_count = sum(int(record["pred_objects"]) for record in frame_records)
        fp = pred_count - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / gt_count if gt_count else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

        output = {
            f"{prefix}overall/images": float(len(frame_records)),
            f"{prefix}overall/positive_images": float(len(positive)),
            f"{prefix}overall/dice": self._mean(positive, "dice"),
            f"{prefix}overall/iou": self._mean(positive, "iou"),
            f"{prefix}overall/precision": self._mean(positive, "precision"),
            f"{prefix}overall/recall": self._mean(positive, "recall"),
            f"{prefix}background/empty_images": float(len(negative)),
            f"{prefix}background/false_positive_rate": self._mean(negative, "false_positive"),
            f"{prefix}background/mean_predicted_area": self._mean(negative, "predicted_area"),
            f"{prefix}object/overall/gt_count": float(gt_count),
            f"{prefix}object/overall/pred_count": float(pred_count),
            f"{prefix}object/overall/tp": float(tp),
            f"{prefix}object/overall/fp": float(fp),
            f"{prefix}object/overall/fn": float(gt_count - tp),
            f"{prefix}object/overall/precision": precision,
            f"{prefix}object/overall/recall": recall,
            f"{prefix}object/overall/f1": f1,
            f"{prefix}object/overall/all_gt_dice": self._mean(object_records, "all_gt_dice"),
            f"{prefix}object/overall/all_gt_iou": self._mean(object_records, "all_gt_iou"),
        }

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in object_records:
            grouped[str(record["size_group"])].append(record)
        for name in self.size_bins:
            records = grouped.get(name, [])
            detected = [record for record in records if record["matched"]]
            count = len(records)
            detected_count = len(detected)
            base = f"{prefix}size/{name}"
            output[f"{base}/count"] = float(count)
            output[f"{base}/detected"] = float(detected_count)
            output[f"{base}/recall"] = detected_count / count if count else 0.0
            output[f"{base}/miss_rate"] = (count - detected_count) / count if count else 0.0
            # Short names preserve the original config interface, but are now
            # scientifically meaningful object-level metrics.
            output[f"{base}/dice"] = self._mean(records, "all_gt_dice")
            output[f"{base}/iou"] = self._mean(records, "all_gt_iou")
            output[f"{base}/detected_dice"] = self._mean(detected, "detected_dice")
            output[f"{base}/detected_iou"] = self._mean(detected, "matched_iou")

        # Primary small-polyp comparison. These scopes intentionally overlap
        # with the three descriptive size bins.
        special_groups = {
            "tiny": [
                record for record in object_records
                if float(record["area_ratio"]) <= TINY_THRESHOLD
            ],
            "non_small": [
                record for record in object_records
                if float(record["area_ratio"]) >= NON_SMALL_THRESHOLD
            ],
        }
        for name, records in special_groups.items():
            detected = [record for record in records if record["matched"]]
            count = len(records)
            detected_count = len(detected)
            base = f"{prefix}size/{name}"
            output[f"{base}/count"] = float(count)
            output[f"{base}/detected"] = float(detected_count)
            output[f"{base}/recall"] = detected_count / count if count else 0.0
            output[f"{base}/miss_rate"] = (count - detected_count) / count if count else 0.0
            output[f"{base}/dice"] = self._mean(records, "all_gt_dice")
            output[f"{base}/iou"] = self._mean(records, "all_gt_iou")
            output[f"{base}/detected_dice"] = self._mean(detected, "detected_dice")
            output[f"{base}/detected_iou"] = self._mean(detected, "matched_iou")
        return output

    def compute(self) -> dict[str, float]:
        output = self._compute_scope(self.frame_records, self.object_records, "")
        datasets = sorted({str(record["dataset"]) for record in self.frame_records})
        for dataset in datasets:
            frames = [record for record in self.frame_records if record["dataset"] == dataset]
            objects = [record for record in self.object_records if record["dataset"] == dataset]
            output.update(self._compute_scope(frames, objects, f"dataset/{dataset}/"))
        return output
