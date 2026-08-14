"""A minimal reusable training engine."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch

from smallpolyp.engine.evaluator import evaluate


LOGGER = logging.getLogger(__name__)


class Trainer:
    def __init__(
        self,
        algorithm,
        config: dict[str, Any],
        full_config: dict[str, Any],
    ) -> None:
        self.algorithm = algorithm
        self.config = dict(config)
        self.full_config = full_config
        self.epochs = int(self.config.get("epochs", 1))
        self.output_dir = Path(self.config.get("output_dir", "outputs/default"))
        self.metric_key = str(self.config.get("best_metric", "overall/dice"))
        self.maximize = bool(self.config.get("maximize_metric", True))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.output_dir / "history.jsonl"

    def _save_checkpoint(self, name: str, epoch: int, metrics: dict[str, float]) -> Path:
        path = self.output_dir / name
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        payload = {
            "epoch": epoch,
            "metrics": metrics,
            "config": self.full_config,
            "algorithm": self.algorithm.state_dict(),
        }
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
        return path

    def fit(self, train_loader, validation_loader) -> dict[str, float]:
        best_score = float("-inf") if self.maximize else float("inf")
        best_metrics: dict[str, float] = {}

        for epoch in range(1, self.epochs + 1):
            self.algorithm.train_mode()
            total_loss = 0.0
            steps = 0
            for batch in train_loader:
                step_metrics = self.algorithm.train_step(batch)
                total_loss += float(step_metrics.get("loss", 0.0))
                steps += 1

            metrics = evaluate(
                self.algorithm,
                validation_loader,
                metric_config=self.full_config.get("metrics", {}),
            )
            metrics["train/loss"] = total_loss / max(steps, 1)
            metrics["epoch"] = float(epoch)

            with self.history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, sort_keys=True) + "\n")

            score = metrics.get(self.metric_key)
            if score is None:
                raise KeyError(
                    f"Best metric '{self.metric_key}' was not produced by the evaluator."
                )
            improved = score > best_score if self.maximize else score < best_score
            if improved:
                best_score = score
                best_metrics = dict(metrics)
                self._save_checkpoint("best.pt", epoch, metrics)

            self._save_checkpoint("last.pt", epoch, metrics)
            LOGGER.info(
                "epoch=%d train_loss=%.4f %s=%.4f",
                epoch,
                metrics["train/loss"],
                self.metric_key,
                score,
            )

        return best_metrics


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu"):
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=map_location, weights_only=False)
