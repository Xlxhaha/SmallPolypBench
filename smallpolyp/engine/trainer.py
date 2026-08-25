"""A minimal reusable training engine."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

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
        self.show_progress = bool(self.config.get("progress_bar", True))
        self.validation_interval = int(self.config.get("validation_interval", 1))
        self.early_stopping_patience = int(
            self.config.get("early_stopping_patience", 0)
        )
        self.early_stopping_min_delta = float(
            self.config.get("early_stopping_min_delta", 0.0)
        )
        self.best_score = float("-inf") if self.maximize else float("inf")
        self.best_metrics: dict[str, float] = {}
        self.bad_epochs = 0
        if self.validation_interval < 0:
            raise ValueError("trainer.validation_interval cannot be negative")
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
            "trainer": {
                "best_score": self.best_score,
                "best_metrics": self.best_metrics,
                "bad_epochs": self.bad_epochs,
            },
        }
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
        return path

    def restore_state(self, checkpoint: dict[str, Any]) -> None:
        state = dict(checkpoint.get("trainer", {}))
        fallback_metrics = dict(checkpoint.get("metrics", {}))
        fallback_score = fallback_metrics.get(self.metric_key, self.best_score)
        self.best_score = float(state.get("best_score", fallback_score))
        self.best_metrics = dict(state.get("best_metrics", fallback_metrics))
        self.bad_epochs = int(state.get("bad_epochs", 0))

    def _improved(self, score: float) -> bool:
        if self.maximize:
            return score > self.best_score + self.early_stopping_min_delta
        return score < self.best_score - self.early_stopping_min_delta

    def fit(
        self,
        train_loader,
        validation_loader=None,
        start_epoch: int = 1,
    ) -> dict[str, float]:
        if start_epoch > self.epochs:
            raise ValueError(
                f"Checkpoint already reached epoch {start_epoch - 1}, "
                f"but trainer.epochs is {self.epochs}"
            )

        for epoch in range(start_epoch, self.epochs + 1):
            self.algorithm.on_epoch_start(epoch)
            self.algorithm.train_mode()
            total_loss = 0.0
            steps = 0
            progress = tqdm(
                train_loader,
                total=len(train_loader),
                desc=f"Epoch {epoch}/{self.epochs} [train]",
                unit="batch",
                dynamic_ncols=True,
                ascii=True,
                disable=not self.show_progress,
            )
            for batch in progress:
                step_metrics = self.algorithm.train_step(batch)
                total_loss += float(step_metrics.get("loss", 0.0))
                steps += 1
                average_loss = total_loss / steps
                optimizer = getattr(self.algorithm, "optimizer", None)
                learning_rate = (
                    optimizer.param_groups[0].get("lr")
                    if optimizer is not None and optimizer.param_groups
                    else None
                )
                postfix = {"loss": f"{average_loss:.4f}"}
                if learning_rate is not None:
                    postfix["lr"] = f"{float(learning_rate):.2e}"
                progress.set_postfix(postfix)
            progress.close()

            should_validate = (
                validation_loader is not None
                and self.validation_interval > 0
                and epoch % self.validation_interval == 0
            )
            if should_validate:
                metrics = evaluate(
                    self.algorithm,
                    validation_loader,
                    metric_config=self.full_config.get("metrics", {}),
                    progress_description=f"Epoch {epoch}/{self.epochs} [val]",
                )
            else:
                metrics = {}
            metrics["train/loss"] = total_loss / max(steps, 1)
            metrics["epoch"] = float(epoch)

            with self.history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, sort_keys=True) + "\n")

            if should_validate:
                score = metrics.get(self.metric_key)
                if score is None:
                    raise KeyError(
                        f"Best metric '{self.metric_key}' was not produced by the evaluator."
                    )
                if self._improved(float(score)):
                    self.best_score = float(score)
                    self.best_metrics = dict(metrics)
                    self.bad_epochs = 0
                    self._save_checkpoint("best.pt", epoch, metrics)
                else:
                    self.bad_epochs += 1

                LOGGER.info(
                    "epoch=%d train_loss=%.4f %s=%.4f bad_epochs=%d",
                    epoch,
                    metrics["train/loss"],
                    self.metric_key,
                    score,
                    self.bad_epochs,
                )
            else:
                LOGGER.info(
                    "epoch=%d train_loss=%.4f validation=skipped",
                    epoch,
                    metrics["train/loss"],
                )
            self._save_checkpoint("last.pt", epoch, metrics)
            self.algorithm.on_epoch_end(epoch)

            if (
                should_validate
                and self.early_stopping_patience > 0
                and self.bad_epochs >= self.early_stopping_patience
            ):
                LOGGER.info(
                    "early stopping at epoch=%d after %d non-improving validations",
                    epoch,
                    self.bad_epochs,
                )
                break

        return self.best_metrics or metrics


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu"):
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=map_location, weights_only=False)
